//! The ladder for a console wave64 compute program that a 32-lane host's
//! per-lane halves refuse (`VICTORY_WAVE32`): it is lowered again in other
//! forms, those that keep the console's results first, until one translates.
//!
//! The rungs, in order ([`Rung`]):
//!
//! 1. the program as it is, then without its early-outs, without any branch
//!    that only skips code no lane is left for, and the same again looking
//!    past scalar moves ([`crate::ir::forms`]): more of it is then code every
//!    lane runs, where the halves can meet. More scalars count as alike in
//!    both halves there (`lower`'s `in_step`), and 16-bit wave sums pass
//!    between them (pragyaangaur's #425, rounded once). Exact, but for that
//!    rounding;
//! 2. each half as a wave of its own where the program uses wave operations
//!    only as the allocation idiom ([`lower::local`]): the lanes get other
//!    slots, nothing else differs;
//! 3. as 1, with loose LDS: LDS that code only some lanes run reads and
//!    writes, ordered between the halves only around that code: approximate;
//! 4. as 2 with loose LDS: approximate;
//! 5. each half as a wave of its own anyway (a tile-wide result becomes two
//!    half-tile ones), then with every lane mask read and lane read per half
//!    too, then both with loose LDS: approximate.
//!
//! [`Wave32::Exact`] stops after 2. The ladder is an alternative to the
//! lockstep form ([`Options::lockstep`](super::Options)): never both.
//!
//! Ported from TaynanGT/Vice-Tay `0ef44bc` (`emit/mod.rs`, from
//! fxceless/victory-fork), whose group barriers inside branches ("wave-wide
//! branches") are left out: lockstep is that form here.

use std::cell::Cell;
use std::fmt;

use super::{Options, Signatures, lower, parts, shader};
use crate::native::{HwStage, NativeProgram};
use crate::{ShaderError, io, ir, resource, structure};

/// Which rungs of the ladder a translation may use ([`Options::wave32`]).
///
/// [`Options::wave32`]: super::Options::wave32
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Wave32 {
    /// None: the ladder is not tried.
    #[default]
    Off,
    /// The forms that keep the console's results.
    Exact,
    /// Every rung.
    All,
}

/// The form of the program a rung lowers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// As it is.
    Plain,
    /// [`ir::forms::without_early_outs`].
    NoEarlyOuts,
    /// [`ir::forms::without_skips`].
    NoSkips,
    /// [`ir::forms::without_skips`], looking past scalar moves.
    ScalarSkips,
}

/// How a rung lowers it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Two halves that meet, as in the first try.
    Halves,
    /// Local waves, where the program keeps to the allocation idiom.
    LocalIdiom,
    /// Halves, with loose LDS.
    LooseLds,
    /// Local waves of the idiom, with loose LDS.
    LooseLocalIdiom,
    /// Local waves, where the program does not keep to the idiom.
    LocalApprox,
    /// Local waves, every mask and lane read per half.
    LocalAny,
    /// Local waves where it does not keep to the idiom, with loose LDS.
    LooseLocalApprox,
    /// Local waves of every use, with loose LDS.
    LooseLocalAny,
}

impl Mode {
    /// Every mode in the order the ladder takes them.
    const LADDER: [Mode; 8] = [
        Mode::Halves,
        Mode::LocalIdiom,
        Mode::LooseLds,
        Mode::LooseLocalIdiom,
        Mode::LocalApprox,
        Mode::LocalAny,
        Mode::LooseLocalApprox,
        Mode::LooseLocalAny,
    ];
}

/// One rung of the ladder: how a program was translated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rung {
    pub form: Form,
    pub mode: Mode,
}

impl Rung {
    /// Whether the rung keeps the console's results (the allocation idiom's
    /// slots in another order aside).
    pub fn exact(self) -> bool {
        Rung::exact_mode(self.mode)
    }

    fn exact_mode(mode: Mode) -> bool {
        matches!(mode, Mode::Halves | Mode::LocalIdiom)
    }

    /// Every rung, in the order the ladder takes them.
    #[cfg(all(test, windows))]
    pub(super) fn all() -> impl Iterator<Item = Rung> {
        const FORMS: [Form; 4] = [Form::Plain, Form::NoEarlyOuts, Form::NoSkips, Form::ScalarSkips];
        Mode::LADDER
            .into_iter()
            .flat_map(|mode| FORMS.into_iter().map(move |form| Rung { form, mode }))
    }
}

impl fmt::Display for Rung {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = match self.mode {
            Mode::Halves => "halves",
            Mode::LocalIdiom => "local waves (idiom)",
            Mode::LocalApprox => "local waves (APPROXIMATE)",
            Mode::LocalAny => "local waves (APPROXIMATE, any mask)",
            Mode::LooseLds => "loose LDS (APPROXIMATE)",
            Mode::LooseLocalIdiom => "loose LDS + local waves (idiom; LDS APPROXIMATE)",
            Mode::LooseLocalApprox => "loose LDS + local waves (APPROXIMATE)",
            Mode::LooseLocalAny => "loose LDS + local waves (APPROXIMATE, any mask)",
        };
        let form = match self.form {
            Form::Plain => "",
            Form::NoEarlyOuts => ", without early-outs",
            Form::NoSkips => ", without skips",
            Form::ScalarSkips => ", without skips, scalars followed",
        };
        write!(f, "{mode}{form}")
    }
}

thread_local! {
    /// The rung of this thread's last translation, if the ladder made it.
    static TAKEN: Cell<Option<Rung>> = const { Cell::new(None) };
    /// A test's one rung to try ([`forced`]).
    #[cfg(all(test, windows))]
    static FORCED: Cell<Option<Rung>> = const { Cell::new(None) };
}

/// Runs `f` with the ladder taking only `rung`.
#[cfg(all(test, windows))]
pub(super) fn forced<R>(rung: Rung, f: impl FnOnce() -> R) -> R {
    let before = FORCED.replace(Some(rung));
    let r = f();
    FORCED.set(before);
    r
}

/// The rung of this thread's last translation, which it forgets.
pub(super) fn take() -> Option<Rung> {
    TAKEN.take()
}

/// Whether a refusal is of the console wave split in two: what another rung
/// may lift.
fn wave_refusal(what: &str) -> bool {
    [
        "32-lane",
        "lane mask",
        "lane read",
        "first-lane",
        "wave reduction",
        "LDS one console wave64",
    ]
    .iter()
    .any(|w| what.contains(w))
}

/// A program as the first try lowered it.
#[derive(Clone, Copy)]
pub(super) struct Base<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a ir::Program,
    pub st: &'a structure::Structured,
    pub io: &'a io::Io,
    pub res: &'a resource::Resources,
}

/// Whether the ladder is to be tried after `e`: a console wave64 compute
/// program translated for a host of 32-lane waves, refused for its waves.
pub(super) fn may_help(e: &ShaderError, native: &NativeProgram, options: Options) -> bool {
    options.wave32 != Wave32::Off
        && options.host_wave32
        && native.wave64
        && native.stage == HwStage::Cs
        && matches!(e, ShaderError::Unsupported { what, .. } if wave_refusal(what))
}

/// A program in another form, with what lowering it needs.
struct Made {
    p: ir::Program,
    st: structure::Structured,
    io: io::Io,
    res: resource::Resources,
}

fn make(base: Base<'_>, p: ir::Program) -> Result<Made, ShaderError> {
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &base.native.layout, base.native.stage, Some(&st))?;
    let io = io::raise(&p, base.native)?;
    Ok(Made { p, st, io, res })
}

/// The first rung that translates the program, if one does.
pub(super) fn ladder<T>(
    base: Base<'_>,
    signatures: &Signatures,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
    finish: &impl Fn(shader::Shader) -> T,
) -> Option<(lower::Lowered<T>, Rung)> {
    let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
    let restored = &base.st.restored;
    let forms: Vec<(Form, Made)> = [
        (Form::NoEarlyOuts, ir::forms::without_early_outs(base.p)),
        (Form::NoSkips, ir::forms::without_skips(base.p, false, restored)),
        (Form::ScalarSkips, ir::forms::without_skips(base.p, true, restored)),
    ]
    .into_iter()
    .filter_map(|(form, p)| {
        let p = p?;
        match make(base, p) {
            Ok(made) => Some((form, made)),
            Err(e) => {
                if why {
                    eprintln!("WAVE32 form {form:?}: {e}");
                }
                None
            }
        }
    })
    .collect();
    // Forms that came out the same are tried once.
    let forms: Vec<(Form, Made)> = forms.into_iter().fold(Vec::new(), |mut kept, f| {
        if !kept.iter().any(|(_, k): &(Form, Made)| k.p == f.1.p) {
            kept.push(f);
        }
        kept
    });
    let program = |form: Form| {
        forms.iter().find(|(f, _)| *f == form).map_or(
            (base.p, base.st, base.io, base.res),
            |(_, m)| (&m.p, &m.st, &m.io, &m.res),
        )
    };
    let made: Vec<Form> = forms.iter().map(|(f, _)| *f).collect();
    let every: Vec<Form> = made.iter().copied().chain([Form::Plain]).collect();
    // Whether a form keeps to the allocation idiom.
    let idiom: Vec<(Form, bool)> = every
        .iter()
        .map(|&form| {
            let (p, st, ..) = program(form);
            let r = lower::local::wave_local(p, st);
            if why && let Err((offset, what)) = r {
                eprintln!("WAVE32 {form:?}: not the allocation idiom at {offset:#x}: {what}");
            }
            (form, r.is_ok())
        })
        .collect();
    let keeps = |form: Form| idiom.iter().any(|&(f, ok)| f == form && ok);
    // The forms each mode takes: the program as it is first in halves (some
    // of what the ladder's rungs do, the first try does not), last in the
    // local ones.
    let order = Mode::LADDER
        .into_iter()
        .filter(|mode| options.wave32 == Wave32::All || Rung::exact_mode(*mode))
        .flat_map(|mode| {
            let forms: Vec<Form> = match mode {
                Mode::Halves => [Form::Plain].into_iter().chain(made.iter().copied()).collect(),
                _ => every.clone(),
            };
            forms.into_iter().map(move |form| Rung { form, mode })
        })
        .filter(|r| match r.mode {
            Mode::LocalIdiom | Mode::LooseLocalIdiom => keeps(r.form),
            Mode::LocalApprox | Mode::LooseLocalApprox => !keeps(r.form),
            _ => true,
        });
    #[cfg(all(test, windows))]
    let order = {
        let forced = FORCED.get();
        order.filter(move |r| forced.is_none_or(|f| f == *r))
    };
    for rung in order {
        let (p, st, io, res) = program(rung.form);
        let parts = parts(base.native, p, st, io, res, signatures, options);
        let go = || lower::local::ladder(|| lower::lower_pruned(&parts, keep, finish));
        let r = match rung.mode {
            Mode::Halves => go(),
            Mode::LocalIdiom | Mode::LocalApprox => lower::local::waves(false, go),
            Mode::LocalAny => lower::local::waves(true, go),
            Mode::LooseLds => lower::local::loose_lds(go),
            Mode::LooseLocalIdiom | Mode::LooseLocalApprox => {
                lower::local::loose_lds(|| lower::local::waves(false, go))
            }
            Mode::LooseLocalAny => lower::local::loose_lds(|| lower::local::waves(true, go)),
        };
        match r {
            Ok(lowered) => {
                if why {
                    eprintln!("WAVE32 {rung}: translated");
                }
                TAKEN.set(Some(rung));
                return Some((lowered, rung));
            }
            Err(e) => {
                if why {
                    eprintln!("WAVE32 {rung}: {e}");
                }
            }
        }
    }
    None
}
