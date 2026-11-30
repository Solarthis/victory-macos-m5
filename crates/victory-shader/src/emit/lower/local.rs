//! How the lowering of a console wave64 program in 32-lane halves may give
//! up the console's wave ([`super::super::wave32`]'s approximate rungs):
//!
//! * **Local waves** ([`waves`]): each host wave acts as a console wave of
//!   its own half. Nothing passes between the halves, so no barriers and no
//!   need for every lane to reach the code. A ballot is the half's, in its
//!   half of the mask, with the other half's lanes clear; counts, first lanes
//!   and prefixes are per half. In the idiom the title's compute programs use
//!   them for ([`wave_local`]) that only changes which slots the lanes get.
//! * **Loose LDS** ([`loose_lds`]): LDS that code only some lanes run writes
//!   and reads is ordered between the halves only around that code.
//!
//! Ported from TaynanGT/Vice-Tay `0ef44bc` (`lower.rs`, from
//! fxceless/victory-fork and its pull request #799).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use super::super::wave::{Op, Shape};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, LaneExit, Structured};

/// What a lane mask read as a number by anything but a bit count, a first set
/// bit or `v_mbcnt` stops with in local waves.
pub(super) const MASK_IN_HALF: &str = "a lane mask read as data in a half-wave";

/// What a lane read or write stops with in local waves.
pub(super) const LANE_IN_HALF: &str = "a lane read or write in a half-wave";

/// What a 16-bit wave sum stops with in local waves: its second half is a
/// lane of the other host wave's.
pub(super) const SUM_IN_HALF: &str = "a wave sum of 16-bit floats in a half-wave";

thread_local! {
    /// See [`waves`]: none, or whether every use is taken per half.
    static LOCAL: Cell<Option<bool>> = const { Cell::new(None) };
    /// See [`loose_lds`].
    static LOOSE: Cell<bool> = const { Cell::new(false) };
    /// See [`ladder`].
    static LADDER: Cell<bool> = const { Cell::new(false) };
}

/// Puts a thread's setting back when dropped (a panicking test too).
struct Restore<T: Copy + 'static>(&'static std::thread::LocalKey<Cell<T>>, T);

impl<T: Copy> Drop for Restore<T> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own: only the allocation idiom's operations
/// (a lane mask counted, its first lane, the count below a lane) are taken
/// that way, and any other use of a mask as a number, or a lane read or
/// write, stops the translation. With `any`, those too are taken per half
/// (lanes keep their console numbers 0..63; a read of a lane in the other
/// half reads the lane 32 away): right for code that relies only on what
/// HLSL's wave operations promise, per-half results for code that takes one
/// wave to be its whole group.
pub(in super::super) fn waves<R>(any: bool, f: impl FnOnce() -> R) -> R {
    let _restore = Restore(&LOCAL, LOCAL.replace(Some(any)));
    f()
}

/// Runs `f` with LDS reads of code only some lanes run accepted without a
/// barrier of their own (`split_wave_barriers`): a value one half writes and
/// the other reads inside such code may be read stale. Approximate.
pub(in super::super) fn loose_lds<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(&LOOSE, LOOSE.replace(true));
    f()
}

/// Runs `f` as a rung of the ladder (`super::wave32`): what only its rungs
/// do beside the first try applies.
pub(in super::super) fn ladder<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(&LADDER, LADDER.replace(true));
    f()
}

/// See [`ladder`].
pub(super) fn in_ladder() -> bool {
    LADDER.get()
}

/// See [`waves`].
pub(super) fn mode() -> Option<bool> {
    LOCAL.get()
}

/// See [`loose_lds`].
pub(super) fn lds_is_loose() -> bool {
    LOOSE.get()
}

/// What a register value holds, for [`wave_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wave {
    /// Nothing that depends on how the threads are divided into waves.
    Plain,
    /// The number of the wave's first lane in a mask (`s_ff1`).
    First,
    /// A reduction over the wave's lanes: a count, a sum, a minimum...
    Total(Op),
    /// A count or sum over the lanes below this one.
    Prefix,
    /// Derived from what a first-lane atomic returned: the slots the wave
    /// reserved.
    Base,
    /// A mix the idiom does not make.
    Mixed,
}

type Kinds = HashMap<Value, Wave>;

fn of(kind: &Kinds, v: Option<Value>) -> Wave {
    v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
}

fn put(kind: &mut Kinds, v: Value, k: Wave) {
    if k == Wave::Plain {
        kind.remove(&v);
    } else {
        kind.insert(v, k);
    }
}

fn wild(k: Wave) -> bool {
    !matches!(k, Wave::Plain | Wave::Base)
}

/// Whether a console wave64 program may run with each host wave as a wave of
/// its own ([`waves`]) and differ from the console only in the order slots are
/// handed out: its wave-wide values are used only as the allocation idiom
/// uses them. A first-lane number only picks the first lane; a count or sum
/// only goes into that lane's atomic on a shared counter; a prefix only goes
/// onto the base that atomic returned; the first lane does nothing else.
/// Anything else done with them takes one wave to be the whole thread group
/// (a tile's result, say): refused, with the offset and what was found. Lane
/// masks read as numbers by other instructions and lane reads outside
/// whole-wave sections are stopped by the lowering itself.
// shortcut: `v_readfirstlane` of a value that differs between lanes is taken
// as it is (this host wave's first lane), and a guarded write of a plain value
// over a wave-dependent one is the only mix of old and new lanes looked at.
pub(in super::super) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    let sections: Vec<_> = (0..p.blocks.len())
        .map(|b| super::super::wave::sections(p, b))
        .collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut Kinds,
                firsts: &mut HashSet<Value>,
                check: bool|
     -> Result<(), (usize, &'static str)> {
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // Inside a whole-wave section: what the simulation found each
                // value to be.
                if let Some((_, sec)) = sections[b]
                    .iter()
                    .find(|&(&s, sec)| i > s && i < sec.end)
                {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => {
                                match of(kind, Some(src)) {
                                    Wave::Plain | Wave::Base => Wave::Total(op),
                                    // The first lane's own sum of a total is
                                    // that total.
                                    Wave::Total(o)
                                        if o == op && first_mask(st, firsts, Some(mask)) =>
                                    {
                                        Wave::Total(op)
                                    }
                                    _ => Wave::Mixed,
                                }
                            }
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => {
                                match of(kind, Some(src)) {
                                    Wave::Plain | Wave::Base => Wave::Prefix,
                                    Wave::Total(Op::AddU)
                                        if first_mask(st, firsts, Some(mask)) =>
                                    {
                                        Wave::Prefix
                                    }
                                    _ => Wave::Mixed,
                                }
                            }
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue; // with the block's exit, below
                }
                let (k, reserved) = match step(st, inst, kind, firsts) {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                // The same test as `Lower::inst`'s `effect`.
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. })
                        && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(st, firsts, inst.read(Reg::S(EXEC))) {
                    return Err((
                        inst.machine.offset,
                        "a write by the wave's first lane other than its reservation",
                    ));
                }
                let guarded = st.guards[b][i].is_some();
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        // "Some lane is counted" keeps the count's kind; any
                        // other SCC is one bit of data.
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) { Wave::Mixed } else { Wave::Plain }
                        }
                        _ => k,
                    };
                    // A guarded write leaves the old value in the lanes
                    // outside EXEC.
                    if guarded
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                        && matches!(
                            of(kind, inst.read(r)),
                            Wave::First | Wave::Total(_) | Wave::Prefix
                        )
                    {
                        kw = Wave::Mixed;
                    }
                    put(kind, w, kw);
                }
            }
            // A branch on "some lane is counted": fine where the structure
            // made it the lane's own bit (the mask is EXEC under a scalar
            // condition).
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, why(Wave::Total(Op::AddU))));
                }
            }
        }
        Ok(())
    };
    let mut kind = Kinds::new();
    let mut firsts = HashSet::new();
    // To a fixed point (values carried around loops), then once more to say
    // what is wrong.
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, why(Wave::Mixed)));
    }
    pass(&mut kind, &mut firsts, true)
}

/// Why a wave-dependent value of `k` used other than by the idiom stops.
fn why(k: Wave) -> &'static str {
    match k {
        Wave::First => "a wave's first-lane number used as data",
        Wave::Total(_) => "a count or sum over the wave used as data",
        Wave::Prefix => "a count or sum over the lanes below used without a reserved base",
        _ => "a value that depends on the wave on some paths only",
    }
}

/// Whether only a wave's first lane runs under the mask `m` (by its low
/// dword).
fn first_mask(st: &Structured, firsts: &HashSet<Value>, m: Option<Value>) -> bool {
    m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
        st.bools
            .support(b)
            .iter()
            .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
    })
}

/// One instruction outside a whole-wave section: the kind of what it writes,
/// and whether it is a first lane's reservation.
fn step(
    st: &Structured,
    inst: &Inst,
    kind: &Kinds,
    firsts: &mut HashSet<Value>,
) -> Result<(Wave, bool), &'static str> {
    let name = inst.name();
    let val = |op: &Operand| match *op {
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
        _ => None,
    };
    let ops: Vec<Operand> = match &inst.fields {
        Fields::Valu(v) => v.src.clone(),
        Fields::Sop { dst, src, .. } => {
            let mut o = src.clone();
            if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                o.extend(dst.iter().copied());
            }
            o
        }
        Fields::Buffer { data, .. } if name.contains("_atomic_") || name.contains("_store_") => {
            data.iter().copied().collect()
        }
        _ => Vec::new(),
    };
    let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
    // Everything else it reads (addresses, descriptors, SCC, the high dwords
    // of wide operands) must not depend on the wave. Not EXEC, and not the old
    // value of a VGPR it writes, which only the lanes outside EXEC keep.
    let named: Vec<Value> = ops.iter().filter_map(&val).collect();
    for &(r, v) in &inst.reads {
        let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
        if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
            continue;
        }
        let k = of(kind, Some(v));
        if wild(k) {
            return Err(why(k));
        }
    }
    let w = kinds
        .iter()
        .copied()
        .find(|&k| wild(k))
        .unwrap_or(Wave::Mixed);
    let sum = |k: Wave| k == Wave::Total(Op::AddU);
    let is_mask = |o: &Operand| {
        val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
    };
    let mut reserved = false;
    let out = match (name, &kinds[..]) {
        ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => Wave::First,
        ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
            Wave::Total(Op::AddU)
        }
        // Bits of a mask below the lane; with -1 for the mask, the lane's
        // number.
        ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
            match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                (false, Wave::Plain | Wave::Base) => Wave::Plain,
                (_, k) => return Err(why(k)),
            }
        }
        // Nothing wave-dependent goes in; what derives from a reserved base
        // stays marked.
        _ if !kinds.iter().any(|&k| wild(k)) => {
            let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
            if derives && kinds.contains(&Wave::Base) {
                Wave::Base
            } else {
                Wave::Plain
            }
        }
        ("v_mov_b32" | "s_mov_b32", [k]) => *k,
        ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
            // The lane whose own number is the first lane's.
            let lane = match (*a, *b) {
                (Wave::First, k) if !wild(k) => &ops[1],
                (k, Wave::First) if !wild(k) => &ops[0],
                _ => return Err(why(w)),
            };
            if !matches!(lane, Operand::Vector { .. }) {
                return Err(why(Wave::First));
            }
            let mask = match &inst.fields {
                _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                Fields::Valu(v) => match v.dst {
                    Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                    _ => None,
                },
                _ => None,
            };
            firsts.extend(mask);
            Wave::Plain
        }
        ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
            (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
            (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => {
                Wave::Prefix
            }
            (x, y) if sum(x) && sum(y) => x,
            _ => return Err(why(w)),
        },
        ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
            (Wave::Base, Wave::Prefix) => Wave::Base,
            (Wave::Prefix, Wave::Plain) => Wave::Prefix,
            (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
            _ => return Err(why(w)),
        },
        ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
            (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
            _ => return Err(why(w)),
        },
        ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
            if sum(*x) || *x == Wave::Prefix =>
        {
            *x
        }
        ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
            if *c == Wave::Base {
                Wave::Base
            } else {
                Wave::Prefix
            }
        }
        // The reservation: the first lane adds its wave's total to a shared
        // counter.
        (_, [Wave::Total(op)]) if name.contains("_atomic_") => {
            let want = match op {
                Op::AddU => "buffer_atomic_add",
                Op::MinU => "buffer_atomic_umin",
                Op::MaxU => "buffer_atomic_umax",
                Op::MinI => "buffer_atomic_smin",
                Op::MaxI => "buffer_atomic_smax",
                Op::Or => "buffer_atomic_or",
                Op::And => "buffer_atomic_and",
                Op::Xor => "buffer_atomic_xor",
                _ => "",
            };
            if name != want || !first_mask(st, firsts, inst.read(Reg::S(EXEC))) {
                return Err(why(Wave::Total(*op)));
            }
            reserved = true;
            Wave::Base
        }
        _ => return Err(why(w)),
    };
    Ok((out, reserved))
}
