//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of VIctory keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `victory-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `victory translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData, Wave32};
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened.
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let dir = dir.join(&blake3::Hash::from(*build()).to_hex()[..16]);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// Shaders found in the cache and translated since the start.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What a translation depends on besides its container: the translator
/// (`victory_shader::SOURCE_HASH`: its sources, manifest, the lock file and
/// the compiler), the entry's encoding (this file's text) and the
/// translation settings (the loop limit, which a diagnostics build can
/// change at run time, and whether the host's waves are 32 lanes at most,
/// [`host_wave32`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let built = key(victory_shader::SOURCE_HASH, ENCODING, limit, host_wave32());
        keyed_on(built, victory_shader::emit::early_depth(), victory_shader::emit::guard_sink())
    })
}

/// The key `built` with the switches keyed only while they are on, so that
/// the translations cached without them are still served without them:
/// whether pixel programs keep the console's early depth test
/// (`VICTORY_EARLY_DEPTH=1`), and whether runs of guarded writes keep one
/// select (`VICTORY_GUARD_SINK=1`).
fn keyed_on(built: [u8; 32], early_depth: bool, guard_sink: bool) -> [u8; 32] {
    let mut built = built;
    if early_depth {
        tracing::info!(
            "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
        );
        let mut h = blake3::Hasher::new();
        h.update(&built);
        h.update(b"VICTORY_EARLY_DEPTH=1");
        built = *h.finalize().as_bytes();
    }
    if guard_sink {
        tracing::info!("VICTORY_GUARD_SINK=1: runs of guarded writes keep one select");
        let mut h = blake3::Hasher::new();
        h.update(&built);
        h.update(b"VICTORY_GUARD_SINK=1");
        built = *h.finalize().as_bytes();
    }
    built
}

/// Whether translations are for a host of 32-lane waves: the host GPU's
/// (made here if it is not yet: the cache belongs to the GPU it was filled
/// on, as the pipeline library does); none without one.
fn host_wave32() -> bool {
    crate::host::host().is_some_and(crate::host::Host::wave32)
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

fn key(translator: &str, encoding: &[u8], limit: u32, wave32: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(&[u8::from(wave32)]);
    *h.finalize().as_bytes()
}

/// Whether translations put 64-bit image atomics under locks: under Wine,
/// whose D3DMetal claims the atomics and leaves the texels untouched.
/// `VICTORY_ATOMIC_LOCKS=0` or `1` overrides.
fn atomic_locks() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| match std::env::var("VICTORY_ATOMIC_LOCKS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether the lanes of a wave first try their 64-bit atomics' locks in
/// rounds before the lanes still not done take turns (`emit`, "Atomic
/// locks"; #240): wherever [`atomic_locks`] are on. In the game the rounds
/// took a world frame from 7.9 to 2.5 s on an M2 Max, from 5.29 to 0.71 s
/// on an M4 Pro and from 2.9 to 0.88 s on an M4, and left no GPU resets.
/// `VICTORY_ATOMIC_LOCK_ROUNDS=0` goes back to the turns alone.
fn atomic_lock_rounds() -> bool {
    static ROUNDS: OnceLock<bool> = OnceLock::new();
    *ROUNDS.get_or_init(|| {
        let var = std::env::var("VICTORY_ATOMIC_LOCK_ROUNDS").ok();
        rounds_on(atomic_locks(), var.as_deref())
    })
}

/// Whether a glc-clear 64-bit `umax` first reduces each texel's lanes of
/// a wave to their maximum key, one representative locking (`emit`,
/// "Atomic locks"; #240): opt-in while it is measured,
/// `VICTORY_ATOMIC_UMAX=1`. Only with [`atomic_lock_rounds`].
fn atomic_umax() -> bool {
    static UMAX: OnceLock<bool> = OnceLock::new();
    *UMAX.get_or_init(|| {
        atomic_lock_rounds() && std::env::var("VICTORY_ATOMIC_UMAX").as_deref() == Ok("1")
    })
}

/// The rounds, given whether the locks are on and
/// `VICTORY_ATOMIC_LOCK_ROUNDS`: on with the locks unless it is `0`.
fn rounds_on(locks: bool, var: Option<&str>) -> bool {
    locks && var != Some("0")
}

/// Whether compute shaders' biased samples run as scaled gradient samples:
/// under Wine, whose D3DMetal ignores the bias there (#30).
/// `VICTORY_BIAS_AS_GRADIENTS=0` or `1` overrides.
fn bias_as_gradients() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_BIAS_AS_GRADIENTS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations take wave64 programs to run in 32-lane host waves:
/// under Wine, whose D3DMetal reports 32 lanes and ignores `WaveSize(64)`.
/// `VICTORY_NARROW_WAVES=0` or `1` overrides.
fn narrow_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_NARROW_WAVES").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// From ScarlettMac 4921b7e6: whether a descriptor's dwords a program only
/// reads as numbers come from the descriptor's source instead of stopping
/// the program (`victory_shader::emit::Options::descriptor_as_data`; the
/// host then fills a buffer's record count into the view addresses,
/// `descriptor::host`): only with `VICTORY_DESCRIPTOR_AS_DATA=1`, off by
/// default.
pub fn descriptor_as_data() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_DESCRIPTOR_AS_DATA");
        if on {
            tracing::info!(
                "VICTORY_DESCRIPTOR_AS_DATA=1: a program reading a descriptor's dwords as numbers \
                 is translated where the descriptor's source answers them"
            );
        }
        on
    })
}

/// Whether this runs under Wine (on a Mac: D3DMetal's D3D12).
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll is always loaded; both names end with a NUL.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

#[cfg(not(windows))]
pub(crate) fn under_wine() -> bool {
    false
}

/// Whether every ray misses (`VICTORY_RT_MISS=1`; off unless asked): the
/// translations' intersection tests hit nothing
/// ([`Options::rt_miss`](victory_shader::emit::Options)) and the passes
/// that only serve rays are left out (`crate::pipeline`). Its picture:
/// ray-traced shadows come out lit and reflections reach the sky.
pub(crate) fn rt_miss() -> bool {
    static MISS: OnceLock<bool> = OnceLock::new();
    *MISS.get_or_init(|| crate::switch::on("VICTORY_RT_MISS"))
}

/// [`build`] for translations with host workarounds (atomic locks, their
/// rounds and umax reduction, bias as gradients, narrow waves) or other
/// forms (missing rays, lockstep, the wave32 ladder), optional lighting
/// switches and the translator's own switches ([`mask_join_fix`] and
/// [`f64_int_lower`], on unless set to `0`): their own cache entries, one per
/// combination.
///
/// [`mask_join_fix`]: victory_shader::emit::mask_join_fix
/// [`f64_int_lower`]: victory_shader::emit::f64_int_lower
pub(crate) fn translation_build(options: victory_shader::emit::Options) -> &'static [u8; 32] {
    build_with(
        options,
        victory_shader::emit::mask_join_fix(),
        victory_shader::emit::f64_int_lower(),
    )
}

/// [`translation_build`] with the translator's own switches as given.
fn build_with(
    options: victory_shader::emit::Options,
    mask_join_fix: bool,
    f64_int_lower: bool,
) -> &'static [u8; 32] {
    // Every field by name: a field added to `Options` must be keyed here.
    let victory_shader::emit::Options {
        // Always on at run time ([`runtime_options`]).
        view_marks: _,
        // In [`build`].
        host_wave32: _,
        atomic_locks: _,
        atomic_lock_rounds: _,
        atomic_umax: _,
        bias_as_gradients: _,
        narrow_waves: _,
        rt_miss: _,
        lockstep: _,
        wave32: _,
        uav_size_level0: _,
        halves_walk: _,
        halves_local: _,
        halves_shared_lds: _,
        descriptor_as_data: _,
    } = options;
    let mask_join_off = !mask_join_fix;
    let f64_lower_off = !f64_int_lower;
    let locks = options.atomic_locks;
    let bias = options.bias_as_gradients;
    let narrow = options.narrow_waves;
    let rounds = locks && options.atomic_lock_rounds;
    let umax = rounds && options.atomic_umax;
    let miss = options.rt_miss;
    let lockstep = options.lockstep;
    let ladder = match options.wave32 {
        Wave32::Off => 0,
        Wave32::Exact => 1,
        Wave32::All => 2,
    };
    let uav_level0 = options.uav_size_level0;
    let halves_walk = options.halves_walk;
    let halves_local = options.halves_local;
    let halves_shared_lds = options.halves_shared_lds;
    let descriptor_as_data = options.descriptor_as_data;
    if !locks
        && !bias
        && !narrow
        && !miss
        && !lockstep
        && !uav_level0
        && !halves_walk
        && !halves_local
        && !halves_shared_lds
        && !descriptor_as_data
        && !mask_join_off
        && !f64_lower_off
        && ladder == 0
    {
        return build();
    }
    // One slot for every value of the index below (16 bits).
    static BUILDS: [OnceLock<[u8; 32]>; 1 << 16] = [const { OnceLock::new() }; 1 << 16];
    let n = usize::from(locks)
        | usize::from(bias) << 1
        | usize::from(narrow) << 2
        | usize::from(rounds) << 3
        | usize::from(umax) << 4
        | usize::from(miss) << 5
        | usize::from(lockstep) << 6
        | ladder << 7
        | usize::from(uav_level0) << 9
        | usize::from(halves_walk) << 10
        | usize::from(halves_local) << 11
        | usize::from(halves_shared_lds) << 12
        | usize::from(mask_join_off) << 13
        | usize::from(f64_lower_off) << 14
        | usize::from(descriptor_as_data) << 15;
    BUILDS[n].get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(build());
        if locks {
            h.update(b"atomic locks");
        }
        if rounds {
            h.update(b"atomic lock rounds");
        }
        if umax {
            h.update(b"atomic umax");
        }
        if bias {
            h.update(b"bias as gradients");
        }
        if narrow {
            h.update(b"narrow waves");
        }
        if miss {
            h.update(b"rays miss");
        }
        if lockstep {
            h.update(b"lockstep");
        }
        match options.wave32 {
            Wave32::Off => {}
            Wave32::Exact => {
                h.update(b"wave32 exact");
            }
            Wave32::All => {
                h.update(b"wave32");
            }
        }
        if uav_level0 {
            h.update(b"uav size level 0");
        }
        if halves_walk {
            h.update(b"halves walk");
        }
        if halves_local {
            h.update(b"halves local");
        }
        if halves_shared_lds {
            h.update(b"halves shared lds");
        }
        if mask_join_off {
            h.update(b"mask join fix off");
        }
        if f64_lower_off {
            h.update(b"f64 int lower off");
        }
        // Descriptor dwords read as data (`VICTORY_DESCRIPTOR_AS_DATA=1`):
        // a program it translates is refused without it.
        if descriptor_as_data {
            h.update(b"descriptor as data");
        }
        *h.finalize().as_bytes()
    })
}

pub(crate) fn runtime_options() -> victory_shader::emit::Options {
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    // Under Wine (D3DMetal), 64-bit image atomics run under locks: its own
    // leave the texels untouched (`emit`, "Atomic locks"). On a host of
    // 32-lane waves, wave64 programs run in halves (`build` keys on it).
    victory_shader::emit::Options {
        view_marks: true,
        atomic_locks: atomic_locks(),
        atomic_lock_rounds: atomic_lock_rounds(),
        atomic_umax: atomic_umax(),
        bias_as_gradients: bias_as_gradients(),
        host_wave32: host_wave32(),
        narrow_waves: narrow_waves(),
        rt_miss: rt_miss(),
        // Per container ([`host_shader`]).
        lockstep: false,
        wave32: Wave32::Off,
        uav_size_level0: crate::mac_switches::uav_size_level0(),
        halves_walk: crate::mac_switches::halves_walk(),
        halves_local: crate::mac_switches::halves_local(),
        halves_shared_lds: crate::mac_switches::halves_shared_lds(),
        descriptor_as_data: descriptor_as_data(),
    }
}

/// Which programs refused in 32-lane halves may be translated in lockstep
/// (`emit::Options::lockstep`).
#[derive(Debug, PartialEq, Eq)]
enum Lockstep {
    No,
    All,
    /// These containers, by the first 16 hex digits of their BLAKE3.
    These(HashSet<String>),
}

impl Lockstep {
    /// `VICTORY_LOCKSTEP`: `0`, none; unset, `all` or `1`, all (the verified
    /// list's 20 shaders restored flat silhouettes for characters and left
    /// 56 more compute programs untranslated - verify3, 2026-11-27); else a
    /// file listing the containers whose lockstep translations were checked,
    /// a hash a line (the shader hash the logs show), `#` starting a comment.
    fn from_setting(setting: Option<&str>) -> Self {
        match setting {
            None | Some("" | "1" | "all") => Self::All,
            Some("0") => Self::No,
            Some(path) => match std::fs::read_to_string(path) {
                Ok(list) => Self::listed(&list),
                Err(error) => {
                    tracing::warn!(path, %error, "VICTORY_LOCKSTEP: list not read");
                    Self::No
                }
            },
        }
    }

    fn listed(list: &str) -> Self {
        Self::These(hashes(list))
    }

    fn allows(&self, container: &[u8]) -> bool {
        match self {
            Self::No => false,
            Self::All => true,
            Self::These(hashes) => hashes.contains(&short_hash(container)),
        }
    }
}

/// The containers a list names: the first word of each line, `#` starting
/// a comment.
fn hashes(list: &str) -> HashSet<String> {
    list.lines()
        .filter_map(|l| l.split('#').next()?.split_whitespace().next())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// The shader hash the logs show: the first 16 hex digits of the
/// container's BLAKE3.
fn short_hash(container: &[u8]) -> String {
    blake3::hash(container).to_hex().as_str()[..16].to_owned()
}

/// Which programs refused in 32-lane halves the ladder of other forms may
/// translate (`emit::Options::wave32`), and how far up it.
#[derive(Debug, PartialEq, Eq)]
enum Ladder {
    No,
    /// Every container, up to the rungs that keep the console's results.
    Exact,
    All,
    /// These containers, every rung.
    These(HashSet<String>),
}

impl Ladder {
    /// `VICTORY_WAVE32`: unset or `0`, none; `exact`, the exact rungs for
    /// all; `all` (or `1`), every rung for all; else a file listing the
    /// containers to take up it, as `VICTORY_LOCKSTEP`'s lists.
    fn from_setting(setting: Option<&str>) -> Self {
        match setting {
            None | Some("" | "0") => Self::No,
            Some("exact") => Self::Exact,
            Some("1" | "all") => Self::All,
            Some(path) => match std::fs::read_to_string(path) {
                Ok(list) => Self::These(hashes(&list)),
                Err(error) => {
                    tracing::warn!(path, %error, "VICTORY_WAVE32: list not read");
                    Self::No
                }
            },
        }
    }

    fn mode(&self, container: &[u8]) -> Wave32 {
        match self {
            Self::No => Wave32::Off,
            Self::Exact => Wave32::Exact,
            Self::All => Wave32::All,
            Self::These(hashes) if hashes.contains(&short_hash(container)) => Wave32::All,
            Self::These(_) => Wave32::Off,
        }
    }
}

/// [`Ladder`] as the environment sets it. Where it is set at all, lockstep
/// is off for every program: the two are compared, never mixed.
fn ladder() -> &'static Ladder {
    static SETTING: OnceLock<Ladder> = OnceLock::new();
    SETTING.get_or_init(|| {
        let setting = Ladder::from_setting(std::env::var("VICTORY_WAVE32").ok().as_deref());
        if setting != Ladder::No {
            tracing::info!(
                "VICTORY_WAVE32: wave64 programs the 32-lane halves refuse take the ladder"
            );
            if std::env::var("VICTORY_LOCKSTEP").is_ok_and(|v| !matches!(v.as_str(), "" | "0")) {
                tracing::warn!("VICTORY_LOCKSTEP ignored: VICTORY_WAVE32 is set");
            }
        }
        setting
    })
}

/// The options `container` is translated with: [`runtime_options`], and the
/// ladder or lockstep where the settings take it there.
fn container_options(container: &[u8], ladder: &Ladder) -> victory_shader::emit::Options {
    let mut options = runtime_options();
    if options.host_wave32 {
        options.wave32 = ladder.mode(container);
        options.lockstep = *ladder == Ladder::No && lockstep_allows(container);
    }
    options
}

fn lockstep_allows(container: &[u8]) -> bool {
    static SETTING: OnceLock<Lockstep> = OnceLock::new();
    SETTING
        .get_or_init(|| Lockstep::from_setting(std::env::var("VICTORY_LOCKSTEP").ok().as_deref()))
        .allows(container)
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
pub fn host_shader(container: &[u8]) -> (Result<HostShader, String>, bool) {
    let mut options = container_options(container, ladder());
    options.uav_size_level0 = crate::mac_switches::uav_size_level0_for(container);
    let translate = |c: &[u8]| {
        let (made, rung) = victory_shader::emit::translate_with_rung(c, options);
        if let Some(rung) = rung {
            tracing::info!(
                shader = short_hash(c),
                %rung,
                exact = rung.exact(),
                "wave32: translated"
            );
        }
        made.map_err(|e| e.to_string())
    };
    let build = translation_build(options);
    match CACHE.get() {
        Some(cache) => cached(cache, build, container, translate),
        None => (translate(container), false),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit;
/// `made` keeps a miss's translation, so the entry just written is not read
/// back (the first read of a new file costs about as much as a small
/// translation where a virus scanner looks at it: 0.5-3 ms here).
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<Result<HostShader, String>>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let made = (self.translate)(&input[32..]);
        let bytes = encode(&made);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        Ok(bytes)
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
    };
    let made = || {
        converter
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some(shader) = made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return (shader, false);
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    // A translation whose entry could not be written is not made again.
    (
        made().unwrap_or_else(|| (converter.translate)(container)),
        false,
    )
}

const MAGIC: &[u8; 4] = b"VSH2";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<HostShader, String>) -> Vec<u8> {
    let s = match translation {
        Ok(s) => s,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory,
        memory_writes,
        view_addresses,
        heap,
        heap_writes,
        view_marks,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, root_srv_bytes.len() as u32);
    for &(slot, end) in root_srv_bytes {
        word(&mut out, u32::from(slot));
        word(&mut out, end);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5,
    );
    out
}

fn decode(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_srv_bytes = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_srv_bytes.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let memory = r.word()?;
    r.0.is_empty().then_some(Ok(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        view_addresses: memory & 4 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        view_marks: memory & 32 != 0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rounds are on wherever the locks are, `VICTORY_ATOMIC_LOCK_ROUNDS=0`
    /// turns them off, and without the locks there are none (#240).
    #[test]
    fn lock_rounds_are_on_with_the_locks_unless_turned_off() {
        assert!(rounds_on(true, None), "on by default with the locks");
        assert!(rounds_on(true, Some("1")), "the old opt-in still works");
        assert!(!rounds_on(true, Some("0")), "0 goes back to the turns");
        assert!(!rounds_on(false, None), "no rounds without the locks");
        assert!(!rounds_on(false, Some("1")), "nor when asked for");
    }

    /// `VICTORY_DESCRIPTOR_AS_DATA` changes the translation, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_descriptor_as_data() {
        let off = victory_shader::emit::Options::default();
        let on = victory_shader::emit::Options { descriptor_as_data: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let walk = victory_shader::emit::Options { halves_walk: true, ..off };
        assert_ne!(
            translation_build(walk),
            translation_build(victory_shader::emit::Options { descriptor_as_data: true, ..walk })
        );
        assert_eq!(
            translation_build(off),
            translation_build(victory_shader::emit::Options { descriptor_as_data: false, ..off })
        );
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            root_srv_bytes: vec![(1, 48), (5, 16384)],
            memory: true,
            memory_writes: true,
            view_addresses: true,
            heap: true,
            heap_writes: true,
            view_marks: true,
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported".to_owned())
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    /// A translation whose entry cannot be written (the cache folder is
    /// a file now) is handed back as it was made, not made again.
    #[test]
    fn a_translation_is_made_once_when_its_entry_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        std::fs::write(&root, b"not a folder").unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &[7; 32], b"a container", translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    /// The key's parts: a change to any of them (the translator's sources,
    /// this file's encoding, the loop limit, the host's wave width) makes
    /// another key, so no entry written before it is read.
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = key("0123456789abcdef", b"encoding", 1 << 20, false);
        assert_eq!(k, key("0123456789abcdef", b"encoding", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdee", b"encoding", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding.", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 19, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 20, true));
        assert_eq!(
            *build(),
            key(
                victory_shader::SOURCE_HASH,
                ENCODING,
                victory_shader::emit::loop_limit(),
                host_wave32()
            )
        );
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<HostShader, String>)")
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(shader()));
        assert_eq!(decode(&bytes), Some(Ok(shader())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }

    /// The switches keyed only while on: off, the key is the build's own
    /// (translations cached before them are still served); each on gives
    /// its own key, and the early-depth key is what it was.
    #[test]
    fn switches_keyed_while_on_leave_the_key_alone_when_off() {
        let built = [7u8; 32];
        assert_eq!(keyed_on(built, false, false), built);
        let early = keyed_on(built, true, false);
        let mut h = blake3::Hasher::new();
        h.update(&built);
        h.update(b"VICTORY_EARLY_DEPTH=1");
        assert_eq!(early, *h.finalize().as_bytes());
        let sink = keyed_on(built, false, true);
        let both = keyed_on(built, true, true);
        assert!(sink != built && both != early && both != sink && sink != early);
    }

    /// Each switch that changes a translation changes its key, from every
    /// other switch on (the highest index) and, for those that stand alone,
    /// from every switch off.
    #[test]
    fn each_translation_switch_changes_the_key() {
        use victory_shader::emit::Options;

        type Flip = fn(&mut Options);
        let alone: [(&str, Flip); 10] = [
            ("atomic_locks", |o| o.atomic_locks ^= true),
            ("bias_as_gradients", |o| o.bias_as_gradients ^= true),
            ("narrow_waves", |o| o.narrow_waves ^= true),
            ("rt_miss", |o| o.rt_miss ^= true),
            ("lockstep", |o| o.lockstep ^= true),
            ("uav_size_level0", |o| o.uav_size_level0 ^= true),
            ("halves_walk", |o| o.halves_walk ^= true),
            ("halves_local", |o| o.halves_local ^= true),
            ("halves_shared_lds", |o| o.halves_shared_lds ^= true),
            ("descriptor_as_data", |o| o.descriptor_as_data ^= true),
        ];
        // These count only with the locks (and the umax with the rounds).
        let dependent: [(&str, Flip); 2] = [
            ("atomic_lock_rounds", |o| o.atomic_lock_rounds ^= true),
            ("atomic_umax", |o| o.atomic_umax ^= true),
        ];
        let off = Options {
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            rt_miss: false,
            lockstep: false,
            wave32: Wave32::Off,
            uav_size_level0: false,
            halves_walk: false,
            halves_local: false,
            halves_shared_lds: false,
            // `VICTORY_DESCRIPTOR_AS_DATA=1` in the suite's environment is
            // in `runtime_options`: off here, as every other switch.
            descriptor_as_data: false,
            ..runtime_options()
        };
        let mut on = Options {
            wave32: Wave32::All,
            ..off
        };
        for (_, flip) in alone.iter().chain(&dependent) {
            flip(&mut on);
        }
        // The translator's switches both on is the default: no mark.
        assert_eq!(build_with(off, true, true), build());
        // `from`: the options and the two translator switches.
        for (from, mask_join, f64_lower) in [(off, true, true), (on, true, true), (on, false, false)]
        {
            let key = build_with(from, mask_join, f64_lower);
            assert_ne!(
                key,
                build_with(from, !mask_join, f64_lower),
                "VICTORY_MASK_JOIN_FIX from {from:?}"
            );
            assert_ne!(
                key,
                build_with(from, mask_join, !f64_lower),
                "VICTORY_F64_INT_LOWER from {from:?}"
            );
            let dependents = if from.atomic_locks { &dependent[..] } else { &[] };
            for (name, flip) in alone.iter().chain(dependents) {
                let mut flipped = from;
                flip(&mut flipped);
                assert_ne!(
                    key,
                    build_with(flipped, mask_join, f64_lower),
                    "{name} from {from:?}"
                );
            }
            for wave32 in [Wave32::Off, Wave32::Exact, Wave32::All] {
                if wave32 != from.wave32 {
                    let flipped = Options { wave32, ..from };
                    assert_ne!(
                        key,
                        build_with(flipped, mask_join, f64_lower),
                        "{wave32:?} from {from:?}"
                    );
                }
            }
        }
        // One switch off is not the other off.
        assert_ne!(build_with(off, false, true), build_with(off, true, false));
    }

    #[test]
    fn only_listed_programs_translate_in_lockstep() {
        let listed = b"a listed container".as_slice();
        let hash = blake3::hash(listed).to_hex().as_str()[..16].to_ascii_uppercase();
        let list = Lockstep::listed(&format!("# checked\n{hash}  # one\n\n"));
        assert!(list.allows(listed));
        assert!(!list.allows(b"another"));
        assert!(Lockstep::from_setting(Some("all")).allows(b"another"));
        assert!(Lockstep::from_setting(Some("1")).allows(listed));
        for none in [Some("0"), Some("/no/such/list")] {
            assert!(!Lockstep::from_setting(none).allows(listed), "{none:?}");
        }
        assert!(Lockstep::from_setting(None).allows(listed), "unset is all");
        assert!(Lockstep::from_setting(Some("")).allows(listed), "empty is unset");
        let build = |lockstep| {
            translation_build(victory_shader::emit::Options {
                lockstep,
                ..runtime_options()
            })
        };
        assert_ne!(build(true), build(false));
    }

    #[test]
    fn the_ladder_takes_what_its_setting_names() {
        let listed = b"a listed container".as_slice();
        let hash = blake3::hash(listed).to_hex().as_str()[..16].to_ascii_uppercase();
        let list = Ladder::These(hashes(&format!("# checked\n{hash}  # one\n\n")));
        assert_eq!(list.mode(listed), Wave32::All);
        assert_eq!(list.mode(b"another"), Wave32::Off);
        assert_eq!(Ladder::from_setting(Some("exact")).mode(listed), Wave32::Exact);
        assert_eq!(Ladder::from_setting(Some("all")).mode(listed), Wave32::All);
        assert_eq!(Ladder::from_setting(Some("1")).mode(listed), Wave32::All);
        assert!(Lockstep::from_setting(Some("1")).allows(listed));
        for none in [Some(""), Some("0"), Some("/no/such/list")] {
            assert_eq!(Ladder::from_setting(none), Ladder::No, "{none:?}");
        }
        // Set at all, no program takes lockstep.
        for ladder in [list, Ladder::Exact, Ladder::All] {
            assert!(!container_options(listed, &ladder).lockstep);
        }
        let build = |wave32| {
            translation_build(victory_shader::emit::Options {
                wave32,
                ..runtime_options()
            })
        };
        assert_ne!(build(Wave32::Exact), build(Wave32::Off));
        assert_ne!(build(Wave32::All), build(Wave32::Exact));
    }
}
