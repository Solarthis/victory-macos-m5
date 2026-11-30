//! Where a draw's cost goes (`VICTORY_DRAWCOST=1`): counts and times of the
//! work each draw, dispatch and indirect execution brings with it, on the
//! title's recording threads and at submission, summed over 60 presented
//! frames and logged as one line (`victory_gpu::drawcost`).
//!
//! Off, every hook is one relaxed load and a branch: no clock is read and no
//! counter is touched. On, each thread adds to counters of its own (no
//! shared cache lines between recording threads); the line sums them all.
//! Times are read from the time-stamp counter (under Rosetta, the host's
//! 24 MHz counter scaled) and turned into milliseconds against the
//! wall clock over the whole run.
//!
//! What a line says, per presented frame (all values are means over the 60
//! frames, `ms` per frame unless marked per draw):
//! - `draws`: what ran on the host by kind (`direct`, `indexed`, `mesh`,
//!   indirect `ei`), dispatches (`disp`), what was dropped, and the
//!   indirect records the title asked for (`max`).
//! - `clamps`: indirect argument clamps hoisted into the list's prelude and
//!   inline (a compute dispatch between draws), and why inline.
//! - `record`: title-thread time binding draws (`prep`), inside the host's
//!   draw and indirect calls (`host`), recording inline clamps, refreshes
//!   asked for, descriptor slots mirrored and made, tables and root views
//!   made, render target and pipeline state changes, barriers.
//! - `breaks`: draws that follow a command which ends a render pass on a
//!   tile-based GPU (barrier, copy, clear, dispatch, clamp, target change).
//! - `submit`: `Host::execute` split into its parts, with the wait for the
//!   submission lock.
//! - `faults` (diagnostics builds): guard faults and protection changes.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

pub(crate) mod bind;
pub(crate) mod exact;

/// The counters. Names ending in `Ticks` are times.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum K {
    // What ran, by kind.
    Direct,
    Indexed,
    Mesh,
    IndDraw,
    IndMesh,
    IndDispatch,
    Dispatch,
    Dropped,
    /// Direct draws (plain and indexed) of at most 6 vertices in all
    /// (a quad), and of more than one instance; their vertices times
    /// instances.
    DirectTiny,
    DirectInstanced,
    DirectVertices,
    /// `ResolveQueryData` calls, and the occlusion (counting and binary)
    /// and other results they ask for (`crate::list`).
    QueryCalls,
    QueryOcclusion,
    QueryOther,
    /// Records asked for by indirect draws and mesh dispatches, and by
    /// indirect dispatches; calls with a count buffer; calls of one record.
    IndMax,
    IndMaxDispatch,
    IndCounted,
    IndSingle,
    // Indirect argument clamps.
    ClampHoisted,
    ClampInline,
    InlineUnknown,
    InlineOverlap,
    InlineChained,
    InlineOff,
    ClampTicks,
    /// Host lists cut so clamps go into a prelude (`crate::list`).
    ClampCuts,
    /// Mesh clamps put in the prelude by the early probe.
    ClampEarly,
    /// Clamp windows opened (one pass each) and the records they took
    /// (`crate::indirect::windowed`).
    WindowOpened,
    WindowRecords,
    /// Preludes that recorded hoisted clamps, their calls, the source
    /// buffers they read, and the clamp dispatches recorded for them
    /// (`crate::indirect::note_prelude`). Each call against the one before
    /// it in its prelude: the first, the same source buffer, kind and
    /// stride, another source buffer, another kind or stride, more than one
    /// record or a count buffer. In gather form (`VICTORY_CLAMP_GATHER`):
    /// passes, their rows, calls that kept a dispatch of their own.
    PreLists,
    PreClamps,
    PreBuffers,
    PreDispatches,
    PreFirst,
    PreSame,
    PreSource,
    PreKind,
    PreMulti,
    GatherPasses,
    GatherRows,
    GatherAlone,
    /// Inline clamps that no window took, by why: an indirect dispatch,
    /// more than one record or a count buffer, windows off, a record a
    /// window cannot hold. Windows opened, by why the call could not join
    /// the open one: none open, another buffer, kind or stride, a GPU write
    /// noted since it opened (its write generation), full.
    WinMissDispatch,
    WinMissMulti,
    WinMissOff,
    WinMissShape,
    WinOpenFresh,
    WinOpenKey,
    WinOpenGeneration,
    WinOpenFull,
    // Title-thread work.
    DrawPrepTicks,
    DispPrepTicks,
    HostCallTicks,
    HostCalls,
    TablesTicks,
    RootViewTicks,
    RefreshCalls,
    RefreshTicks,
    MirrorCalls,
    MirrorMade,
    MirrorTicks,
    /// In mirrors: waiting for the heap's slot lock, `prepare` (the host
    /// texture or copy a view needs), and making the host view itself.
    MirrorLockTicks,
    MirrorPrepareTicks,
    MirrorMakeTicks,
    /// Staged mirrors (`VICTORY_MIRROR_STAGED`): copying the staged view
    /// into the heap's slot under the lock.
    MirrorCopyTicks,
    /// Views made by kind, and those made in another slot already this
    /// period (the same interned view: what a cache of made views keyed
    /// by it would copy instead of make).
    MadeCbv,
    MadeSrvTexture,
    MadeSrvBuffer,
    MadeUav,
    MadeSampler,
    MadePlaced,
    MadeRepeat,
    FreshTables,
    FreshReused,
    FreshViews,
    RootViewsMade,
    RootViewsReused,
    TargetSets,
    TargetChanges,
    TargetViewsMade,
    PsoSets,
    RootSigSets,
    HeapSets,
    Constants,
    RootViewSets,
    VertexSets,
    Transitions,
    TitleBarriers,
    TitleUavBarriers,
    // Draws after a render-pass-ending command, by the command.
    Breaks,
    BreakBarrier,
    BreakCopy,
    BreakClear,
    BreakDispatch,
    BreakClamp,
    BreakTarget,
    BreakOther,
    // `Host::execute`.
    Submissions,
    Lists,
    SubLockTicks,
    SubPrepTicks,
    SubEvictTicks,
    SubSyncTicks,
    SubSyncTableTicks,
    SubSyncMemoryFallback,
    SubUploadsTicks,
    SubDeferredTicks,
    SubPreludeTicks,
    SubCallTicks,
    SubWaitTicks,
    SubBackTicks,
    /// `VICTORY_RETIRE_LATE`: waiting for the retire thread (the next
    /// submission, `Host::quiet`, a title fence's Signal, a present).
    SubRetireTicks,
    /// `VICTORY_SUBMIT_AHEAD`: a submission's sync of the heaps' records done
    /// ahead of the submission lock, while the one before it retires: its
    /// time, and the submissions that did it.
    SubAheadTicks,
    SubAhead,
    /// Title fence moves left to the retire thread (`Host::when_retired`).
    SubAheadSignals,
    Steps,
    StepRefresh,
    StepSlot,
    StepGpuWrite,
    StepOther,
    /// The view cache (`descriptor::view_cache`): views copied, made (and
    /// cached), made again after their owner went, not cacheable.
    CacheHits,
    CacheMisses,
    CacheStale,
    CacheUncached,
    /// Table slot steps looked up together (`VICTORY_SLOT_BATCH`) and the
    /// heap locks taken for them.
    SlotBatchSteps,
    SlotBatchLocks,
    /// Mirrors' `prepare` by what the view needs: a placed texture's
    /// resource (`resource::texture_at`), a resource object's host texture,
    /// a buffer view's host copy, nothing (constant buffers, samplers): the
    /// calls, their time, and those that made what they looked for (a
    /// resource, a host texture, an exact copy). `PrepForWrite`: prepares
    /// for a title write or heap sync (not a draw).
    PrepPlaced,
    PrepPlacedTicks,
    PrepPlacedMade,
    PrepTexture,
    PrepTextureTicks,
    PrepTextureMade,
    PrepBuffer,
    PrepBufferTicks,
    PrepBufferMade,
    PrepOther,
    PrepOtherTicks,
    PrepForWrite,
    /// `resource::texture_at` wherever it runs, by the caller's [`Phase`]
    /// (prepare, make, a mirror's remake check, `readable`, anything else),
    /// its time, the wait for its map's lock, its `current` check, the
    /// resources it made, and the answers the per-thread cache gave
    /// (`VICTORY_PREPARE_CACHE`).
    TexAtPrepare,
    TexAtMake,
    TexAtRemake,
    TexAtReadable,
    TexAtOther,
    TexAtTicks,
    TexAtLockTicks,
    TexAtCurrentTicks,
    TexAtMade,
    TexAtCached,
    /// A title texture's host texture (`resource::host_copy`,
    /// `host_resource`): calls, those that made it, time.
    HostGets,
    HostMade,
    HostTicks,
    /// `shadow::find`: calls, misses of its per-thread cache and their time.
    Finds,
    FindMisses,
    FindMissTicks,
    /// `shadow::exact` (copies of views off their copy's elements): calls,
    /// time, the wait for its map's lock (both takes, with
    /// `VICTORY_EXACT_OUTSIDE`), copies made, answers the per-thread cache
    /// gave (`VICTORY_PREPARE_CACHE`); the time making copies (a shared
    /// buffer's run and the copy), the part of it making the copy itself
    /// (its write tracking and marks), and copies made outside the lock
    /// that another thread's copy beat (given back).
    Exacts,
    ExactTicks,
    ExactLockTicks,
    ExactMade,
    ExactCached,
    ExactMakeTicks,
    ExactNewTicks,
    ExactLost,
    /// Inside an exact copy's making (`exact::making`, for the `exactcost`
    /// line): its run of a shared buffer (`Arena::take`, with the wait for
    /// its lock), its write tracking (`watch::track_copy`) and the parts of
    /// that asking the kernel whose memory the range is (`runtime_pages`)
    /// and waiting for the guards' lock, and its marks. Copies given back
    /// (dropped), the time, and the part of it giving back their tracking.
    ExactArenaTicks,
    ExactTrackTicks,
    ExactPagesTicks,
    ExactGuardsTicks,
    ExactMarksTicks,
    ExactDrops,
    ExactDropTicks,
    ExactDropTrackTicks,
    /// Copies given to `shadow::retain_exact` to hold (`VICTORY_EXACT_KEEP`).
    ExactKept,
    /// Exact copies tracking the pages of the copy they are cut from
    /// (`VICTORY_EXACT_PAGES`).
    ExactPagesFromCopy,
    /// `VICTORY_EXACT_BATCH`: trackers made without the guard lock, those
    /// registered (by anyone holding it alone), the registrar's turns and
    /// its time (waiting for the lock and registering), and trackers still
    /// waiting at their first take, registered there, and that wait.
    ExactDeferred,
    ExactRegistered,
    ExactRegistrarRounds,
    ExactRegistrarTicks,
    ExactRegisteredAtTake,
    ExactRegisterAtTakeTicks,
    /// Mirrors' remake checks (`needs_remake`: the slot's held texture
    /// against its view's), their time, the wait for the heap's kept lock.
    RemakeChecks,
    RemakeTicks,
    RemakeKeptTicks,
    /// Table entries' `readable` (what a draw reads made current: refreshes,
    /// uploads, states) and its time; mirrors answered by the slot's ready
    /// record without the slot lock.
    ReadableCalls,
    ReadableTicks,
    MirrorReady,
    /// The dispatch census (`crate::dispatch_census`): direct dispatches by
    /// group count, their groups, those of programs reading no group id;
    /// indirect ones of one record and with a count buffer; dispatches
    /// right after one of their host list, of the same pipeline, tables,
    /// state and group counts, and those whose groups would add up (the
    /// same state, no group id); those that reused the last one's tables
    /// or everything (`VICTORY_DISPATCH_MERGE`); dispatches left out for
    /// rays (`VICTORY_RT_MISS`).
    DispOneGroup,
    DispGroups8,
    DispGroups64,
    DispGroups512,
    DispGroupsMore,
    DispGroupsSum,
    DispGroupFree,
    DispIndirectSingle,
    DispIndirectCounted,
    DispAfterDispatch,
    DispSamePso,
    DispSameTables,
    DispSameState,
    DispSameArgs,
    DispSummable,
    DispReusedTables,
    DispReusedFull,
    DispRaysLeftOut,
    /// List upload memory (`crate::list`, list method 0x4a0): blocks asked
    /// for, those a kept block answered (`VICTORY_UPLOAD_POOL`), those a
    /// `VirtualAlloc2` made and its time; blocks let go, those kept for the
    /// next ask, those a `VirtualFree` freed and its time; the time the
    /// guards took to forget a block let go, and to clear a kept one. Under
    /// Wine every one of these calls holds or waits for the one lock that
    /// guard faults, `VirtualProtect` and `GetWriteWatch` take too.
    UploadAsked,
    UploadPooled,
    UploadMade,
    UploadMakeTicks,
    UploadLetGo,
    UploadKept,
    UploadFreed,
    UploadFreeTicks,
    UploadForgetTicks,
    UploadClearTicks,
    Count,
}

/// What a thread is doing when it looks something up, for the lookup
/// counters (`TexAt*`): set by [`phase`] for as long as its guard lives.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Phase {
    Other = 0,
    Prepare = 1,
    Make = 2,
    Remake = 3,
    Readable = 4,
}

thread_local! {
    static PHASE: std::cell::Cell<Phase> = const { std::cell::Cell::new(Phase::Other) };
}

/// Restores the phase before it when dropped.
pub(crate) struct PhaseGuard(Phase);

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        PHASE.with(|p| p.set(self.0));
    }
}

/// Marks this thread's lookups as made for `p` until the guard is dropped
/// (nothing when off).
#[inline]
pub(crate) fn phase(p: Phase) -> Option<PhaseGuard> {
    on().then(|| PhaseGuard(PHASE.with(|cell| cell.replace(p))))
}

/// The counter of a `texture_at` call made now, by this thread's phase.
#[inline]
pub(crate) fn texture_at_counter() -> K {
    match PHASE.with(std::cell::Cell::get) {
        Phase::Other => K::TexAtOther,
        Phase::Prepare => K::TexAtPrepare,
        Phase::Make => K::TexAtMake,
        Phase::Remake => K::TexAtRemake,
        Phase::Readable => K::TexAtReadable,
    }
}

const N: usize = K::Count as usize;

/// Why a draw's render pass may have ended since the last draw of its list.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Cause {
    Barrier = 1,
    Copy = 2,
    Clear = 4,
    Dispatch = 8,
    Clamp = 16,
    Target = 32,
    Other = 64,
}

/// A host list's commands since its last draw that end a render pass
/// ([`Cause`] bits), counted at its next draw.
#[derive(Default)]
pub(crate) struct Breaks(AtomicU8);

impl Breaks {
    /// A command that ends a render pass was recorded.
    #[inline]
    pub(crate) fn note(&self, cause: Cause) {
        if on() {
            self.0.fetch_or(cause as u8, Relaxed);
        }
    }

    /// A draw was recorded: counts what came before it since the last one.
    #[inline]
    pub(crate) fn draw(&self) {
        if !on() {
            return;
        }
        let causes = self.0.swap(0, Relaxed);
        if causes == 0 {
            return;
        }
        add(K::Breaks, 1);
        for k in break_counters(causes) {
            add(k, 1);
        }
    }

    /// The list starts again: nothing before its first draw ends a pass.
    pub(crate) fn clear(&self) {
        self.0.store(0, Relaxed);
    }
}

/// The counters of the causes in `causes` ([`Cause`] bits).
fn break_counters(causes: u8) -> impl Iterator<Item = K> {
    [
        (Cause::Barrier, K::BreakBarrier),
        (Cause::Copy, K::BreakCopy),
        (Cause::Clear, K::BreakClear),
        (Cause::Dispatch, K::BreakDispatch),
        (Cause::Clamp, K::BreakClamp),
        (Cause::Target, K::BreakTarget),
        (Cause::Other, K::BreakOther),
    ]
    .into_iter()
    .filter(move |&(bit, _)| causes & bit as u8 != 0)
    .map(|(_, k)| k)
}

/// 0 not asked yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the profile is on (`VICTORY_DRAWCOST=1`).
#[inline]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = crate::switch::on("VICTORY_DRAWCOST");
    if on {
        let _ = START.set((std::time::Instant::now(), ticks()));
        let (every, stages) = schedule();
        tracing::info!(stages, "draw cost profile on: one line every {every} presented frames");
    }
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// The clock and the tick count when the profile started.
static START: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

/// Presented frames per line, and the A/B stages they cycle through: 60
/// frames and one stage, or with `VICTORY_DRAWCOST_AB=<frames>` that many
/// frames per stage and `VICTORY_DRAWCOST_STAGES` stages (2 by default).
/// Each period's line names its stage; experiments switched `abK`
/// ([`experiment`]) are on in stages K and up, so one run measures each
/// change against the same scenes, period by period.
fn schedule() -> (u64, u8) {
    static SCHEDULE: std::sync::OnceLock<(u64, u8)> = std::sync::OnceLock::new();
    *SCHEDULE.get_or_init(|| {
        let number = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        match number("VICTORY_DRAWCOST_AB").filter(|&n| n > 0) {
            Some(frames) => (frames, number("VICTORY_DRAWCOST_STAGES").map_or(2, |n| n.clamp(1, 8) as u8)),
            None => (60, 1),
        }
    })
}

/// The A/B stage of the current period (0 without a schedule).
static STAGE: AtomicU8 = AtomicU8::new(0);

/// An experiment's switch, read once: off (`0`, or unset where it is off by
/// default), on (`1`, or unset where it is on by default), or `abK`: on
/// while the A/B stage is K or more (off without a profile or schedule).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Experiment {
    Off,
    On,
    Stage(u8),
}

impl Experiment {
    /// What a switch's value asks for.
    pub(crate) fn parse(value: Option<&str>, default: bool) -> Self {
        match value.map(str::trim) {
            None | Some("") => {
                if default {
                    Self::On
                } else {
                    Self::Off
                }
            }
            Some("0") => Self::Off,
            Some(v) => match v.strip_prefix("ab") {
                Some(k) => Self::Stage(k.parse().unwrap_or(1)),
                None => Self::On,
            },
        }
    }

    /// Whether the experiment is on now.
    #[inline]
    pub(crate) fn on(self) -> bool {
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Stage(k) => on() && STAGE.load(Relaxed) >= k,
        }
    }
}

/// The time-stamp counter.
#[inline]
fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: RDTSC has no preconditions.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        BASE.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

/// One thread's counters, on cache lines of their own.
#[repr(align(128))]
struct Counters([AtomicU64; N]);

/// Every thread's counters (never freed: a thread's counts outlive it).
static ALL: Mutex<Vec<&'static Counters>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: std::cell::Cell<Option<&'static Counters>> = const { std::cell::Cell::new(None) };
}

fn mine() -> &'static Counters {
    MINE.with(|mine| {
        mine.get().unwrap_or_else(|| {
            let made: &'static Counters = Box::leak(Box::new(Counters([const { AtomicU64::new(0) }; N])));
            ALL.lock().unwrap_or_else(|e| e.into_inner()).push(made);
            mine.set(Some(made));
            made
        })
    })
}

/// Adds `n` to counter `k` (nothing when off).
#[inline]
pub(crate) fn add(k: K, n: u64) {
    if on() {
        // Only this thread writes its counters: no line is shared.
        mine().0[k as usize].fetch_add(n, Relaxed);
    }
}

/// This thread's own count of `k` so far (0 when off): read before and
/// after a call, what the call added.
#[inline]
pub(crate) fn own(k: K) -> u64 {
    if on() { mine().0[k as usize].load(Relaxed) } else { 0 }
}

/// `VICTORY_RETIRE_LATE` is on: the line names the retire wait
/// (`crate::host::retire_late`).
pub(crate) static RETIRE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_SUBMIT_AHEAD` is asked for: the line names what was synced ahead
/// (`crate::host::submit_ahead`).
pub(crate) static SUBMIT_AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the submit section ends with when submissions retire late: the
/// time the title's threads waited for the retire thread
/// (`VICTORY_RETIRE_LATE`), and with `VICTORY_SUBMIT_AHEAD` the time
/// submissions spent syncing the heaps' records ahead of the submission
/// lock (not part of `prepare`) and how many did. Nothing with both off, so
/// the line is then as it was.
fn retire_section(retire_wait_ms: Option<f64>, ahead: Option<(f64, f64, f64)>) -> String {
    let mut text = String::new();
    if let Some(ms) = retire_wait_ms {
        text.push_str(&format!(", retire wait {ms:.1}"));
    }
    if let Some((ms, submissions, signals)) = ahead {
        text.push_str(&format!(", ahead-sync {ms:.1} ahead-submissions {submissions:.1} ahead-signals {signals:.1}"));
    }
    text
}

/// A span of time added to its counter when dropped.
pub(crate) struct Span {
    start: u64,
    k: K,
}

impl Drop for Span {
    fn drop(&mut self) {
        mine().0[self.k as usize].fetch_add(ticks().wrapping_sub(self.start), Relaxed);
    }
}

/// Times until the returned span is dropped (nothing when off).
#[inline]
pub(crate) fn span(k: K) -> Option<Span> {
    on().then(|| Span { start: ticks(), k })
}

/// The tick count now, for times kept outside the counters (0 when off).
#[inline]
pub(crate) fn now() -> u64 {
    if on() { ticks() } else { 0 }
}

/// Sums of every thread's counters.
fn totals() -> [u64; N] {
    let mut sum = [0u64; N];
    for c in ALL.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        for (s, v) in sum.iter_mut().zip(&c.0) {
            *s += v.load(Relaxed);
        }
    }
    sum
}

/// Instruction traps by kind (`victory_loader::trap_counts`: `clzero`,
/// `clzero` loops, `clwb`, `clwb` loops, `monitorx`/`mwaitx`, `rdpru`,
/// SSE4a), each one an exception the title's thread waits through.
pub const TRAP_KINDS: usize = 7;

/// Where the trap counts come from (the app sets it; the GPU crate does
/// not depend on the loader).
static TRAPS: std::sync::OnceLock<fn() -> [u64; TRAP_KINDS]> = std::sync::OnceLock::new();

/// Gives the profile the loader's instruction trap counts.
pub fn count_traps_with(source: fn() -> [u64; TRAP_KINDS]) {
    let _ = TRAPS.set(source);
}

fn traps() -> [u64; TRAP_KINDS] {
    TRAPS.get().map_or([0; TRAP_KINDS], |source| source())
}

/// A host view was made from `view` (interned as `key`): counted by kind,
/// and as a repeat when the same interned view was made already this
/// period (a lossy table: a collision only undercounts).
pub(crate) fn made_view(view: &crate::descriptor::View, key: u64) {
    use crate::descriptor::View;
    if !on() {
        return;
    }
    let kind = match view {
        View::Constant(..) => K::MadeCbv,
        View::Shader(resource, _) => {
            if crate::resource::buffer_bytes(*resource as crate::object::This).is_some() {
                K::MadeSrvBuffer
            } else {
                K::MadeSrvTexture
            }
        }
        View::Unordered(..) => K::MadeUav,
        View::Sampler(_) | View::ConsoleSampler(_) => K::MadeSampler,
        View::Placed(..) => K::MadePlaced,
    };
    add(kind, 1);
    const SEEN_BITS: u32 = 20;
    static SEEN: [AtomicU64; 1 << SEEN_BITS] = [const { AtomicU64::new(0) }; 1 << SEEN_BITS];
    let period = FRAMES.load(Relaxed) / schedule().0.max(1) + 1;
    let tagged = key ^ period.rotate_left(48);
    let h = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SEEN_BITS)) as usize;
    if SEEN[h].swap(tagged, Relaxed) == tagged {
        add(K::MadeRepeat, 1);
    }
}

/// Adds a direct draw of `vertices` vertices or indices and `instances`
/// instances to its size counters.
#[inline]
pub(crate) fn direct_size(vertices: u32, instances: u32) {
    if on() {
        let all = u64::from(vertices) * u64::from(instances);
        let c = &mine().0;
        c[K::DirectTiny as usize].fetch_add(u64::from(all <= 6), Relaxed);
        c[K::DirectInstanced as usize].fetch_add(u64::from(instances > 1), Relaxed);
        c[K::DirectVertices as usize].fetch_add(all, Relaxed);
    }
}

/// The last line's totals, the wall clock and tick count then, and the
/// diagnostics counters of [`crate::copystat`] then.
struct Last {
    sums: [u64; N],
    at: std::time::Instant,
    ticks: u64,
    traps: [u64; TRAP_KINDS],
    #[cfg(all(windows, feature = "diagnostics"))]
    faults: [u64; FAULTS],
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);
static FRAMES: AtomicU64 = AtomicU64::new(0);

#[cfg(all(windows, feature = "diagnostics"))]
const FAULTS: usize = 25;

/// Guard faults and their handler time, protection calls and time, write
/// watches and time, fallback copy time, move time, view queries, the
/// guard lock wait, protection and own-view writes, and partial-page
/// activity (`crate::copystat`, diagnostics builds).
#[cfg(all(windows, feature = "diagnostics"))]
fn faults() -> [u64; FAULTS] {
    use crate::copystat::{C, total};
    [
        total(C::GuardFaults),
        total(C::HandlerUs),
        total(C::ProtectCalls),
        total(C::ProtectUs),
        total(C::Watches),
        total(C::WatchUs),
        total(C::FallbackUs),
        total(C::MoveUs),
        total(C::ViewQueryUs),
        total(C::GuardWaitUs),
        total(C::ProtectQueries),
        total(C::ProtectKnown),
        total(C::OpenCalls),
        total(C::MarkOnly),
        total(C::OwnWrites),
        total(C::OwnBytes),
        total(C::GuardRested),
        total(C::OpenPages),
        total(C::ProtectPages),
        total(C::PartBytes),
        total(C::SubpageHeldBytes),
        total(C::SubpageGapBytes),
        total(C::SubpageTaken),
        total(C::SubpageStale),
        total(C::SubpageReleased),
    ]
}

/// Counts a presented frame; every [`EVERY`] frames logs the line.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    let frames = FRAMES.fetch_add(1, Relaxed) + 1;
    let (every, stages) = schedule();
    // Frame 1 starts the first period; frames every + 1, 2 every + 1, ...
    // end one.
    if every > 1 && frames % every != 1 {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let now_ticks = ticks();
    let sums = totals();
    let trap_sums = traps();
    #[cfg(all(windows, feature = "diagnostics"))]
    let fault_sums = faults();
    let Some(prev) = last.as_ref() else {
        *last = Some(Last {
            sums,
            at: now,
            ticks: now_ticks,
            traps: trap_sums,
            #[cfg(all(windows, feature = "diagnostics"))]
            faults: fault_sums,
        });
        return;
    };
    let wall = now.duration_since(prev.at).as_secs_f64();
    // Ticks per second over the whole run, which only gets more exact.
    let (start, start_ticks) = START.get().copied().unwrap_or((prev.at, prev.ticks));
    let elapsed = now.duration_since(start).as_secs_f64();
    let rate = if elapsed > 0.0 {
        now_ticks.wrapping_sub(start_ticks) as f64 / elapsed
    } else {
        1e9
    };
    let f = every as f64;
    let stage = STAGE.load(Relaxed);
    let d = |k: K| sums[k as usize].wrapping_sub(prev.sums[k as usize]) as f64;
    // Per frame: a count, and milliseconds of a time.
    let n = |k: K| d(k) / f;
    let ms = |k: K| d(k) / rate * 1e3 / f;
    let draws = n(K::Direct) + n(K::Indexed) + n(K::Mesh) + n(K::IndDraw) + n(K::IndMesh);
    let frame_ms = wall * 1e3 / f;
    let per_draw = |ms: f64| if draws > 0.0 { ms * 1e3 / draws } else { 0.0 };
    #[cfg(not(all(windows, feature = "diagnostics")))]
    let faults_text = String::new();
    #[cfg(all(windows, feature = "diagnostics"))]
    let faults_text = {
        let fd = |i: usize| fault_sums[i].wrapping_sub(prev.faults[i]) as f64 / f;
        format!(
            " | faults {:.0} ({:.1} ms in handler), protect {:.0} calls {:.1} ms, watches {:.0} {:.1} ms, \
             fallbacks {:.1} ms, moves {:.1} ms, view queries {:.1} ms, guard lock wait {:.1} ms, \
             protect pages {:.0}, region queries {:.0} known {:.0}, open calls {:.0} pages {:.0}, \
             marked only {:.0}, own writes {:.0} ({:.2} MB), rested {:.0} \
             | sub-page: part-mb {:.2} held-mb {:.2} gap-mb {:.2} taken {:.1} stale {:.1} released {:.1}",
            fd(0),
            fd(1) / 1e3,
            fd(2),
            fd(3) / 1e3,
            fd(4),
            fd(5) / 1e3,
            fd(6) / 1e3,
            fd(7) / 1e3,
            fd(8) / 1e3,
            fd(9) / 1e3,
            fd(18),
            fd(10),
            fd(11),
            fd(12),
            fd(17),
            fd(13),
            fd(14),
            fd(15) / 1e6,
            fd(16),
            fd(19) / 1e6,
            fd(20) / 1e6,
            fd(21) / 1e6,
            fd(22),
            fd(23),
            fd(24),
        )
    };
    let traps_text = {
        let t = |k: usize| trap_sums[k].wrapping_sub(prev.traps[k]) as f64 / f;
        format!(
            "{:.0}/frame: clzero {:.0} (loops {:.0}) clwb {:.0} (loops {:.0}) wait {:.0} rdpru {:.0} sse4a {:.0}",
            (0..TRAP_KINDS).map(t).sum::<f64>(),
            t(0),
            t(1),
            t(2),
            t(3),
            t(4),
            t(5),
            t(6),
        )
    };
    let sub = ms(K::SubPrepTicks) + ms(K::SubCallTicks) + ms(K::SubWaitTicks) + ms(K::SubBackTicks);
    // `VICTORY_RETIRE_LATE`: wait and copy-back above ran on the retire
    // thread; this is what the title's threads waited for it.
    let retire_text = retire_section(
        RETIRE_LATE.load(Relaxed).then(|| ms(K::SubRetireTicks)),
        SUBMIT_AHEAD.load(Relaxed).then(|| (ms(K::SubAheadTicks), n(K::SubAhead), n(K::SubAheadSignals))),
    );
    let cache_text = format!(
        " | cache copied {:.0} made {:.0} stale {:.0} uncached {:.0} | slot-batch steps {:.0} locks {:.0}",
        n(K::CacheHits),
        n(K::CacheMisses),
        n(K::CacheStale),
        n(K::CacheUncached),
        n(K::SlotBatchSteps),
        n(K::SlotBatchLocks),
    );
    // Mirrors' prepare by what the view needs, then the lookups wherever
    // they ran (each field named once per section: `tools/stages.py`).
    let prepare_text = format!(
        " | prepare: placed {:.0} placed-ms {:.1} placed-made {:.0}, texture {:.0} texture-ms {:.1} \
         texture-made {:.0}, buffer {:.0} buffer-ms {:.1} buffer-made {:.0}, other {:.0} other-ms {:.1}, \
         for-write {:.0}",
        n(K::PrepPlaced),
        ms(K::PrepPlacedTicks),
        n(K::PrepPlacedMade),
        n(K::PrepTexture),
        ms(K::PrepTextureTicks),
        n(K::PrepTextureMade),
        n(K::PrepBuffer),
        ms(K::PrepBufferTicks),
        n(K::PrepBufferMade),
        n(K::PrepOther),
        ms(K::PrepOtherTicks),
        n(K::PrepForWrite),
    );
    let tex_at = n(K::TexAtPrepare) + n(K::TexAtMake) + n(K::TexAtRemake) + n(K::TexAtReadable) + n(K::TexAtOther);
    let lookups_text = format!(
        " | lookups: texture-at {tex_at:.0} texture-at-ms {:.1} lock-ms {:.1} current-ms {:.1} \
         texture-at-made {:.0} texture-at-cached {:.0} (in prepare {:.0} make {:.0} remake {:.0} readable {:.0} \
         elsewhere {:.0}), host-gets {:.0} host-ms {:.1} host-made {:.0}, finds {:.0} find-misses {:.0} \
         find-miss-ms {:.1}, exacts {:.0} exact-ms {:.1} exact-lock-ms {:.1} exact-made {:.0} exact-cached {:.0} \
         exact-make-ms {:.1} exact-new-ms {:.1} exact-lost {:.0}, remake-checks {:.0} remake-ms {:.1} \
         kept-lock-ms {:.1}, readable {:.0} readable-ms {:.1}, mirrors-ready {:.0}",
        ms(K::TexAtTicks),
        ms(K::TexAtLockTicks),
        ms(K::TexAtCurrentTicks),
        n(K::TexAtMade),
        n(K::TexAtCached),
        n(K::TexAtPrepare),
        n(K::TexAtMake),
        n(K::TexAtRemake),
        n(K::TexAtReadable),
        n(K::TexAtOther),
        n(K::HostGets),
        ms(K::HostTicks),
        n(K::HostMade),
        n(K::Finds),
        n(K::FindMisses),
        ms(K::FindMissTicks),
        n(K::Exacts),
        ms(K::ExactTicks),
        ms(K::ExactLockTicks),
        n(K::ExactMade),
        n(K::ExactCached),
        ms(K::ExactMakeTicks),
        ms(K::ExactNewTicks),
        n(K::ExactLost),
        n(K::RemakeChecks),
        ms(K::RemakeTicks),
        ms(K::RemakeKeptTicks),
        n(K::ReadableCalls),
        ms(K::ReadableTicks),
        n(K::MirrorReady),
    );
    let gather_text = gather_section(&n);
    let list_memory_text = list_memory_section(&n, &ms);
    let dispatch_text = if crate::dispatch_census::on() {
        format!(
            " | dispatch census: direct {:.0} (one group {:.0}, 2-8 {:.0}, 9-64 {:.0}, 65-512 {:.0}, more {:.0}; \
             groups {:.0}; no group id {:.0}) indirect {:.0} (one record {:.0}, counted {:.0}); rays left out {:.0}; \
             after a dispatch {:.0}: same pipeline {:.0}, same tables {:.0}, same state {:.0}, same groups {:.0}, \
             summable {:.0}; merged {:.0} (full {:.0}, tables {:.0}){}",
            n(K::Dispatch),
            n(K::DispOneGroup),
            n(K::DispGroups8),
            n(K::DispGroups64),
            n(K::DispGroups512),
            n(K::DispGroupsMore),
            n(K::DispGroupsSum),
            n(K::DispGroupFree),
            n(K::IndDispatch),
            n(K::DispIndirectSingle),
            n(K::DispIndirectCounted),
            n(K::DispRaysLeftOut),
            n(K::DispAfterDispatch),
            n(K::DispSamePso),
            n(K::DispSameTables),
            n(K::DispSameState),
            n(K::DispSameArgs),
            n(K::DispSummable),
            n(K::DispReusedFull) + n(K::DispReusedTables),
            n(K::DispReusedFull),
            n(K::DispReusedTables),
            crate::dispatch_census::top(f, rate),
        )
    } else {
        String::new()
    };
    tracing::info!(
        target: "victory_gpu::drawcost",
        "drawcost {every} frames to {frames} stage {stage}: {frame_ms:.1} ms/frame, {draws:.0} draws/frame, \
         {:.1} us/draw | draws: direct {:.0} indexed {:.0} mesh {:.0} ei-draw {:.0} ei-mesh {:.0} \
         (max {:.0} records, {:.0} counted, {:.0} single) disp {:.0} ei-disp {:.0} (max {:.0}) \
         dropped {:.0}; direct tiny {:.0} instanced {:.0} vertices {:.0}; queries resolved {:.0} \
         (occlusion {:.0} other {:.0}) | clamps: hoisted {:.0} inline {:.0} (unknown write {:.0}, overlap {:.0}, \
         after inline {:.0}, batching off {:.0}) {:.1} ms, cuts {:.1}, early {:.0}, windows {:.0} took {:.0} | record: prep {:.1} ms ({:.1} us/draw) \
         disp-prep {:.1} ms, host calls {:.0} {:.1} ms ({:.1} us/call), tables {:.1} ms, root views {:.1} ms, \
         refreshes {:.0} {:.1} ms, mirrors {:.0} made {:.0} {:.1} ms (lock {:.1} prepare {:.1} make {:.1} copy {:.1}; \
         cbv {:.0} srv-tex {:.0} srv-buf {:.0} uav {:.0} sampler {:.0} placed {:.0}, repeats {:.0}), fresh tables {:.0} reused {:.0} \
         views {:.0}, root views made {:.0} reused {:.0}, targets set {:.0} changed {:.0} views made {:.0}, \
         pso {:.0} root sig {:.0} heaps {:.0} constants {:.0} root views {:.0} vertex {:.0}, \
         transitions {:.0}, title barriers {:.0} (uav {:.0}) | breaks {:.0} (barrier {:.0} copy {:.0} \
         clear {:.0} dispatch {:.0} clamp {:.0} target {:.0} other {:.0}) | submit {:.0} submissions \
         {:.0} lists {sub:.1} ms ({:.1} us/draw): lock wait {:.1}, prepare {:.1} (evict {:.1} \
         sync heaps {:.1} table {:.1} memory fallback {:.0} uploads {:.1} deferred {:.1} preludes {:.1}; steps {:.0}: refresh {:.0} \
         slot {:.0} gpu-write {:.0} other {:.0}), execute call {:.1}, wait {:.1}, copy-back {:.1}{retire_text} \
         | traps {traps_text}{faults_text}{cache_text}{prepare_text}{lookups_text}{gather_text}{list_memory_text}{dispatch_text}",
        per_draw(frame_ms),
        n(K::Direct),
        n(K::Indexed),
        n(K::Mesh),
        n(K::IndDraw),
        n(K::IndMesh),
        n(K::IndMax),
        n(K::IndCounted),
        n(K::IndSingle),
        n(K::Dispatch),
        n(K::IndDispatch),
        n(K::IndMaxDispatch),
        n(K::Dropped),
        n(K::DirectTiny),
        n(K::DirectInstanced),
        n(K::DirectVertices),
        n(K::QueryCalls),
        n(K::QueryOcclusion),
        n(K::QueryOther),
        n(K::ClampHoisted),
        n(K::ClampInline),
        n(K::InlineUnknown),
        n(K::InlineOverlap),
        n(K::InlineChained),
        n(K::InlineOff),
        ms(K::ClampTicks),
        n(K::ClampCuts),
        n(K::ClampEarly),
        n(K::WindowOpened),
        n(K::WindowRecords),
        ms(K::DrawPrepTicks),
        per_draw(ms(K::DrawPrepTicks)),
        ms(K::DispPrepTicks),
        n(K::HostCalls),
        ms(K::HostCallTicks),
        if n(K::HostCalls) > 0.0 { ms(K::HostCallTicks) * 1e3 / n(K::HostCalls) } else { 0.0 },
        ms(K::TablesTicks),
        ms(K::RootViewTicks),
        n(K::RefreshCalls),
        ms(K::RefreshTicks),
        n(K::MirrorCalls),
        n(K::MirrorMade),
        ms(K::MirrorTicks),
        ms(K::MirrorLockTicks),
        ms(K::MirrorPrepareTicks),
        ms(K::MirrorMakeTicks),
        ms(K::MirrorCopyTicks),
        n(K::MadeCbv),
        n(K::MadeSrvTexture),
        n(K::MadeSrvBuffer),
        n(K::MadeUav),
        n(K::MadeSampler),
        n(K::MadePlaced),
        n(K::MadeRepeat),
        n(K::FreshTables),
        n(K::FreshReused),
        n(K::FreshViews),
        n(K::RootViewsMade),
        n(K::RootViewsReused),
        n(K::TargetSets),
        n(K::TargetChanges),
        n(K::TargetViewsMade),
        n(K::PsoSets),
        n(K::RootSigSets),
        n(K::HeapSets),
        n(K::Constants),
        n(K::RootViewSets),
        n(K::VertexSets),
        n(K::Transitions),
        n(K::TitleBarriers),
        n(K::TitleUavBarriers),
        n(K::Breaks),
        n(K::BreakBarrier),
        n(K::BreakCopy),
        n(K::BreakClear),
        n(K::BreakDispatch),
        n(K::BreakClamp),
        n(K::BreakTarget),
        n(K::BreakOther),
        n(K::Submissions),
        n(K::Lists),
        per_draw(sub),
        ms(K::SubLockTicks),
        ms(K::SubPrepTicks),
        ms(K::SubEvictTicks),
        ms(K::SubSyncTicks),
        ms(K::SubSyncTableTicks),
        n(K::SubSyncMemoryFallback),
        ms(K::SubUploadsTicks),
        ms(K::SubDeferredTicks),
        ms(K::SubPreludeTicks),
        n(K::Steps),
        n(K::StepRefresh),
        n(K::StepSlot),
        n(K::StepGpuWrite),
        n(K::StepOther),
        ms(K::SubCallTicks),
        ms(K::SubWaitTicks),
        ms(K::SubBackTicks),
    );
    exact::line(every, frames, stage, rate, &ms, &n);
    bind::line(every, frames, stage, rate);
    *last = Some(Last {
        sums,
        at: now,
        ticks: now_ticks,
        traps: trap_sums,
        #[cfg(all(windows, feature = "diagnostics"))]
        faults: fault_sums,
    });
    if stages > 1 {
        STAGE.store((stage + 1) % stages, Relaxed);
    }
}

/// The line's ` | gather:` section: the preludes' hoisted clamps and their
/// dispatches, how each call follows the one before it in its prelude,
/// gather passes (`VICTORY_CLAMP_GATHER`), and why inline clamps had no
/// window or opened one. Every field is named once in the line, for the
/// lanes' unanchored readers (`tools/stages.py`).
fn gather_section(n: &dyn Fn(K) -> f64) -> String {
    format!(
        " | gather: prelude-lists {:.1} prelude-clamps {:.1} prelude-dispatches {:.1} source-buffers {:.1} \
         gather-passes {:.1} gather-rows {:.1} gather-alone {:.1}; after-last: first-call {:.1} same-key {:.1} \
         new-source {:.1} new-kind {:.1} multi-call {:.1}; window-miss: miss-dispatch {:.1} miss-multi {:.1} \
         miss-off {:.1} miss-shape {:.1}; window-open: open-fresh {:.1} open-key {:.1} open-generation {:.1} \
         open-full {:.1}",
        n(K::PreLists),
        n(K::PreClamps),
        n(K::PreDispatches),
        n(K::PreBuffers),
        n(K::GatherPasses),
        n(K::GatherRows),
        n(K::GatherAlone),
        n(K::PreFirst),
        n(K::PreSame),
        n(K::PreSource),
        n(K::PreKind),
        n(K::PreMulti),
        n(K::WinMissDispatch),
        n(K::WinMissMulti),
        n(K::WinMissOff),
        n(K::WinMissShape),
        n(K::WinOpenFresh),
        n(K::WinOpenKey),
        n(K::WinOpenGeneration),
        n(K::WinOpenFull),
    )
}

/// The line's ` | list-memory:` section: list upload memory (list method 0x4a0,
/// `crate::list`), per frame. `upload-asked` blocks were asked for:
/// `upload-pooled` came from kept blocks (`VICTORY_UPLOAD_POOL`),
/// `upload-made` from a `VirtualAlloc2` (`upload-make-ms`, summed over the
/// threads that called it). `upload-let-go` blocks were given up:
/// `upload-kept` stay for the next ask, `upload-freed` went by `VirtualFree`
/// (`upload-free-ms`); `upload-forget-ms` is the guards forgetting them and
/// `upload-clear-ms` the clearing of kept ones. Every field is named once in
/// the line, for the lanes' unanchored readers.
fn list_memory_section(n: &dyn Fn(K) -> f64, ms: &dyn Fn(K) -> f64) -> String {
    format!(
        " | list-memory: upload-asked {:.1} upload-pooled {:.1} upload-made {:.1} upload-make-ms {:.2} \
         upload-let-go {:.1} upload-kept {:.1} upload-freed {:.1} upload-free-ms {:.2} upload-forget-ms {:.2} \
         upload-clear-ms {:.2}",
        n(K::UploadAsked),
        n(K::UploadPooled),
        n(K::UploadMade),
        ms(K::UploadMakeTicks),
        n(K::UploadLetGo),
        n(K::UploadKept),
        n(K::UploadFreed),
        ms(K::UploadFreeTicks),
        ms(K::UploadForgetTicks),
        ms(K::UploadClearTicks),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list-memory section names each field once, and none of them is a
    /// word the rest of the line uses before a number.
    #[test]
    fn the_list_memory_section_names_its_fields_once() {
        let text = list_memory_section(&|_| 1.0, &|_| 2.0);
        let names: Vec<&str> = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|w| w[1].parse::<f64>().is_ok())
            .map(|w| w[0])
            .collect();
        assert_eq!(names.len(), 10, "{text}");
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "{names:?}");
        assert!(names.iter().all(|name| name.starts_with("upload-")), "{names:?}");
        // The gather section's fields keep their own names.
        let gather = gather_section(&|_| 1.0);
        assert!(names.iter().all(|name| !gather.contains(&format!(" {name} "))), "{gather}");
    }

    /// The gather section names each field once, and none of them is a
    /// word the rest of the line uses before a number.
    #[test]
    fn the_gather_section_names_its_fields_once() {
        let text = gather_section(&|_| 1.0);
        let names: Vec<&str> = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|w| w[1].trim_end_matches(';').parse::<f64>().is_ok())
            .map(|w| w[0])
            .collect();
        assert_eq!(names.len(), 20, "{text}");
        let mut unique = names.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), names.len(), "{names:?}");
        // Words the main line puts before its numbers.
        for word in [
            "hoisted", "inline", "windows", "took", "lists", "submissions", "preludes", "dispatch", "clamp", "steps", "first",
        ] {
            assert!(!names.contains(&word), "{word}");
        }
    }

    /// The retire part of the submit section: nothing with the switches
    /// off, and each field named once by a word the line uses nowhere else
    /// before a number.
    #[test]
    fn the_retire_section_is_empty_when_off_and_names_its_fields_once() {
        assert_eq!(retire_section(None, None), "");
        assert_eq!(retire_section(Some(12.34), None), ", retire wait 12.3");
        let text = retire_section(Some(80.0), Some((41.26, 9.0, 11.0)));
        assert_eq!(text, ", retire wait 80.0, ahead-sync 41.3 ahead-submissions 9.0 ahead-signals 11.0");
        // Words the main line puts before its numbers.
        for word in ["sync", "heaps", "submissions", "prepare", "lists", "deferred"] {
            assert!(!text.split_whitespace().any(|w| w == word), "{word}");
        }
    }

    #[test]
    fn each_cause_names_its_own_counter() {
        let named: Vec<usize> = break_counters(Cause::Barrier as u8 | Cause::Clamp as u8)
            .map(|k| k as usize)
            .collect();
        assert_eq!(named, [K::BreakBarrier as usize, K::BreakClamp as usize]);
        assert_eq!(break_counters(0).count(), 0);
        assert_eq!(break_counters(0x7f).count(), 7);
    }

    #[test]
    fn experiment_switches_read_as_documented() {
        use Experiment::*;
        assert_eq!(Experiment::parse(None, false), Off);
        assert_eq!(Experiment::parse(None, true), On);
        assert_eq!(Experiment::parse(Some("0"), true), Off);
        assert_eq!(Experiment::parse(Some("1"), false), On);
        assert_eq!(Experiment::parse(Some("ab"), false), Stage(1));
        assert_eq!(Experiment::parse(Some("ab2"), false), Stage(2));
    }

    #[test]
    fn a_threads_counts_reach_the_totals() {
        let before = totals()[K::StepOther as usize];
        // Straight to this thread's counters: the switch is read once per
        // process, from the environment.
        mine().0[K::StepOther as usize].fetch_add(3, Relaxed);
        std::thread::spawn(|| mine().0[K::StepOther as usize].fetch_add(4, Relaxed))
            .join()
            .unwrap();
        assert!(totals()[K::StepOther as usize] >= before + 7);
    }
}
