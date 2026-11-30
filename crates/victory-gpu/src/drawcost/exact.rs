//! Who asks `crate::shadow`'s exact copies for views off their copy's
//! elements, and what their copies cost (`VICTORY_DRAWCOST=1`).
//!
//! Every `exact` call is counted in a cell of its own: the caller this
//! thread works for ([`Caller`], set by [`caller`] where the work starts),
//! the kind of view it copies for ([`ViewKind`], set by [`kind`]), and the
//! size of the view's bytes. A cell keeps the calls and their time, the
//! copies made, the time making them (a shared buffer's run, the copy and its
//! write tracking) and the part of that in `Shadow::new_at` (the tracking and
//! marks), their bytes, and the copies another thread's beat. The callers
//! also count the copies made in a mirror's prepare and its make, and the
//! copies given back (dropped) while the thread worked for them.
//!
//! A copy made again after one of the same view died is counted by how many
//! presented frames ago that one died (`died-before`): what keeping copies a
//! few frames would have saved.
//!
//! Logged as one `exactcost` line after each `drawcost` line (same period,
//! same stage), with every caller and the ten cells that took the most time.
//! Off, every hook is the profile's one relaxed load.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{K, on, ticks};

/// The work a thread asked an exact copy for, set by [`caller`] for as
/// long as its guard lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Caller {
    /// None of the below.
    Other = 0,
    /// The title wrote a view into a shader-visible heap through the API
    /// (`descriptor::mirror`).
    TitleWrite,
    /// A host heap made late fills the slots the title wrote before
    /// (`Heap::host`).
    HeapMade,
    /// Heap sync of a submission's heaps on the submitting thread (or its
    /// workers): slots whose records changed, made again.
    SyncSubmit,
    /// The same on the heap-sync thread (`begin_sync_round`) and its workers.
    SyncRound,
    /// Heap sync of the table slots a submission names.
    SyncTable,
    /// The slots a submission's shaders read first (`make_read`).
    MakeRead,
    /// A draw's table entry mirrored on a recording thread
    /// (`draw::table_entry`).
    DrawTable,
    /// A draw's fresh table made (`make_at`).
    FreshTable,
    /// An unordered view cleared (`clear_unordered`).
    Clear,
    /// What a draw reads made ready (`draw::readable`).
    Readable,
    /// Heaps shaders index (`bindless`).
    Bindless,
    /// A slot published after its upload (`HostHeap::publish`).
    Publish,
    /// Unordered views made again (`remake_unordered`).
    RemakeUnordered,
}

pub(crate) const CALLERS: usize = 14;

const CALLER_NAMES: [&str; CALLERS] = [
    "other",
    "title-write",
    "heap-made",
    "sync-submit",
    "sync-round",
    "sync-table",
    "make-read",
    "draw-table",
    "fresh-table",
    "clear",
    "readable",
    "bindless",
    "publish",
    "remake-uav",
];

/// The kind of view a copy is asked for, set by [`kind`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum ViewKind {
    Other = 0,
    /// A constant buffer view (read as a raw buffer).
    Cbv,
    /// A shader resource view of a buffer resource.
    Srv,
    /// An unordered access view of a buffer resource.
    Uav,
    /// A shader resource view of buffer memory the title placed itself.
    PlacedSrv,
    /// An unordered access view of such memory.
    PlacedUav,
}

const KINDS: usize = 6;

const KIND_NAMES: [&str; KINDS] = ["other", "cbv", "srv", "uav", "placed-srv", "placed-uav"];

/// Size classes of a view's bytes, by their upper bound.
const SIZES: usize = 8;

const SIZE_NAMES: [&str; SIZES] = ["256", "1k", "4k", "16k", "64k", "256k", "1m", "big"];

fn size_class(len: u64) -> usize {
    match len {
        0..=256 => 0,
        257..=1024 => 1,
        1025..=4096 => 2,
        4097..=16384 => 3,
        16385..=65536 => 4,
        65537..=262_144 => 5,
        262_145..=1_048_576 => 6,
        _ => 7,
    }
}

/// A cell's counters.
#[derive(Clone, Copy)]
#[repr(usize)]
enum X {
    Calls,
    Ticks,
    Made,
    MakeTicks,
    NewTicks,
    Bytes,
    Lost,
}

const XN: usize = 7;

/// A caller's own counters.
#[derive(Clone, Copy)]
#[repr(usize)]
enum Y {
    /// Copies made in a mirror's prepare, in its make.
    MadePrepare,
    MadeMake,
    /// Copies given back, and the time.
    Drops,
    DropTicks,
}

const YN: usize = 4;

const CELLS: usize = CALLERS * KINDS * SIZES;

const N: usize = CELLS * XN + CALLERS * YN;

fn cell(caller: Caller, kind: ViewKind, len: u64) -> usize {
    ((caller as usize * KINDS) + kind as usize) * SIZES + size_class(len)
}

/// One thread's counters, on cache lines of their own.
#[repr(align(128))]
struct Counters([AtomicU64; N]);

/// Every thread's counters (never freed: a thread's counts outlive it).
static ALL: Mutex<Vec<&'static Counters>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Cell<Option<&'static Counters>> = const { Cell::new(None) };
    static CALLER: Cell<Caller> = const { Cell::new(Caller::Other) };
    static KIND: Cell<ViewKind> = const { Cell::new(ViewKind::Other) };
    /// This thread is making an exact copy ([`making`]): [`span`] times.
    static MAKING: Cell<bool> = const { Cell::new(false) };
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

fn add_x(at: usize, x: X, n: u64) {
    mine().0[at * XN + x as usize].fetch_add(n, Relaxed);
}

fn add_y(caller: Caller, y: Y, n: u64) {
    mine().0[CELLS * XN + caller as usize * YN + y as usize].fetch_add(n, Relaxed);
}

/// Restores the caller before it when dropped.
pub(crate) struct CallerGuard(Caller);

impl Drop for CallerGuard {
    fn drop(&mut self) {
        CALLER.with(|c| c.set(self.0));
    }
}

/// This thread works for `c` until the guard is dropped (nothing when off).
#[inline]
pub(crate) fn caller(c: Caller) -> Option<CallerGuard> {
    on().then(|| CallerGuard(CALLER.with(|cell| cell.replace(c))))
}

/// [`caller`], unless this thread works for a caller already (a round's
/// sync keeps its own).
#[inline]
pub(crate) fn caller_unless_set(c: Caller) -> Option<CallerGuard> {
    on().then(|| {
        CallerGuard(CALLER.with(|cell| {
            let was = cell.get();
            if was == Caller::Other {
                cell.set(c);
            }
            was
        }))
    })
}

/// The caller this thread works for (for work handed to other threads).
#[inline]
pub(crate) fn current() -> Caller {
    if on() { CALLER.with(Cell::get) } else { Caller::Other }
}

/// Restores the kind before it when dropped.
pub(crate) struct KindGuard(ViewKind);

impl Drop for KindGuard {
    fn drop(&mut self) {
        KIND.with(|c| c.set(self.0));
    }
}

/// This thread's copies are asked for views of kind `k` until the guard is
/// dropped (nothing when off).
#[inline]
pub(crate) fn kind(k: ViewKind) -> Option<KindGuard> {
    on().then(|| KindGuard(KIND.with(|cell| cell.replace(k))))
}

/// An `exact` call being timed: counted in its cell when dropped.
pub(crate) struct Call {
    start: u64,
    len: u64,
}

impl Drop for Call {
    fn drop(&mut self) {
        let at = cell(CALLER.with(Cell::get), KIND.with(Cell::get), self.len);
        add_x(at, X::Calls, 1);
        add_x(at, X::Ticks, ticks().wrapping_sub(self.start));
    }
}

/// Times an `exact` call of `len` bytes until the returned guard is dropped.
#[inline]
pub(crate) fn call(len: u64) -> Option<Call> {
    on().then(|| Call { start: ticks(), len })
}

/// Clears [`MAKING`] when dropped.
pub(crate) struct Making(u64);

impl Drop for Making {
    fn drop(&mut self) {
        MAKING.with(|m| m.set(false));
    }
}

/// This thread makes an exact copy until the guard is dropped: [`span`]s
/// time the parts (nothing when off).
#[inline]
pub(crate) fn making() -> Option<Making> {
    on().then(|| {
        MAKING.with(|m| m.set(true));
        Making(ticks())
    })
}

/// A span of `k` if this thread is making an exact copy ([`making`]).
#[inline]
pub(crate) fn span(k: K) -> Option<super::Span> {
    (on() && MAKING.with(Cell::get)).then(|| super::Span { start: ticks(), k })
}

/// A copy of `len` bytes at `address` was made: `making` (from
/// [`making`]) is its whole time, `new_ticks` its `Shadow::new_at`.
pub(crate) fn made(making: Option<Making>, address: u64, len: u64, new_ticks: u64) {
    let Some(making) = making else { return };
    let caller = CALLER.with(Cell::get);
    let at = cell(caller, KIND.with(Cell::get), len);
    add_x(at, X::Made, 1);
    add_x(at, X::MakeTicks, ticks().wrapping_sub(making.0));
    add_x(at, X::NewTicks, new_ticks);
    add_x(at, X::Bytes, len);
    match super::PHASE.with(Cell::get) {
        super::Phase::Prepare => add_y(caller, Y::MadePrepare, 1),
        super::Phase::Make => add_y(caller, Y::MadeMake, 1),
        _ => {}
    }
    died_before(address, len);
    drop(making);
}

/// A copy of `len` bytes this thread made lost to another thread's.
pub(crate) fn lost(len: u64) {
    if on() {
        add_x(cell(CALLER.with(Cell::get), KIND.with(Cell::get), len), X::Lost, 1);
    }
}

/// When copies of each view died (title address and length → the
/// presented frame), bounded (cleared at [`DIED_CAP`]).
static DIED: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);

const DIED_CAP: usize = 1 << 20;

/// Copies made again by how many presented frames before a copy of the same
/// view died: never (none died), the same frame, 1, 2, 3-4, 5-8, 9-32, more.
static AGES: [AtomicU64; AGE_CLASSES] = [const { AtomicU64::new(0) }; AGE_CLASSES];

const AGE_CLASSES: usize = 8;

const AGE_NAMES: [&str; AGE_CLASSES] = ["never", "f0", "f1", "f2", "f3-4", "f5-8", "f9-32", "older"];

fn age_class(frames: Option<u64>) -> usize {
    match frames {
        None => 0,
        Some(0) => 1,
        Some(1) => 2,
        Some(2) => 3,
        Some(3..=4) => 4,
        Some(5..=8) => 5,
        Some(9..=32) => 6,
        Some(_) => 7,
    }
}

fn died_before(address: u64, len: u64) {
    let frame = crate::queue::presented();
    let died = DIED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|m| m.remove(&(address, len)));
    AGES[age_class(died.map(|d| frame.saturating_sub(d)))].fetch_add(1, Relaxed);
}

/// A copy of `len` bytes at `address` was given back after `ticks` (its
/// run, marks and write tracking).
pub(crate) fn dropped(address: u64, len: u64, ticks: u64) {
    let caller = CALLER.with(Cell::get);
    add_y(caller, Y::Drops, 1);
    add_y(caller, Y::DropTicks, ticks);
    let frame = crate::queue::presented();
    let mut died = DIED.lock().unwrap_or_else(|e| e.into_inner());
    let map = died.get_or_insert_with(HashMap::new);
    if map.len() >= DIED_CAP {
        map.clear();
    }
    map.insert((address, len), frame);
}

/// The clock now (none when off), for [`elapsed`].
#[inline]
pub(crate) fn now() -> Option<u64> {
    on().then(ticks)
}

/// Ticks since `since` (from [`now`]; 0 for none).
#[inline]
pub(crate) fn elapsed(since: Option<u64>) -> u64 {
    since.map_or(0, |t| ticks().wrapping_sub(t))
}

/// Sums of every thread's counters.
fn totals() -> Vec<u64> {
    let mut sum = vec![0u64; N];
    for c in ALL.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        for (s, v) in sum.iter_mut().zip(&c.0) {
            *s += v.load(Relaxed);
        }
    }
    sum
}

/// The last line's totals and ages.
static LAST: Mutex<Option<(Vec<u64>, [u64; AGE_CLASSES])>> = Mutex::new(None);

/// The `exactcost` line of the period that just ended: `frames` presented
/// frames per period, `rate` ticks a second, `k_ms` and `k_n` the main
/// counters' milliseconds and counts per frame over the same period.
pub(super) fn line(every: u64, to: u64, stage: u8, rate: f64, k_ms: &dyn Fn(K) -> f64, k_n: &dyn Fn(K) -> f64) {
    let sums = totals();
    let ages: [u64; AGE_CLASSES] = std::array::from_fn(|i| AGES[i].load(Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some((prev, prev_ages)) = last.replace((sums.clone(), ages)) else {
        return;
    };
    let f = every as f64;
    let d = |i: usize| sums[i].wrapping_sub(prev[i]) as f64;
    let n = |i: usize| d(i) / f;
    let ms = |i: usize| d(i) / rate * 1e3 / f;
    let x = |c: usize, what: X| c * XN + what as usize;
    let y = |caller: usize, y: Y| CELLS * XN + caller * YN + y as usize;
    // Callers, by time.
    let mut callers: Vec<(usize, f64)> = (0..CALLERS)
        .map(|c| {
            let t = (0..KINDS * SIZES).map(|k| d(x(c * KINDS * SIZES + k, X::Ticks))).sum::<f64>();
            (c, t)
        })
        .collect();
    callers.sort_by(|a, b| b.1.total_cmp(&a.1));
    let caller_sum = |c: usize, what: X, per: f64| {
        (0..KINDS * SIZES).map(|k| d(x(c * KINDS * SIZES + k, what))).sum::<f64>() / per
    };
    let per_ms = rate / 1e3 * f;
    let by_caller = callers
        .iter()
        .filter(|&&(c, t)| t > 0.0 || d(y(c, Y::Drops)) > 0.0)
        .map(|&(c, _)| {
            format!(
                "{} calls {:.0} ms {:.1} made {:.1} make-ms {:.1} new-ms {:.1} prep {:.1} make {:.1} drops {:.1} drop-ms {:.1}",
                CALLER_NAMES[c],
                caller_sum(c, X::Calls, f),
                caller_sum(c, X::Ticks, per_ms),
                caller_sum(c, X::Made, f),
                caller_sum(c, X::MakeTicks, per_ms),
                caller_sum(c, X::NewTicks, per_ms),
                n(y(c, Y::MadePrepare)),
                n(y(c, Y::MadeMake)),
                n(y(c, Y::Drops)),
                ms(y(c, Y::DropTicks)),
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    // The ten cells that took the most time.
    let mut cells: Vec<(usize, f64)> = (0..CELLS).map(|c| (c, d(x(c, X::Ticks)))).filter(|&(_, t)| t > 0.0).collect();
    cells.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top = cells
        .iter()
        .take(10)
        .enumerate()
        .map(|(rank, &(c, _))| {
            let (caller, rest) = (c / (KINDS * SIZES), c % (KINDS * SIZES));
            let (kind, size) = (rest / SIZES, rest % SIZES);
            format!(
                "#{} {}/{}/{} calls {:.0} ms {:.1} made {:.1} make-ms {:.1} new-ms {:.1} kb {:.0} lost {:.1}",
                rank + 1,
                CALLER_NAMES[caller],
                KIND_NAMES[kind],
                SIZE_NAMES[size],
                n(x(c, X::Calls)),
                ms(x(c, X::Ticks)),
                n(x(c, X::Made)),
                ms(x(c, X::MakeTicks)),
                ms(x(c, X::NewTicks)),
                n(x(c, X::Bytes)) / 1024.0,
                n(x(c, X::Lost)),
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let total = |what: X| (0..CELLS).map(|c| d(x(c, what))).sum::<f64>();
    let ages_text = (0..AGE_CLASSES)
        .map(|i| format!("{} {:.1}", AGE_NAMES[i], ages[i].wrapping_sub(prev_ages[i]) as f64 / f))
        .collect::<Vec<_>>()
        .join(" ");
    tracing::info!(
        target: "victory_gpu::drawcost",
        "exactcost {every} frames to {to} stage {stage}: calls {:.0} ms {:.1} made {:.1} make-ms {:.1} new-ms {:.1} \
         kb {:.0} lost {:.1} | new: track-ms {:.1} pages-ms {:.1} guards-ms {:.1} marks-ms {:.1} arena-ms {:.1} \
         | drops {:.1} drop-ms {:.1} drop-track-ms {:.1} kept {:.1} from-copy {:.1} \
         | batch: deferred {:.1} registered {:.1} rounds {:.1} registrar-ms {:.1} at-take {:.1} at-take-ms {:.1} | died-before: {ages_text} | by caller: {by_caller} \
         | top: {top}",
        total(X::Calls) / f,
        total(X::Ticks) / per_ms,
        total(X::Made) / f,
        total(X::MakeTicks) / per_ms,
        total(X::NewTicks) / per_ms,
        total(X::Bytes) / f / 1024.0,
        total(X::Lost) / f,
        k_ms(K::ExactTrackTicks),
        k_ms(K::ExactPagesTicks),
        k_ms(K::ExactGuardsTicks),
        k_ms(K::ExactMarksTicks),
        k_ms(K::ExactArenaTicks),
        k_n(K::ExactDrops),
        k_ms(K::ExactDropTicks),
        k_ms(K::ExactDropTrackTicks),
        k_n(K::ExactKept),
        k_n(K::ExactPagesFromCopy),
        k_n(K::ExactDeferred),
        k_n(K::ExactRegistered),
        k_n(K::ExactRegistrarRounds),
        k_ms(K::ExactRegistrarTicks),
        k_n(K::ExactRegisteredAtTake),
        k_ms(K::ExactRegisterAtTakeTicks),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_and_classes_are_in_range() {
        assert_eq!(size_class(0), 0);
        assert_eq!(size_class(256), 0);
        assert_eq!(size_class(257), 1);
        assert_eq!(size_class(4096), 2);
        assert_eq!(size_class(u64::MAX), SIZES - 1);
        assert_eq!(cell(Caller::RemakeUnordered, ViewKind::PlacedUav, u64::MAX), CELLS - 1);
        assert_eq!(cell(Caller::Other, ViewKind::Other, 0), 0);
        assert_eq!(age_class(None), 0);
        assert_eq!(age_class(Some(0)), 1);
        assert_eq!(age_class(Some(4)), 4);
        assert_eq!(age_class(Some(33)), AGE_CLASSES - 1);
        assert_eq!(CALLER_NAMES.len(), CALLERS);
        assert_eq!(Caller::RemakeUnordered as usize, CALLERS - 1);
        assert_eq!(ViewKind::PlacedUav as usize, KINDS - 1);
    }

    #[test]
    fn a_threads_caller_and_kind_come_back_after_their_guards() {
        // Straight to the cells: the profile's switch is read once per
        // process, from the environment.
        CALLER.with(|c| c.set(Caller::SyncRound));
        KIND.with(|k| k.set(ViewKind::PlacedSrv));
        {
            let _caller = CallerGuard(CALLER.with(|cell| cell.replace(Caller::TitleWrite)));
            assert_eq!(CALLER.with(Cell::get), Caller::TitleWrite);
        }
        assert_eq!(CALLER.with(Cell::get), Caller::SyncRound);
        let at = cell(CALLER.with(Cell::get), KIND.with(Cell::get), 2048);
        let before = totals()[at * XN + X::Made as usize];
        add_x(at, X::Made, 2);
        assert!(totals()[at * XN + X::Made as usize] >= before + 2);
        CALLER.with(|c| c.set(Caller::Other));
        KIND.with(|k| k.set(ViewKind::Other));
    }
}
