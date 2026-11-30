//! Where a bind's time goes (`VICTORY_DRAWCOST=1`): the title-thread time
//! a draw's bind (`draw::State::prepare`, draws and mesh dispatches) and a
//! dispatch's (`draw::State::bind_dispatch`, direct and indirect) take, split
//! into its parts, per bind.
//!
//! A bind sets this thread's kind for as long as it runs ([`start`]); the
//! parts it reaches (its table mirrors, view lookups, D3D12 calls) are
//! timed into that kind's counters only while it does. The mirrors that
//! heap syncs and the title's view writes make on other paths are not in
//! them, as they are in the profile's own mirror counters.
//!
//! Parts nest: `tables` holds `mirror`, `readable`, `defer`, `pin` and
//! `fresh`; `mirror` holds `fast`, `fast-miss`, `lock`, `pages`, `prepare`,
//! `make`, `copy`, `book` and `uploads`; `book` holds `book-viewed`,
//! `book-keep` and `book-null`. `view-at` and `remake` are timed inside
//! `fast`/`fast-miss` and the slow path as well, `viewed-lock`, `kept-lock`
//! and `retire` inside the book parts (or, for `retire` with
//! `VICTORY_KEEP_AFTER`, after the slot's locks), and `calls` (time inside
//! the host's D3D12 `Set*` calls) inside whichever part makes them. Each
//! level's `rest` is what its parts leave of it.
//!
//! Logged as one `bindcost` line after each `drawcost` line (same period
//! and stage): per kind its binds a frame, and per bind the microseconds of
//! each part and the counts of what it did. Dispatch fields start `d-`,
//! draw fields `g-`; each is named once. Off, every hook is the profile's
//! one relaxed load.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{on, ticks};

/// What a bind binds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Kind {
    /// A draw or a mesh dispatch (graphics), direct or indirect.
    Draw = 0,
    /// A compute dispatch, direct or indirect.
    Dispatch = 1,
}

const KINDS: usize = 2;
const NONE: u8 = u8::MAX;

/// A bind's parts (times) and what it did (counts).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum P {
    // Times. The whole bind, then its parts.
    Total,
    /// Dispatches: the census and the merge comparison around the bind
    /// (`VICTORY_DISPATCH_CENSUS`, on with the profile unless `0`).
    Census,
    /// Rebind checks, the title-memory heap check, the writer note.
    Setup,
    /// Descriptor heaps set on the host list.
    Heaps,
    /// The root signature set.
    RootSig,
    /// The pipeline set, and the list's reference to it.
    Pso,
    /// The view heap's write-mark table and bitmap.
    Marks,
    /// Shaders indexing heaps (`crate::bindless`): the heap deferred,
    /// widened buffers noted.
    Bindless,
    /// The tables the shaders read (`State::tables`).
    Tables,
    /// User data: the root constants, with the root views' slots and
    /// offsets they name.
    Constants,
    /// Root CBV, SRV and UAV parameters.
    RootViews,
    /// View addresses and the title-memory page table.
    Memory,
    /// Draws: vertex and index buffers.
    Vertex,
    /// Draws: render target and depth states.
    Targets,
    // In tables.
    /// `HostHeap::mirror` of each table entry.
    Mirror,
    /// What each entry views made readable (`draw::readable`).
    Readable,
    /// The slot's check at submission deferred (`HostList::defer_slot`).
    Defer,
    /// The mirror's view pin let go (its resources' references).
    Pin,
    /// Tables made afresh in dynamic slots.
    Fresh,
    // In constants.
    /// Dynamic-slot views of root views (`State::root_view`).
    RootSlots,
    // In mirror.
    /// The slot was ready: answered without its lock.
    Fast,
    /// The ready check that did not answer.
    FastMiss,
    /// Waiting for the slot's lock (`made`).
    Lock,
    /// The synced-page stamp.
    Pages,
    /// What the view needs made (`prepare`).
    Prepare,
    /// The host view made (staged, cached or in place).
    Make,
    /// A staged view copied into the slot.
    Copy,
    /// The slot's bookkeeping: strides, addresses, marks, kept resources,
    /// what it views.
    Book,
    /// The background upload queue (`VICTORY_HEAP_WORKER`).
    Uploads,
    // In book.
    /// What the slot views that title memory feeds (`bindless::Viewed::set`).
    BookViewed,
    /// The host resource the slot holds swapped (`HostHeap::keep`), with
    /// what it gave up retired.
    BookKeep,
    /// A null view made where no host view was.
    BookNull,
    // Inside others.
    /// The view table lookup (`descriptor::view_at`: its read lock and the
    /// resources' references).
    ViewAt,
    /// The held-texture check (`needs_remake`).
    Remake,
    /// Waiting for the heap's viewed lock (inside `book-viewed`).
    ViewedLock,
    /// Waiting for the heap's kept lock (inside `book-keep`).
    KeptLock,
    /// What a slot gave up retired (the old resource, a held exact copy):
    /// inside `book-keep`, or after the slot's locks (`VICTORY_KEEP_AFTER`).
    Retire,
    /// Inside the host's D3D12 calls.
    Calls,
    /// Dispatches: the host pipeline looked up before the bind.
    Lookup,
    // Counts.
    Binds,
    Entries,
    Mirrors,
    Ready,
    Slow,
    Made,
    Same,
    Later,
    Retry,
    SetCalls,
    /// View lookups answered without the view table's lock
    /// (`VICTORY_VIEW_LOCAL`).
    Local,
    Count,
}

const N: usize = P::Count as usize;

/// The line's name of each counter (`Total` and `Binds` are named apart).
const NAMES: [&str; N] = [
    "us",
    "census",
    "setup",
    "heaps",
    "root-sig",
    "pso",
    "marks",
    "bindless",
    "tables",
    "constants",
    "root-views",
    "memory",
    "vertex",
    "targets",
    "mirror",
    "readable",
    "defer",
    "pin",
    "fresh",
    "root-slots",
    "fast",
    "fast-miss",
    "lock",
    "pages",
    "prepare",
    "make",
    "copy",
    "book",
    "uploads",
    "book-viewed",
    "book-keep",
    "book-null",
    "view-at",
    "remake",
    "viewed-lock",
    "kept-lock",
    "retire",
    "calls",
    "lookup",
    "binds",
    "entries",
    "mirrors",
    "ready",
    "slow",
    "made",
    "same",
    "later",
    "retry",
    "set-calls",
    "local",
];

/// Top-level parts of a bind, of its tables and of its mirrors: each
/// level's parts add up to it, with its `rest`.
const BIND_PARTS: [P; 13] = [
    P::Census,
    P::Setup,
    P::Heaps,
    P::RootSig,
    P::Pso,
    P::Marks,
    P::Bindless,
    P::Tables,
    P::Constants,
    P::RootViews,
    P::Memory,
    P::Vertex,
    P::Targets,
];
const TABLE_PARTS: [P; 5] = [P::Mirror, P::Readable, P::Defer, P::Pin, P::Fresh];
const MIRROR_PARTS: [P; 9] = [P::Fast, P::FastMiss, P::Lock, P::Pages, P::Prepare, P::Make, P::Copy, P::Book, P::Uploads];
const BOOK_PARTS: [P; 3] = [P::BookViewed, P::BookKeep, P::BookNull];
const INSIDE: [P; 8] = [P::RootSlots, P::ViewAt, P::Remake, P::ViewedLock, P::KeptLock, P::Retire, P::Calls, P::Lookup];
const COUNTS: [P; 10] = [
    P::Entries,
    P::Mirrors,
    P::Ready,
    P::Slow,
    P::Made,
    P::Same,
    P::Later,
    P::Retry,
    P::SetCalls,
    P::Local,
];

/// One thread's counters, on cache lines of their own.
#[repr(align(128))]
struct Counters([AtomicU64; KINDS * N]);

/// Every thread's counters (never freed: a thread's counts outlive it).
static ALL: Mutex<Vec<&'static Counters>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Cell<Option<&'static Counters>> = const { Cell::new(None) };
    /// The kind of the bind this thread runs ([`NONE`] outside one).
    static KIND: Cell<u8> = const { Cell::new(NONE) };
}

fn mine() -> &'static Counters {
    MINE.with(|mine| {
        mine.get().unwrap_or_else(|| {
            let made: &'static Counters = Box::leak(Box::new(Counters([const { AtomicU64::new(0) }; KINDS * N])));
            ALL.lock().unwrap_or_else(|e| e.into_inner()).push(made);
            mine.set(Some(made));
            made
        })
    })
}

#[inline]
fn add_at(kind: u8, p: P, n: u64) {
    // Only this thread writes its counters: no line is shared.
    mine().0[usize::from(kind) * N + p as usize].fetch_add(n, Relaxed);
}

/// A bind running: its kind is this thread's until it is dropped, and its
/// time and count are added then.
pub(crate) struct Bind {
    start: u64,
    kind: u8,
    before: u8,
}

impl Drop for Bind {
    fn drop(&mut self) {
        add_at(self.kind, P::Total, ticks().wrapping_sub(self.start));
        add_at(self.kind, P::Binds, 1);
        KIND.with(|k| k.set(self.before));
    }
}

/// A bind of `kind` starts on this thread (nothing when off).
#[inline]
pub(crate) fn start(kind: Kind) -> Option<Bind> {
    on().then(|| Bind {
        start: ticks(),
        kind: kind as u8,
        before: KIND.with(|k| k.replace(kind as u8)),
    })
}

/// A part being timed: added to its bind's kind when dropped.
pub(crate) struct Span {
    start: u64,
    kind: u8,
    p: P,
}

impl Drop for Span {
    fn drop(&mut self) {
        add_at(self.kind, self.p, ticks().wrapping_sub(self.start));
    }
}

/// The kind of the bind this thread runs, if the profile is on and one is.
#[inline]
fn current() -> Option<u8> {
    if !on() {
        return None;
    }
    let kind = KIND.with(Cell::get);
    (kind != NONE).then_some(kind)
}

/// Times part `p` of the bind this thread runs until the span is dropped
/// (nothing when off or outside a bind).
#[inline]
pub(crate) fn span(p: P) -> Option<Span> {
    current().map(|kind| Span { start: ticks(), kind, p })
}

/// Times part `p` for a bind of `kind` whether one runs or not (a part
/// before the bind starts: the pipeline lookup).
#[inline]
pub(crate) fn span_as(kind: Kind, p: P) -> Option<Span> {
    on().then(|| Span { start: ticks(), kind: kind as u8, p })
}

/// The clock now, inside a bind (none when off or outside one): for parts
/// that end on more than one path ([`add_since`]).
#[inline]
pub(crate) fn mark() -> Option<(u8, u64)> {
    current().map(|kind| (kind, ticks()))
}

/// Adds the time since `since` (from [`mark`]) to part `p`.
#[inline]
pub(crate) fn add_since(since: Option<(u8, u64)>, p: P) {
    if let Some((kind, start)) = since {
        add_at(kind, p, ticks().wrapping_sub(start));
    }
}

/// Counts `n` of `p` for the bind this thread runs (nothing outside one).
#[inline]
pub(crate) fn count(p: P, n: u64) {
    if let Some(kind) = current() {
        add_at(kind, p, n);
    }
}

/// A D3D12 call (or a few) on the host list: timed as `calls` and counted.
#[inline]
pub(crate) fn calls(n: u64) -> Option<Span> {
    current().map(|kind| {
        add_at(kind, P::SetCalls, n);
        Span { start: ticks(), kind, p: P::Calls }
    })
}

/// Sums of every thread's counters.
fn totals() -> Vec<u64> {
    let mut sum = vec![0u64; KINDS * N];
    for c in ALL.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        for (s, v) in sum.iter_mut().zip(&c.0) {
            *s += v.load(Relaxed);
        }
    }
    sum
}

/// The last line's totals.
static LAST: Mutex<Option<Vec<u64>>> = Mutex::new(None);

/// One kind's section: binds a frame, then per bind its time in each part
/// (microseconds) and what it did (counts).
fn section(prefix: &str, d: &dyn Fn(P) -> f64, frames: f64, rate: f64) -> String {
    let binds = d(P::Binds);
    let per = |p: P| if binds > 0.0 { d(p) / binds } else { 0.0 };
    let us = |p: P| per(p) / rate * 1e6;
    let field = |p: P| format!("{prefix}-{} {:.2}", NAMES[p as usize], us(p));
    let level = |parts: &[P], of: P, rest: &str| {
        let sum: f64 = parts.iter().map(|&p| us(p)).sum();
        let mut text: Vec<String> = parts.iter().map(|&p| field(p)).collect();
        text.push(format!("{prefix}-{rest} {:.2}", us(of) - sum));
        text.join(" ")
    };
    let counts: Vec<String> = COUNTS
        .iter()
        .map(|&p| format!("{prefix}-{} {:.2}", NAMES[p as usize], per(p)))
        .collect();
    let inside: Vec<String> = INSIDE.iter().map(|&p| field(p)).collect();
    format!(
        "{prefix}-binds {:.1} {prefix}-ms {:.1} {} | {prefix}-parts: {} | {prefix}-in-tables: {} | {prefix}-in-mirror: {} \
         | {prefix}-in-book: {} | {prefix}-inside: {} | {prefix}-counts: {}",
        binds / frames,
        d(P::Total) / rate * 1e3 / frames,
        field(P::Total),
        level(&BIND_PARTS, P::Total, "rest"),
        level(&TABLE_PARTS, P::Tables, "tables-rest"),
        level(&MIRROR_PARTS, P::Mirror, "mirror-rest"),
        level(&BOOK_PARTS, P::Book, "book-rest"),
        inside.join(" "),
        counts.join(" "),
    )
}

/// The `bindcost` line of the period that just ended: `every` presented
/// frames per period, `rate` ticks a second.
pub(super) fn line(every: u64, to: u64, stage: u8, rate: f64) {
    let sums = totals();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(prev) = last.replace(sums.clone()) else {
        return;
    };
    let f = every as f64;
    let text = (0..KINDS)
        .map(|k| {
            let d = |p: P| sums[k * N + p as usize].wrapping_sub(prev[k * N + p as usize]) as f64;
            section(["g", "d"][k], &d, f, rate)
        })
        .collect::<Vec<_>>();
    tracing::info!(
        target: "victory_gpu::drawcost",
        "bindcost {every} frames to {to} stage {stage}: dispatch {} | draw {}",
        text[1],
        text[0],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names a line gives its numbers.
    fn names(text: &str) -> Vec<String> {
        text.split_whitespace()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|w| w[1].parse::<f64>().is_ok())
            .map(|w| w[0].to_owned())
            .collect()
    }

    /// Each kind's section names every field once, all with the kind's
    /// prefix, and no two kinds share a name.
    #[test]
    fn the_bindcost_sections_name_their_fields_once() {
        assert_eq!(NAMES.len(), N);
        let d = |p: P| p as usize as f64 + 1.0;
        let mut all = Vec::new();
        for prefix in ["g", "d"] {
            let text = section(prefix, &d, 60.0, 1e9);
            let names = names(&text);
            // binds, ms, us, 13 parts + rest, 5 + rest, 9 + rest, 3 + rest, 8 inside, 10 counts.
            assert_eq!(names.len(), 3 + 14 + 6 + 10 + 4 + 8 + 10, "{text}");
            let mut unique = names.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), names.len(), "{names:?}");
            assert!(names.iter().all(|n| n.starts_with(&format!("{prefix}-"))), "{names:?}");
            all.extend(names);
        }
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n);
    }

    /// Per bind: each part's ticks over the binds, in microseconds, and a
    /// level's rest is what its parts leave.
    #[test]
    fn parts_are_per_bind_and_rests_add_up() {
        // 4 binds, 400 us in all at 1 GHz; tables 200 us of which mirror 120.
        let d = |p: P| match p {
            P::Binds => 4.0,
            P::Total => 400_000.0,
            P::Tables => 200_000.0,
            P::Mirror => 120_000.0,
            P::Fast => 40_000.0,
            P::Mirrors => 12.0,
            _ => 0.0,
        };
        let text = section("d", &d, 2.0, 1e9);
        assert!(text.starts_with("d-binds 2.0 d-ms 0.2 d-us 100.00 "), "{text}");
        assert!(text.contains(" d-tables 50.00 "), "{text}");
        assert!(text.contains(" d-rest 50.00 "), "{text}");
        assert!(text.contains(" d-mirror 30.00 "), "{text}");
        assert!(text.contains(" d-tables-rest 20.00 "), "{text}");
        assert!(text.contains(" d-fast 10.00 "), "{text}");
        assert!(text.contains(" d-mirror-rest 20.00 "), "{text}");
        assert!(text.contains(" d-mirrors 3.00 "), "{text}");
    }

    /// Outside a bind nothing is timed or counted; inside one, its kind's
    /// counters are, and the kind before it comes back after.
    #[test]
    fn parts_count_only_inside_a_bind_of_their_kind() {
        // Straight to the counters: the profile's switch is read once per
        // process, from the environment.
        KIND.with(|k| k.set(NONE));
        let before = totals();
        KIND.with(|k| k.set(Kind::Dispatch as u8));
        add_at(KIND.with(Cell::get), P::Mirrors, 3);
        KIND.with(|k| k.set(NONE));
        let after = totals();
        assert_eq!(after[N + P::Mirrors as usize], before[N + P::Mirrors as usize] + 3);
        assert_eq!(after[P::Mirrors as usize], before[P::Mirrors as usize]);
    }
}
