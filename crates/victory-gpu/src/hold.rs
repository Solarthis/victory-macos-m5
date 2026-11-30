//! Work a queue holds back (decision 0007, "Queues wait on memory values").
//!
//! The console's lists wait on memory values (`Wait32BitValueX`,
//! `Wait64BitValueX`) that lists on other queues write at their end
//! (`Write32/64BitValueBottomOfPipeX`): Grand Theft Auto VI's four compute
//! queues start each list with a wait for the frame's value of a word that
//! a graphics list writes, and some lists wait again after their first
//! commands. Our submissions run to completion when the title makes them,
//! so a queue here is a FIFO of what the title submitted to it: segments of
//! lists (a list is cut where it waits after commands, `crate::list`), its
//! Signals and its fence Waits, in their order. The head of a queue runs
//! once its waits hold; consecutive heads that may run go to the host GPU
//! together (a piece); after every piece the heads of all queues are tested
//! again until none can move. Order within a queue never changes, only the
//! interleaving across queues.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A wait for a memory value, as a list records it: the value at `address`
/// (`bytes` 4 or 8, the 32-bit form masked) compared with `reference` by a
/// D3D12 comparison function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValueWait {
    pub(crate) address: u64,
    pub(crate) bytes: u8,
    pub(crate) comparison: u32,
    pub(crate) reference: u64,
    pub(crate) mask: u64,
}

/// D3D12 comparison functions (`D3D12_COMPARISON_FUNC`).
const NEVER: u32 = 1;
const LESS: u32 = 2;
const EQUAL: u32 = 3;
const LESS_EQUAL: u32 = 4;
const GREATER: u32 = 5;
const NOT_EQUAL: u32 = 6;
const GREATER_EQUAL: u32 = 7;
const ALWAYS: u32 = 8;

impl ValueWait {
    /// Whether it holds with `read` giving the memory's value: `None` for a
    /// comparison we do not know (counted by the caller, taken as holding)
    /// and for memory that cannot be read (taken as not holding).
    pub(crate) fn holds(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Option<bool> {
        if !(NEVER..=ALWAYS).contains(&self.comparison) {
            return None;
        }
        let value = read(self.address, self.bytes)? & self.mask;
        let reference = self.reference;
        Some(match self.comparison {
            NEVER => false,
            LESS => value < reference,
            EQUAL => value == reference,
            LESS_EQUAL => value <= reference,
            GREATER => value > reference,
            NOT_EQUAL => value != reference,
            GREATER_EQUAL => value >= reference,
            _ => true,
        })
    }
}

/// What a queue holds, in its order.
pub(crate) enum Item<S> {
    /// A list segment and the waits at its start.
    Segment(S, Vec<ValueWait>),
    /// A fence Signal: the fence and its value.
    Signal(usize, u64),
    /// A fence Wait: until the fence reaches the value.
    FenceWait(usize, u64),
}

/// What a pump did, for the frame's accounting.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Pumped {
    /// Pieces given to the host GPU, and the segments in them.
    pub(crate) pieces: u32,
    pub(crate) segments: u32,
    /// Of those, segments that had waited (not run when submitted): their
    /// queue and how long.
    pub(crate) waited: Vec<(usize, Duration)>,
    /// Waits with a comparison we do not know (taken as holding).
    pub(crate) unknown: u32,
    /// Queues whose pieces went to the host GPU in another queue's run
    /// ([`Held::join_queues`]): a run of three queues' pieces counts two.
    pub(crate) joined: u32,
}

/// Every queue's held work.
pub(crate) struct Held<S> {
    queues: Vec<(usize, Fifo<S>)>,
}

/// A queue's items, each with when it was pushed, whether it is fresh
/// (not yet found waiting) and whether [`Held::blocked_heads`] has seen it.
type Fifo<S> = VecDeque<(Item<S>, Instant, bool, bool)>;

impl<S> Default for Held<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Held<S> {
    pub(crate) const fn new() -> Self {
        Held { queues: Vec::new() }
    }
}

#[cfg(test)]
thread_local! {
    /// [`Held::join_queues`] for the tests of one thread.
    static JOIN_FOR_TESTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A bottom-of-pipe write of a value: address, value, bytes.
pub(crate) type ValueWrite = (u64, u64, u8);

impl ValueWait {
    /// Whether it would hold once `write` lands on the memory `read` gives.
    pub(crate) fn met_by(&self, write: ValueWrite, read: &dyn Fn(u64, u8) -> Option<u64>) -> bool {
        let (at, value, bytes) = write;
        let (start, len) = (self.address, u64::from(self.bytes.min(8)));
        if at >= start.saturating_add(len) || at.saturating_add(u64::from(bytes)) <= start {
            return false;
        }
        let mut memory = read(self.address, self.bytes).unwrap_or(0).to_le_bytes();
        for (i, byte) in value.to_le_bytes().into_iter().take(usize::from(bytes.min(8))).enumerate() {
            if let Some(offset) = (at + i as u64).checked_sub(start)
                && offset < len
            {
                memory[offset as usize] = byte;
            }
        }
        self.holds(&|_, _| Some(u64::from_le_bytes(memory))) == Some(true)
    }
}

/// Where the submission that will write what a blocked head waits for is:
/// sent to the host GPU and not yet retired, still held in a queue, or
/// neither (diagnostics, `VICTORY_DRAWCOST=1`). Ordered: a head with several
/// unmet waits takes the worst.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Writer {
    Sent,
    Held,
    Unknown,
}

/// The [`Writer`] of a head with the unmet waits `unmet`.
pub(crate) fn writer(
    unmet: &[ValueWait],
    sent: &[ValueWrite],
    held: &[ValueWrite],
    read: &dyn Fn(u64, u8) -> Option<u64>,
) -> Writer {
    let of = |wait: &ValueWait| {
        if sent.iter().any(|&w| wait.met_by(w, read)) {
            Writer::Sent
        } else if held.iter().any(|&w| wait.met_by(w, read)) {
            Writer::Held
        } else {
            Writer::Unknown
        }
    };
    unmet.iter().map(of).max().unwrap_or(Writer::Unknown)
}

/// What the pump needs from the outside world.
pub(crate) struct World<'a, S> {
    /// A memory value (address, bytes).
    pub(crate) read: &'a dyn Fn(u64, u8) -> Option<u64>,
    /// A fence's value.
    pub(crate) fence: &'a dyn Fn(usize) -> u64,
    /// Runs a piece (a queue, its segments in order) to completion, the
    /// bottom-of-pipe writes included.
    pub(crate) run: &'a mut dyn FnMut(usize, Vec<S>),
    /// Signals a fence.
    pub(crate) signal: &'a mut dyn FnMut(usize, u64),
}

impl<S> Held<S> {
    /// Appends `item` to `queue`'s FIFO, marked fresh: whether it waited is
    /// decided by its first test.
    pub(crate) fn push(&mut self, queue: usize, item: Item<S>) {
        let now = Instant::now();
        match self.queues.iter_mut().find(|(q, _)| *q == queue) {
            Some((_, items)) => items.push_back((item, now, true, false)),
            None => self.queues.push((queue, VecDeque::from([(item, now, true, false)]))),
        }
    }

    /// Whether `pump` coalesces consecutive `Segment` + `Signal` items on the
    /// same queue into a single `run` call when `VICTORY_COALESCE_SUBMIT=1`.
    fn coalesce_signals() -> bool {
        #[cfg(test)]
        {
            false
        }
        #[cfg(not(test))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var("VICTORY_COALESCE_SUBMIT").is_ok_and(|v| v != "0")
            })
        }
    }

    /// Whether `pump` gives what every queue may run in one pass to the host
    /// GPU as one run, the signals behind it after it
    /// (`VICTORY_JOIN_QUEUES=1`, off by default: a run a queue).
    ///
    /// Each run is a host submission with costs of its own whatever it
    /// holds: the heaps' records brought up to date, title memory refreshed
    /// (the same copies, and the guards taken again, every time), a wait for
    /// the GPU, and copy-back of what shaders wrote. A frame of the world
    /// was 15 of them (fast-a2b). The compute queues wait for a word a
    /// graphics list writes at its end, and become free together.
    ///
    /// Pieces of different queues may run in any order with no wait
    /// between them, as on the console, where their queues run beside each
    /// other: a piece is joined only if its waits held before any of the
    /// pass ran, so none waits for another's writes. A queue's order and
    /// its signals' places in it stay as they were; a signal behind a
    /// joined piece comes after the whole run, never before its own work.
    fn join_queues() -> bool {
        #[cfg(test)]
        {
            JOIN_FOR_TESTS.with(std::cell::Cell::get)
        }
        #[cfg(not(test))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_QUEUES").is_some_and(|v| v != "0"))
        }
    }

    /// Total queued items across all queues.
    pub(crate) fn len(&self) -> usize {
        self.queues.iter().map(|(_, items)| items.len()).sum()
    }

    /// Runs every queue's heads that may run, until none can.
    pub(crate) fn pump(&mut self, w: &mut World<S>) -> Pumped {
        let mut done = Pumped::default();
        let coalesce = Self::coalesce_signals();
        let join = Self::join_queues();
        loop {
            let mut moved = false;
            // With `join`: the pieces of the pass in one run (by the first
            // queue that has one), then every signal behind them.
            let mut joined: Vec<S> = Vec::new();
            let mut joined_by = (0, 0u32);
            let mut joined_signals: Vec<(usize, u64)> = Vec::new();
            for (queue, items) in &mut self.queues {
                let mut piece = Vec::new();
                let mut deferred_signals: Vec<(usize, u64)> = Vec::new();
                loop {
                    let ready = match items.front_mut() {
                        None => false,
                        Some((Item::Segment(_, waits), since, fresh, _)) => {
                            let mut ok = true;
                            for wait in waits.iter() {
                                match wait.holds(w.read) {
                                    Some(true) => {}
                                    Some(false) => ok = false,
                                    None => done.unknown += 1,
                                }
                            }
                            if !ok {
                                *fresh = false;
                            } else if !*fresh {
                                done.waited.push((*queue, since.elapsed()));
                            }
                            ok
                        }
                        // A Signal or Wait keeps its place: the piece before
                        // it runs first (unless coalescing signals on this
                        // queue, or joining queues: then it waits for the run).
                        Some((Item::Signal(..), ..)) => {
                            if !coalesce && !join && !piece.is_empty() {
                                (w.run)(*queue, std::mem::take(&mut piece));
                                done.pieces += 1;
                            }
                            true
                        }
                        Some((Item::FenceWait(fence, value), _, fresh, _)) => {
                            let ok = (w.fence)(*fence) >= *value;
                            if !ok {
                                *fresh = false;
                            }
                            ok
                        }
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match items.pop_front().map(|(item, ..)| item) {
                        Some(Item::Segment(s, _)) => {
                            piece.push(s);
                            done.segments += 1;
                        }
                        Some(Item::Signal(fence, value)) => {
                            if (coalesce || join) && !piece.is_empty() {
                                deferred_signals.push((fence, value));
                            } else {
                                (w.signal)(fence, value);
                            }
                        }
                        Some(Item::FenceWait(..)) | None => {}
                    }
                }
                if join {
                    if !piece.is_empty() {
                        if joined.is_empty() {
                            joined_by.0 = *queue;
                        }
                        joined_by.1 += 1;
                        joined.extend(piece);
                    }
                    joined_signals.extend(deferred_signals);
                    continue;
                }
                if !piece.is_empty() {
                    (w.run)(*queue, piece);
                    done.pieces += 1;
                }
                for (fence, value) in deferred_signals {
                    (w.signal)(fence, value);
                }
            }
            if !joined.is_empty() {
                (w.run)(joined_by.0, joined);
                done.pieces += 1;
                done.joined += joined_by.1 - 1;
            }
            for (fence, value) in joined_signals {
                (w.signal)(fence, value);
            }
            if !moved {
                break;
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        done
    }

    /// The queues still holding work: (queue, items, how long the head
    /// waited, the head's waits that do not hold).
    pub(crate) fn blocked(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Vec<(usize, usize, Duration, Vec<ValueWait>)> {
        self.queues
            .iter()
            .filter_map(|(q, items)| {
                let (head, since, ..) = items.front()?;
                let unmet = match head {
                    Item::Segment(_, waits) => waits.iter().filter(|w| w.holds(read) == Some(false)).copied().collect(),
                    _ => Vec::new(),
                };
                Some((*q, items.len(), since.elapsed(), unmet))
            })
            .collect()
    }

    /// The unmet waits of each queue's head segment that cannot run, and
    /// marks those heads seen; with `new_only`, heads seen before are left
    /// out.
    pub(crate) fn blocked_heads(&mut self, new_only: bool, read: &dyn Fn(u64, u8) -> Option<u64>) -> Vec<Vec<ValueWait>> {
        self.queues
            .iter_mut()
            .filter_map(|(_, items)| {
                let (Item::Segment(_, waits), _, _, seen) = items.front_mut()? else {
                    return None;
                };
                if new_only && *seen {
                    return None;
                }
                let unmet: Vec<ValueWait> = waits.iter().filter(|w| w.holds(read) == Some(false)).copied().collect();
                if unmet.is_empty() {
                    return None;
                }
                *seen = true;
                Some(unmet)
            })
            .collect()
    }

    /// Every held segment.
    pub(crate) fn held_segments(&self) -> impl Iterator<Item = &S> {
        self.queues.iter().flat_map(|(_, items)| items.iter()).filter_map(|(item, ..)| match item {
            Item::Segment(s, _) => Some(s),
            _ => None,
        })
    }

    /// Whether no queue holds anything.
    pub(crate) fn is_empty(&self) -> bool {
        self.queues.is_empty()
    }

    /// Whether `queue` holds anything.
    pub(crate) fn holds_work(&self, queue: usize) -> bool {
        self.queues.iter().any(|(q, items)| *q == queue && !items.is_empty())
    }

    /// Releases work held longer than `limit` at the heads of blocked
    /// queues, as if its waits held: the count of segments forced.
    // shortcut: a safety valve against waits nothing will satisfy (a write
    // we do not emulate), which would hold the title's fences back until
    // its 30 s watchdog ends the run; remove once runs show it never fires.
    pub(crate) fn force_older_than(&mut self, limit: Duration) -> Vec<(usize, Vec<ValueWait>)> {
        let mut forced = Vec::new();
        for (q, items) in &mut self.queues {
            if let Some((Item::Segment(_, waits), since, ..)) = items.front_mut()
                && since.elapsed() >= limit
            {
                forced.push((*q, std::mem::take(waits)));
            }
        }
        forced
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Memory, fences and a log of what ran, for a recording executor.
    #[derive(Default)]
    struct Fake {
        memory: HashMap<u64, u64>,
        fences: HashMap<usize, u64>,
        log: Vec<String>,
        /// Bottom-of-pipe writes of each segment: (address, value).
        writes: HashMap<&'static str, Vec<(u64, u64)>>,
    }

    fn ge(address: u64, reference: u64) -> ValueWait {
        ValueWait { address, bytes: 8, comparison: GREATER_EQUAL, reference, mask: u64::MAX }
    }

    fn pump(held: &mut Held<&'static str>, fake: &RefCell<Fake>) -> Pumped {
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        let fence = |f: usize| *fake.borrow().fences.get(&f).unwrap_or(&0);
        let mut run = |q: usize, segments: Vec<&'static str>| {
            let mut f = fake.borrow_mut();
            for s in &segments {
                for (a, v) in f.writes.get(s).cloned().unwrap_or_default() {
                    f.memory.insert(a, v);
                }
            }
            f.log.push(format!("q{q}: {}", segments.join(" ")));
        };
        let mut signal = |fence: usize, value: u64| {
            let mut f = fake.borrow_mut();
            f.fences.insert(fence, value);
            f.log.push(format!("signal {fence} {value}"));
        };
        held.pump(&mut World { read: &read, fence: &fence, run: &mut run, signal: &mut signal })
    }

    #[test]
    fn comparisons_test_the_masked_value() {
        let read = |_, _| Some(0x1_0000_0005);
        let w = |comparison, reference| ValueWait { address: 8, bytes: 4, comparison, reference, mask: 0xffff_ffff };
        let expect = [(NEVER, false), (LESS, false), (EQUAL, true), (LESS_EQUAL, true), (GREATER, false), (NOT_EQUAL, false), (GREATER_EQUAL, true), (ALWAYS, true)];
        for (cmp, holds) in expect {
            assert_eq!(w(cmp, 5).holds(&read), Some(holds), "comparison {cmp}");
        }
        assert_eq!(w(LESS, 6).holds(&read), Some(true));
        assert_eq!(w(GREATER, 4).holds(&read), Some(true));
        assert_eq!(w(0, 5).holds(&read), None, "unknown comparison");
        assert_eq!(w(9, 5).holds(&read), None);
        assert_eq!(w(EQUAL, 5).holds(&|_, _| None), None, "unreadable memory");
    }

    /// The compute queue's list waits for a value the graphics queue's list
    /// writes at its end: it runs after it.
    #[test]
    fn a_list_waits_for_another_queues_write() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().writes.insert("draw", vec![(0x100, 7)]);
        let mut held = Held::default();
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.pieces, p.segments), (0, 0), "held: the value is not there");
        assert!(held.holds_work(2));
        held.push(1, Item::Segment("draw", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: draw", "q2: depth"]);
        assert_eq!((p.pieces, p.segments, p.waited.len()), (2, 2, 1));
        assert_eq!(p.waited[0].0, 2);
        assert!(!held.holds_work(2));
    }

    /// A blocked head's writer: sent before held before unknown, the worst
    /// of its waits; each head is new once.
    #[test]
    fn a_blocked_head_names_where_its_writer_is() {
        let read = |_, _| Some(3);
        let (a, b) = (ge(0x100, 4), ge(0x200, 4));
        assert!(a.met_by((0x100, 4, 8), &read));
        assert!(a.met_by((0x100, 4, 4), &read));
        assert!(!a.met_by((0x100, 3, 8), &read), "too small");
        assert!(!a.met_by((0x108, 4, 8), &read), "elsewhere");
        assert_eq!(writer(&[a], &[(0x100, 4, 8)], &[(0x100, 5, 8)], &read), Writer::Sent);
        assert_eq!(writer(&[a], &[], &[(0x100, 5, 8)], &read), Writer::Held);
        assert_eq!(writer(&[a, b], &[(0x100, 4, 8)], &[(0x200, 4, 8)], &read), Writer::Held);
        assert_eq!(writer(&[a, b], &[(0x100, 4, 8)], &[], &read), Writer::Unknown);
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        pump(&mut held, &fake);
        assert_eq!(held.blocked_heads(true, &read).len(), 1);
        assert_eq!(held.blocked_heads(true, &read).len(), 0);
        assert_eq!(held.blocked_heads(false, &read).len(), 1);
        assert_eq!(held.held_segments().count(), 1);
    }

    #[test]
    fn a_wait_that_holds_defers_nothing() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().memory.insert(0x100, 9);
        let mut held = Held::default();
        held.push(2, Item::Segment("a", vec![ge(0x100, 7)]));
        held.push(2, Item::Segment("b", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: a b"], "one piece");
        assert_eq!((p.pieces, p.waited.len()), (1, 0));
    }

    /// A list's second segment waits for a value the other queue writes
    /// after reading what the first segment wrote: the cut is what lets
    /// both make progress.
    #[test]
    fn chained_waits_across_two_queues() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.writes.insert("c1", vec![(0x10, 1)]);
            f.writes.insert("g1", vec![(0x20, 1)]);
            f.writes.insert("c2", vec![(0x30, 1)]);
        }
        let mut held = Held::default();
        // Compute: [wait 0x08][c1, writes 0x10][wait 0x20][c2, writes 0x30].
        held.push(2, Item::Segment("c1", vec![ge(0x08, 1)]));
        held.push(2, Item::Segment("c2", vec![ge(0x20, 1)]));
        // Graphics: [g0, writes 0x08], [wait 0x10][g1, writes 0x20], [wait 0x30][g2].
        held.push(1, Item::Segment("g0", vec![]));
        fake.borrow_mut().writes.insert("g0", vec![(0x08, 1)]);
        held.push(1, Item::Segment("g1", vec![ge(0x10, 1)]));
        held.push(1, Item::Segment("g2", vec![ge(0x30, 1)]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q1: g0", "q2: c1", "q1: g1", "q2: c2", "q1: g2"]);
        assert!(held.blocked(&|_, _| Some(0)).is_empty());
    }

    /// Order within a queue never changes: a later segment whose waits hold
    /// does not pass a held one.
    #[test]
    fn a_queue_keeps_its_order() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("first", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("second", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: first second"]);
    }

    /// A Signal behind held work is delivered after it: the title's fence
    /// (and its memory) does not move before the work ran.
    #[test]
    fn a_signal_waits_for_the_work_before_it() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("work", vec![ge(0x100, 1)]));
        held.push(2, Item::Signal(5, 3));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().fences.get(&5), None, "not signalled yet");
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: work", "signal 5 3", "q2: after"]);
    }

    #[test]
    fn a_fence_wait_holds_its_queue() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::FenceWait(5, 2));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        held.push(1, Item::Signal(5, 2));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["signal 5 2", "q2: after"]);
    }

    /// The frame ends with work held: it stays held (and is reported), and
    /// the next frame's write releases it.
    #[test]
    fn work_held_at_the_frames_end_stays_held() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("late", vec![ge(0x100, 2)]));
        held.push(2, Item::Signal(5, 1));
        pump(&mut held, &fake);
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        assert!(!held.is_empty());
        let blocked = held.blocked(&read);
        assert_eq!(blocked.len(), 1);
        assert_eq!((blocked[0].0, blocked[0].1, blocked[0].3.clone()), (2, 2, vec![ge(0x100, 2)]));
        fake.borrow_mut().memory.insert(0x100, 2);
        let p = pump(&mut held, &fake);
        assert_eq!(p.waited.len(), 1);
        assert!(held.is_empty());
        assert_eq!(fake.borrow().log, ["q2: late", "signal 5 1"]);
    }

    /// Runs `f` with [`Held::join_queues`] on for this thread.
    fn joining<R>(f: impl FnOnce() -> R) -> R {
        JOIN_FOR_TESTS.with(|j| j.set(true));
        let r = f();
        JOIN_FOR_TESTS.with(|j| j.set(false));
        r
    }

    /// `VICTORY_JOIN_QUEUES`: what three queues may run at once goes to the
    /// host GPU as one run, and each signal behind it after the run.
    #[test]
    fn joined_queues_run_as_one() {
        joining(|| {
            let fake = RefCell::new(Fake::default());
            let mut held = Held::default();
            held.push(1, Item::Segment("draw", vec![]));
            held.push(1, Item::Signal(5, 1));
            held.push(2, Item::Segment("cull", vec![]));
            held.push(3, Item::Segment("light", vec![]));
            held.push(3, Item::Signal(6, 1));
            let p = pump(&mut held, &fake);
            assert_eq!(fake.borrow().log, ["q1: draw cull light", "signal 5 1", "signal 6 1"]);
            assert_eq!((p.pieces, p.segments, p.joined), (1, 3, 2));
            assert!(held.is_empty());
        });
    }

    /// A queue waiting for what a joined piece writes is not in its run: it
    /// is tested again once the run is done, with the others it frees.
    #[test]
    fn a_queue_waiting_for_a_joined_write_runs_after_the_run() {
        joining(|| {
            let fake = RefCell::new(Fake::default());
            fake.borrow_mut().writes.insert("draw", vec![(0x100, 7)]);
            let mut held = Held::default();
            held.push(1, Item::Segment("draw", vec![]));
            held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
            held.push(3, Item::Segment("free", vec![]));
            held.push(4, Item::Segment("also", vec![ge(0x100, 7)]));
            let p = pump(&mut held, &fake);
            assert_eq!(fake.borrow().log, ["q1: draw free", "q2: depth also"]);
            assert_eq!((p.pieces, p.segments, p.joined), (2, 4, 2));
            assert_eq!(p.waited.len(), 2, "depth and also waited");
        });
    }

    /// Joining keeps every queue's own order and each cut's wait: two
    /// queues taking turns run as they did one queue at a time.
    #[test]
    fn joined_chained_waits_keep_their_order() {
        joining(|| {
            let fake = RefCell::new(Fake::default());
            {
                let mut f = fake.borrow_mut();
                f.writes.insert("c1", vec![(0x10, 1)]);
                f.writes.insert("g0", vec![(0x08, 1)]);
                f.writes.insert("g1", vec![(0x20, 1)]);
                f.writes.insert("c2", vec![(0x30, 1)]);
            }
            let mut held = Held::default();
            held.push(2, Item::Segment("c1", vec![ge(0x08, 1)]));
            held.push(2, Item::Segment("c2", vec![ge(0x20, 1)]));
            held.push(1, Item::Segment("g0", vec![]));
            held.push(1, Item::Segment("g1", vec![ge(0x10, 1)]));
            held.push(1, Item::Segment("g2", vec![ge(0x30, 1)]));
            let p = pump(&mut held, &fake);
            assert_eq!(fake.borrow().log, ["q1: g0", "q2: c1", "q1: g1", "q2: c2", "q1: g2"]);
            assert_eq!(p.joined, 0, "never two at once");
        });
    }

    /// A signal with nothing of its queue before it in the pass is given at
    /// once, even with another queue's piece waiting for the run; one behind
    /// work of its own waits for the run.
    #[test]
    fn joined_signals_wait_only_for_their_own_queues_work() {
        joining(|| {
            let fake = RefCell::new(Fake::default());
            let mut held = Held::default();
            held.push(1, Item::Segment("a", vec![]));
            held.push(2, Item::Signal(9, 4));
            held.push(3, Item::Segment("b", vec![]));
            held.push(3, Item::Signal(7, 2));
            let p = pump(&mut held, &fake);
            assert_eq!(fake.borrow().log, ["signal 9 4", "q1: a b", "signal 7 2"]);
            assert_eq!((p.pieces, p.joined), (1, 1));
        });
    }

    /// A fence a joined queue signals frees a queue waiting for it only
    /// after the run, in the next pass.
    #[test]
    fn a_fence_wait_on_a_joined_signal_runs_after_it() {
        joining(|| {
            let fake = RefCell::new(Fake::default());
            let mut held = Held::default();
            held.push(2, Item::FenceWait(5, 1));
            held.push(2, Item::Segment("after", vec![]));
            held.push(1, Item::Segment("work", vec![]));
            held.push(1, Item::Signal(5, 1));
            pump(&mut held, &fake);
            assert_eq!(fake.borrow().log, ["q1: work", "signal 5 1", "q2: after"]);
        });
    }

    #[test]
    fn unknown_comparisons_are_counted_and_do_not_hold_work() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        let odd = ValueWait { address: 0x100, bytes: 4, comparison: 12, reference: 1, mask: 0xffff_ffff };
        held.push(2, Item::Segment("odd", vec![odd]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.segments, p.unknown), (1, 1));
    }

    #[test]
    fn the_valve_releases_only_old_heads() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("stuck", vec![ge(0x100, 1)]));
        assert!(held.force_older_than(Duration::from_secs(60)).is_empty());
        let forced = held.force_older_than(Duration::ZERO);
        assert_eq!(forced, [(2, vec![ge(0x100, 1)])]);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["q2: stuck"]);
    }
}
