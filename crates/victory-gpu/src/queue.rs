//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Queue>(this)
}

#[cfg(windows)]
fn coalesce_submit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_COALESCE_SUBMIT").is_ok_and(|v| v != "0"))
}

#[cfg(windows)]
fn ensure_pump_timer() {
    static TIMER: std::sync::Once = std::sync::Once::new();
    TIMER.call_once(|| {
        let _ = std::thread::Builder::new().name("victory held work".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(2));
            pump_held_if_free(Why::Timer);
        });
    });
}

/// Queues the lists' host lists behind what the queue holds, and runs what
/// may run (`crate::hold`; decision 0007).
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        let mut held = held();
        for &l in lists {
            for segment in crate::list::segments(l) {
                let waits = segment.waits();
                held.push(this as usize, Item::Segment(segment, waits));
            }
        }
        account().submissions += 1;
        if coalesce_submit() && held.len() < 128 {
            ensure_pump_timer();
            return;
        }
        pump(&mut held, Why::Submission);
        return;
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// What ran held work: the title's submission, a queue's Signal or Wait, a
/// CPU fence call, PresentX, or our timer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    Submission,
    Signal,
    Wait,
    Fence,
    Present,
    Timer,
}

#[cfg(windows)]
use crate::hold::Item;

/// Every queue's held work.
#[cfg(windows)]
type Holding = crate::hold::Held<std::sync::Arc<crate::host::HostList>>;

#[cfg(windows)]
static HELD: std::sync::Mutex<Holding> = std::sync::Mutex::new(crate::hold::Held::new());

#[cfg(windows)]
fn held() -> std::sync::MutexGuard<'static, Holding> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs held work that may run now (`why` for the frame line).
pub(crate) fn pump_held(why: Why) {
    #[cfg(windows)]
    pump(&mut held(), why);
    #[cfg(not(windows))]
    let _ = why;
}

/// `VICTORY_PUMP_ON_RETIRE` (`1`, or `abK` with the draw cost profile's A/B
/// schedule; off by default): held work is tested after every retired
/// submission's bottom-of-pipe writes, not only after one whose retirement
/// moved a fence, so a segment those writes release does not wait for the
/// 2 ms timer.
#[cfg(windows)]
fn pump_on_retire() -> crate::drawcost::Experiment {
    static ASKED: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let asked = parse_pump_on_retire(std::env::var("VICTORY_PUMP_ON_RETIRE").ok().as_deref());
        if asked != crate::drawcost::Experiment::Off {
            tracing::info!(?asked, "VICTORY_PUMP_ON_RETIRE: held work is tested after every retired submission");
        }
        asked
    })
}

fn parse_pump_on_retire(value: Option<&str>) -> crate::drawcost::Experiment {
    crate::drawcost::Experiment::parse(value, false)
}

/// Whether a retired submission is followed by a pump of held work.
fn pumps_after_retire(moved_a_fence: bool, on_retire: bool) -> bool {
    moved_a_fence || on_retire
}

/// A submission has retired, its bottom-of-pipe writes made; `moved_a_fence`:
/// work that waited for it ran ([`crate::host::Host::when_retired`]).
#[cfg(windows)]
pub(crate) fn pump_retired(moved_a_fence: bool) {
    if pumps_after_retire(moved_a_fence, pump_on_retire().on()) {
        pump_held_if_free(Why::Fence);
    }
}

/// The value writes of lists sent to the host GPU and not yet made, by list
/// (diagnostics: where a blocked head's writer is).
#[cfg(windows)]
type Sent = Vec<(usize, Vec<crate::hold::ValueWrite>)>;

#[cfg(windows)]
static SENT: std::sync::Mutex<Sent> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn sent() -> std::sync::MutexGuard<'static, Sent> {
    SENT.lock().unwrap_or_else(|e| e.into_inner())
}

/// `list` goes to the host GPU (nothing without the draw cost profile).
#[cfg(windows)]
fn note_sent(list: &crate::host::HostList) {
    if !crate::drawcost::on() {
        return;
    }
    let writes = list.value_writes();
    if !writes.is_empty() {
        sent().push((std::ptr::from_ref(list) as usize, writes));
    }
}

/// `list`'s bottom-of-pipe writes are made.
#[cfg(windows)]
pub(crate) fn note_written(list: &crate::host::HostList) {
    if !crate::drawcost::on() {
        return;
    }
    let mut sent = sent();
    if let Some(i) = sent.iter().position(|s| s.0 == std::ptr::from_ref(list) as usize) {
        sent.remove(i);
    }
}

/// Counts blocked heads (only those not counted before, with `new_only`) by
/// where their writer is: sent, held, unknown.
#[cfg(windows)]
fn count_writers(held: &mut Holding, new_only: bool) -> [u32; 3] {
    let mut counts = [0; 3];
    // Held while memory is read: no write leaves the list meanwhile.
    let sent = sent();
    let heads = held.blocked_heads(new_only, &read_value);
    if heads.is_empty() {
        return counts;
    }
    let in_flight: Vec<crate::hold::ValueWrite> = sent.iter().flat_map(|s| s.1.iter().copied()).collect();
    let queued: Vec<crate::hold::ValueWrite> = held.held_segments().flat_map(|s| s.value_writes()).collect();
    for unmet in heads {
        counts[crate::hold::writer(&unmet, &in_flight, &queued, &read_value) as usize] += 1;
    }
    counts
}

/// How many items queues hold, if the held-work lock is free (`None`: a
/// pump or a title call has it): for the stall line of `crate::host`.
#[cfg(windows)]
pub(crate) fn held_len() -> Option<usize> {
    HELD.try_lock().ok().map(|held| held.len())
}

/// The same unless another thread is at it (calls that poll: a fence's
/// value, our timer).
pub(crate) fn pump_held_if_free(why: Why) {
    #[cfg(windows)]
    if let Ok(mut held) = HELD.try_lock() {
        pump(&mut held, why);
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// How long a queue's head may wait before it runs anyway.
// shortcut: a safety valve against a wait nothing satisfies (a write we do
// not make), which would hold the title's fences until its 30 s watchdog
// ends the run; counted and logged, remove once runs show it never fires.
#[cfg(windows)]
const VALVE: std::time::Duration = std::time::Duration::from_secs(10);

#[cfg(windows)]
fn pump(held: &mut Holding, why: Why) {
    if held.is_empty() {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let read = read_value;
    for (queue, waits) in held.force_older_than(VALVE) {
        account().forced += 1;
        tracing::warn!(queue = kind(queue), ?waits, "held work runs without its waits after {VALVE:?} (safety valve)");
    }
    let fence = |f: usize| crate::fence::value(f as This);
    let started = std::time::Instant::now();
    let mut ran = std::time::Duration::ZERO;
    let mut run = |_: usize, segments: Vec<std::sync::Arc<crate::host::HostList>>| {
        for part in crate::host::copy_order_parts(segments) {
            part.iter().for_each(|s| note_sent(s));
            // `VICTORY_RETIRE_LATE`: back once sent; the retire thread waits,
            // copies back and recycles (the next submission waits for it).
            if crate::host::retire_late() {
                let at = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::PumpExecutes, 1);
                host.execute_late(part);
                ran += at.elapsed();
                continue;
            }
            let lists: Vec<&crate::host::HostList> = part.iter().map(|s| &**s).collect();
            let at = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::PumpExecutes, 1);
            host.execute(&lists);
            ran += at.elapsed();
            drop(lists);
            part.into_iter().for_each(crate::list::recycle);
        }
    };
    let mut signal = |f: usize, value: u64| {
        // `VICTORY_RETIRE_LATE`: the fence moves once the work before it
        // has retired (its writes back, its bottom-of-pipe writes made).
        if crate::host::retires_late() {
            // `VICTORY_SUBMIT_AHEAD`: without waiting here; the retire
            // thread moves the fence (`Host::when_retired`).
            host.when_retired(Box::new(move || {
                crate::fence::set(f as This, value);
                crate::fence::let_go(f as This);
            }));
            return;
        }
        crate::fence::set(f as This, value);
        crate::fence::let_go(f as This);
    };
    let pumped = held.pump(&mut crate::hold::World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
    });
    if pumped.segments > 0 || pumped.unknown > 0 {
        let mut a = account();
        a.pump += started.elapsed().saturating_sub(ran);
        a.pieces += pumped.pieces;
        a.segments += pumped.segments;
        a.joined += pumped.joined;
        a.unknown += pumped.unknown;
        for (queue, waited) in pumped.waited {
            a.released.push((kind(queue), waited, why));
        }
    }
    if crate::drawcost::on() {
        let new = count_writers(held, true);
        if new != [0; 3] {
            let mut a = account();
            a.writers.iter_mut().zip(new).for_each(|(sum, n)| *sum += n);
        }
    }
    // Once work stays held, a timer tests it every 2 ms: memory the title
    // writes from the CPU, or the valve, may let it go with no call of ours.
    if held.is_empty() {
        return;
    }
    ensure_pump_timer();
}

/// The value a wait tests (4 or 8 bytes), if the memory can be read.
#[cfg(windows)]
fn read_value(address: u64, bytes: u8) -> Option<u64> {
    let mut value = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut value[..usize::from(bytes.min(8))]).then(|| u64::from_le_bytes(value))
}

/// A queue's type, for logs (0 graphics, 2 compute, 3 copy). Titles do not
/// release queues that hold work.
#[cfg(windows)]
fn kind(queue: usize) -> u32 {
    self::queue(queue as This).kind
}

/// What queues did with held work since the last presented frame.
#[cfg(windows)]
#[derive(Default)]
struct Account {
    submissions: u32,
    pieces: u32,
    segments: u32,
    /// Queues whose pieces ran in another queue's host submission
    /// (`VICTORY_JOIN_QUEUES`, `crate::hold::Held::pump`).
    joined: u32,
    /// Segments that waited: queue type, how long, what ran them.
    released: Vec<(u32, std::time::Duration, Why)>,
    unknown: u32,
    forced: u32,
    mappings: u32,
    /// Time in the pump outside host submissions.
    pump: std::time::Duration,
    /// Heads newly found blocked, by where their writer was: sent, held,
    /// unknown (`VICTORY_DRAWCOST=1`).
    writers: [u32; 3],
}

#[cfg(windows)]
fn account() -> std::sync::MutexGuard<'static, Account> {
    static ACCOUNT: std::sync::OnceLock<std::sync::Mutex<Account>> = std::sync::OnceLock::new();
    ACCOUNT.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The frame line of held work: what waited, how long and what released it,
/// and what is still held at the present, with the waits that do not hold.
#[cfg(windows)]
fn account_frame(frame: u64) {
    let (cuts, early) = crate::list::take_cuts();
    let (copy_cuts, copy_splits) = (
        crate::list::take_copy_cuts(),
        crate::host::take_copy_splits(),
    );
    let (fence_waits, fence_waited) = crate::fence::take_waited();
    let a = std::mem::take(&mut *account());
    let blocked = held().blocked(&read_value);
    if crate::drawcost::on() {
        let at_present = count_writers(&mut held(), false);
        tracing::info!(
            frame,
            new = ?a.writers,
            at_present = ?at_present,
            retire_overlaps = crate::host::take_retire_overlaps(),
            pump_on_retire = pump_on_retire().on(),
            "held writers this frame (blocked heads by where their writer is: sent/held/unknown; submissions the \
             retire thread began while one it had sent was not retired)"
        );
    }
    if copy_cuts > 0 || copy_splits > 0 {
        tracing::info!(
            frame,
            copy_cuts,
            copy_splits,
            pieces = a.pieces,
            "copy order this frame (VICTORY_COPY_ORDER=split)"
        );
    }
    if a.released.is_empty() && blocked.is_empty() && a.forced == 0 && a.unknown == 0 && a.mappings == 0 {
        return;
    }
    let longest = a.released.iter().map(|r| r.1).max().unwrap_or_default();
    let mut by = [0u32; 6];
    for r in &a.released {
        by[r.2 as usize] += 1;
    }
    tracing::info!(
        frame,
        submissions = a.submissions,
        pieces = a.pieces,
        segments = a.segments,
        joined = a.joined,
        cuts,
        early_resets = early,
        waited = a.released.len(),
        longest_ms = longest.as_secs_f64() * 1e3,
        pump_ms = a.pump.as_secs_f64() * 1e3,
        fence_waits,
        fence_wait_ms = fence_waited.as_secs_f64() * 1e3,
        "held work this frame (submissions; host submissions, segments, queues joined into another's \
         (VICTORY_JOIN_QUEUES); lists cut at waits; lists reset or released \
         while held, each keeping its own host list; segments that waited, released by \
         submission/signal/wait/fence/present/timer {by:?}; time in the pump outside host submissions; events the          title waited on for fence values and their summed waits); held at the present: {}",
        blocked.len()
    );
    tracing::debug!(
        frame,
        "held work released this frame (queue type, ms, by): {:?}",
        a.released.iter().map(|(k, d, w)| (k, d.as_secs_f64() * 1e3, w)).collect::<Vec<_>>()
    );
    for (queue, items, waited, unmet) in &blocked {
        let level_warn = blocked.len() > 1;
        let unmet: Vec<String> = unmet
            .iter()
            .map(|w| format!("{:#x} cmp {} {:#x} (is {:?})", w.address, w.comparison, w.reference, read_value(w.address, w.bytes)))
            .collect();
        if level_warn {
            tracing::warn!(frame, queue = kind(*queue), items, waited_ms = waited.as_millis(), ?unmet, "two or more queues hold work at the present");
        } else {
            tracing::info!(frame, queue = kind(*queue), items, waited_ms = waited.as_millis(), ?unmet, "a queue holds work at the present");
        }
    }
    if a.forced > 0 || a.unknown > 0 || a.mappings > 0 {
        tracing::warn!(
            frame,
            forced = a.forced,
            unknown = a.unknown,
            mappings = a.mappings,
            "held work: run without its waits (valve), waits with an unknown comparison (taken as holding), \
             page mappings done ahead of held work"
        );
    }
}

/// One plane of a `PresentX` call (0x48-byte stride), as Grand Theft Auto
/// VI fills it (title+0x2482300): frame token, resource count, the plane's
/// resources, a source rectangle for each (texels), the rectangle of the
/// screen it goes to (fractions of it), and the value the title keeps with
/// each plane, taken to be its colour space.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    source: *const [i32; 4],
    destination: *const [f32; 4],
    color_space: u32,
    _rest: [u64; 3],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 0x48);
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they run, so it signals as Signal does.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
/// At once, or behind the work the queue holds (its fence, and the memory
/// the title reads it at, move only once that work has run).
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    {
        let mut held = held();
        if held.holds_work(this as usize) {
            crate::fence::keep(fence);
            held.push(this as usize, Item::Signal(fence as usize, value));
            if coalesce_submit() && held.len() < 128 {
                ensure_pump_timer();
                return S_OK;
            }
        } else {
            // `VICTORY_RETIRE_LATE`: work the queue held may have run but not
            // yet retired.
            if crate::host::retires_late()
                && let Some(host) = crate::host::host()
            {
                // As the pump's signal: kept until it has moved.
                crate::fence::keep(fence);
                let at = fence as usize;
                host.when_retired(Box::new(move || {
                    crate::fence::set(at as This, value);
                    crate::fence::let_go(at as This);
                }));
            } else {
                crate::fence::set(fence, value);
            }
        }
        // Another queue may wait for this fence.
        pump(&mut held, Why::Signal);
    }
    #[cfg(not(windows))]
    {
        let _ = this;
        crate::fence::set(fence, value);
    }
    S_OK
}
/// The queue's later work waits until the fence reaches `value`.
///
/// shortcut: the fence is not kept alive while the queue waits for it;
/// Grand Theft Auto VI makes no queue wait for a fence.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() && crate::fence::value(fence) < value {
        let mut held = held();
        held.push(this as usize, Item::FenceWait(fence as usize, value));
        pump(&mut held, Why::Wait);
    }
    #[cfg(not(windows))]
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// What one plane of a present names.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Default, PartialEq)]
struct Found {
    resources: Vec<This>,
    /// The first resource's source rectangle, where it can be read.
    source: Option<[i32; 4]>,
    /// The rectangle of the screen it goes to, where it can be read.
    destination: Option<[f32; 4]>,
    color_space: u32,
}

/// Every plane of a present. The planes after the first are found by their
/// stride: the first offset past the first plane where the same frame token
/// is followed by a count of 1 to 16 and a list whose first entry is one of
/// our resources. All reads there are checked.
#[cfg(windows)]
fn find_planes(planes: u32, plane: *const Plane) -> Vec<Found> {
    fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
        let mut b = [0u8; N];
        crate::host::read_into(at as *const u8, &mut b).then_some(b)
    }
    let read_u64 = |at: usize| read::<8>(at).map(u64::from_le_bytes);
    // Four 32-bit values behind the pointer at `at`.
    let rect = |at: usize| -> Option<[[u8; 4]; 4]> {
        let to = read_u64(at)? as usize;
        let b = read::<16>((to != 0).then_some(to)?)?;
        Some(std::array::from_fn(|i| std::array::from_fn(|k| b[4 * i + k])))
    };
    let found = |at: usize| -> Option<Found> {
        let count = read_u64(at + 8)? as u32;
        let resources = read_u64(at + 16)? as usize;
        if !(1..=16).contains(&count) || resources == 0 {
            return None;
        }
        let all: Option<Vec<This>> = (0..count as usize)
            .map(|i| read_u64(resources + 8 * i).map(|r| r as This))
            .collect();
        let resources = all.filter(|r| r.iter().all(|&r| crate::resource::is_resource(r)))?;
        Some(Found {
            resources,
            source: rect(at + std::mem::offset_of!(Plane, source)).map(|r| r.map(i32::from_le_bytes)),
            destination: rect(at + std::mem::offset_of!(Plane, destination))
                .map(|r| r.map(f32::from_le_bytes)),
            color_space: read_u64(at + std::mem::offset_of!(Plane, color_space)).map_or(0, |v| v as u32),
        })
    };
    let base = plane as usize;
    if planes == 0 || base == 0 {
        return Vec::new();
    }
    let Some(first) = found(base) else {
        return Vec::new();
    };
    let mut all = vec![first];
    if planes > 1
        && let Some(token) = read_u64(base)
        && let Some(stride) = (24..=256)
            .step_by(8)
            .find(|&o| read_u64(base + o) == Some(token) && found(base + o).is_some())
    {
        for k in 1..planes.min(4) as usize {
            match found(base + k * stride) {
                Some(r) => all.push(r),
                None => break,
            }
        }
    }
    all
}

/// Logs what the title presents whenever it changes: each plane's
/// resources as (width, height, host format), its rectangles and colour
/// space, and the planes put on screen (#15).
#[cfg(windows)]
fn log_planes(frame: u64, planes: u32, found: &[Found], shown: &[usize]) {
    use std::sync::Mutex;
    /// A resource's width, height and host format.
    type Size = (u64, u32, i32);
    /// A plane's resources, rectangles and colour space.
    type Described = (Vec<Size>, Option<[i32; 4]>, Option<[f32; 4]>, u32);
    /// The plane count, each plane's description and the planes shown.
    type Presented = (u32, Vec<Described>, Vec<usize>);
    static LAST: Mutex<Option<Presented>> = Mutex::new(None);
    let described: Vec<Described> = found
        .iter()
        .map(|plane| {
            let sizes = plane
                .resources
                .iter()
                .map(|&r| {
                    crate::resource::host_resource(r).map_or((0, 0, -1), |t| {
                        // SAFETY: a live resource.
                        let d = unsafe { t.GetDesc() };
                        (d.Width, d.Height, d.Format.0)
                    })
                })
                .collect();
            (sizes, plane.source, plane.destination, plane.color_space)
        })
        .collect();
    let now = Some((planes, described, shown.to_vec()));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != now {
        let (planes, described, shown) = now.as_ref().expect("just set");
        tracing::info!(
            frame,
            planes,
            found = described.len(),
            ?shown,
            plane = ?described,
            "presented planes, each as (resources as (width, height, format), source rectangle, destination rectangle, colour space); those shown, bottom first"
        );
        *last = now;
    }
}

/// The planes put on screen, bottom first: the one `VICTORY_PRESENT_PLANE=<n>`
/// (counted from 0) names when it was found; else, when blending, the first
/// resource of each plane that has one; else the largest (#15: on Series S
/// plane 0 is the 1920x1080 world and plane 1 the 3840x2160 interface).
#[cfg(windows)]
fn shown_planes(found: &[Found]) -> Vec<usize> {
    static PLANE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let want = *PLANE.get_or_init(|| {
        std::env::var("VICTORY_PRESENT_PLANE").ok().and_then(|v| v.parse().ok())
    });
    let areas: Vec<u64> = found
        .iter()
        .map(|plane| {
            plane.resources.first().and_then(|&r| crate::resource::host_resource(r)).map_or(0, |t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                d.Width * u64::from(d.Height)
            })
        })
        .collect();
    pick_planes(want, crate::composite::wanted(), &areas)
}

/// [`shown_planes`] given the override, whether planes are blended and each
/// plane's first resource area (0 when it has no host texture).
#[cfg(windows)]
fn pick_planes(want: Option<usize>, blend: bool, areas: &[u64]) -> Vec<usize> {
    if let Some(w) = want
        && w < areas.len()
    {
        return vec![w];
    }
    let present = (0..areas.len()).filter(|&i| areas[i] > 0);
    if blend {
        present.take(crate::composite::PLANES).collect()
    } else {
        // Ties keep the earlier plane.
        present.rev().max_by_key(|&i| areas[i]).into_iter().collect()
    }
}

/// Shows the planes' first resources in our window, blended as the
/// console's display blends them ([`crate::composite`]).
///
/// shortcut: the sources are expected in the common state.
extern "system" fn present(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    // What may run before the frame is shown does.
    // shortcut: PresentX does not wait behind work the queue still holds (it
    // shows the frame as far as it ran); the frame line names such work.
    pump_held(Why::Present);
    // `VICTORY_RETIRE_LATE`: what ran is shown once it has retired.
    #[cfg(windows)]
    if crate::host::retires_late()
        && let Some(host) = crate::host::host()
    {
        host.wait_retired();
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    account_frame(frame);
    #[cfg(windows)]
    tracing::info!(
        target: "victory_gpu::dropframe",
        frame,
        dropped_total = crate::draw::dropped_total(),
        drawn_total = crate::draw::drawn(),
        "dropframe"
    );
    #[cfg(windows)]
    crate::shadow::trim_pool();
    #[cfg(feature = "diagnostics")]
    crate::frame::presented();
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
            // `VICTORY_EARLY_DEPTH`: what became of the console's early depth
            // test in the pixel programs translated so far.
            let [given, off, exports] = victory_shader::emit::early_depth_counts();
            if given + off + exports > 0 {
                tracing::info!(
                    given,
                    off,
                    exports,
                    "pixel programs translated so far whose console code tests depth before them: given the host's early test (VICTORY_EARLY_DEPTH=1), left with the late test (switch off), left with it as they write depth or stencil"
                );
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::presented(frame);
        if crate::capture::listed(frame) || crate::capture::has_targets() {
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    {
        let found = find_planes(planes, plane_parameters);
        let shown = shown_planes(&found);
        log_planes(frame, planes, &found, &shown);
        if let Some(host) = crate::host::host() {
            const COPY_SOURCE: u32 = 0x800;
            // Each plane to be shown, tracked as a copy source meanwhile.
            // The texture itself stays in the state it was in until the
            // presenter's list moves it (and back), so that state goes along.
            let mut sources = Vec::new();
            let mut moved: Vec<(This, u32)> = Vec::new();
            for plane in shown.iter().filter_map(|&i| found.get(i)) {
                let Some(&resource) = plane.resources.first() else { continue };
                let Some(texture) = crate::resource::host_resource(resource) else { continue };
                // A resource two planes name was moved for the first.
                let state = match moved.iter().find(|m| m.0 == resource) {
                    Some(&(_, state)) => state,
                    None => {
                        let state = crate::resource::host_transition(resource, COPY_SOURCE)
                            .map_or(COPY_SOURCE, |(_, before)| before);
                        moved.push((resource, state));
                        state
                    }
                };
                sources.push(crate::host::Shown {
                    texture,
                    state,
                    source: plane.source,
                    destination: plane.destination,
                });
            }
            let shown = host.present(&sources, frame);
            for &(resource, state) in &moved {
                crate::resource::host_transition(resource, state);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(&(resource, state)) = moved.last() {
                blinks(frame, resource, state, shown);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = shown;
        }
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. Grand Theft Auto VI streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once.
///
/// shortcut: done ahead of work the queue still holds (counted in the frame
/// line); queue it as an item like Signal if that count is not 0.
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if held().holds_work(this as usize) {
        account().mappings += 1;
    }
    #[cfg(not(windows))]
    let _ = this;
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed")
        });
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from Grand Theft Auto VI's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    #[test]
    fn pump_on_retire_switch_and_trigger() {
        use crate::drawcost::Experiment;
        let parse = super::parse_pump_on_retire;
        assert_eq!(parse(None), Experiment::Off, "off by default");
        assert_eq!(parse(Some("0")), Experiment::Off);
        assert_eq!(parse(Some("1")), Experiment::On);
        assert_eq!(parse(Some("ab1")), Experiment::Stage(1));
        assert!(!super::pumps_after_retire(false, false), "as before: only after a fence move");
        assert!(super::pumps_after_retire(true, false));
        assert!(super::pumps_after_retire(false, true));
    }

    use super::*;
    use crate::object::slot;

    /// Which planes get shown, bottom first: the one
    /// `VICTORY_PRESENT_PLANE` names when it names one; else both when
    /// blending; else the one with the most pixels. It only weighs the areas
    /// it is handed, so it runs on every host.
    #[cfg(windows)]
    #[test]
    fn both_planes_are_shown_unless_one_is_named_or_blending_is_off() {
        // Series S: the 1080p world, then the 4K interface.
        let series_s = [1920 * 1080, 3840 * 2160];
        assert_eq!(pick_planes(None, true, &series_s), [0, 1]);
        assert_eq!(pick_planes(None, false, &series_s), [1]);
        assert_eq!(pick_planes(Some(0), true, &series_s), [0]);
        // An override past the planes found is as none.
        assert_eq!(pick_planes(Some(5), true, &series_s), [0, 1]);
        // A plane without a host texture is left out.
        assert_eq!(pick_planes(None, true, &[0, 3840 * 2160]), [1]);
        assert_eq!(pick_planes(None, true, &[1920 * 1080, 0]), [0]);
        // Series X: one plane. Ties keep the first.
        assert_eq!(pick_planes(None, true, &[3840 * 2160]), [0]);
        assert_eq!(pick_planes(None, false, &[100, 100]), [0]);
        assert_eq!(pick_planes(None, true, &[100, 100, 100]), [0, 1]);
        assert!(pick_planes(None, true, &[0, 0]).is_empty());
        assert!(pick_planes(None, false, &[]).is_empty());
    }

    /// Two planes 64 bytes apart (a shorter description than the title's),
    /// each listing one of our textures, are both found, with the rectangles
    /// they point to; a list naming something else is not taken for a plane.
    /// This reads title memory through the host, so it runs where a host
    /// exists.
    #[cfg(windows)]
    #[test]
    fn planes_after_the_first_are_found_by_their_stride() {
        let texture = || {
            let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
            // SAFETY: a non-zero size; leaked, as title memory outlives a test.
            let address = unsafe { std::alloc::alloc_zeroed(layout) } as u64;
            let words: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0x105, 0, 0];
            let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
            let mut out = std::ptr::null();
            let made = crate::resource::create_at_address(std::ptr::null(), address, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut out);
            assert_eq!(made, S_OK);
            out
        };
        let (a, b) = (texture(), texture());
        let (list_a, list_b) = (Box::new([a]), Box::new([b]));
        let source = Box::new([0i32, 0, 64, 32]);
        let destination = Box::new([0.0f32, 0.0, 1.0, 0.5]);
        let mut planes = [0u64; 16];
        planes[0] = 7;
        planes[1] = 1;
        planes[2] = list_a.as_ptr() as u64;
        planes[3] = source.as_ptr() as u64;
        planes[4] = destination.as_ptr() as u64;
        planes[5] = 12;
        planes[8] = 7;
        planes[9] = 1;
        planes[10] = list_b.as_ptr() as u64;
        let first = Found { resources: vec![a], source: Some(*source), destination: Some(*destination), color_space: 12 };
        let second = Found { resources: vec![b], ..Found::default() };
        assert_eq!(find_planes(2, planes.as_ptr().cast()), [first.clone(), second]);
        // The second plane names a list of something that is not ours.
        let bogus = Box::new([planes.as_ptr() as This]);
        planes[10] = bogus.as_ptr() as u64;
        assert_eq!(find_planes(2, planes.as_ptr().cast()), [first]);
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// Grand Theft Auto VI's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}
