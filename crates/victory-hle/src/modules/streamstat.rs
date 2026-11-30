//! `VICTORY_STREAMSTAT=<seconds>`: a line every so often with what the
//! title's streaming waits for: its own request count, its pools and memory
//! and the opening cutscene's streaming request list (SRL) state (retail
//! 1.0.2.1 only), and what DirectStorage did and holds. Off without the
//! variable.
//!
//! Every line is `key=value` words after `streamstat:`, so a script can plot
//! it (`tools/macos/streamstat-plot.py`). Rates are per second over the
//! interval; gauges are the state at the end of it.
//!
//! - Arrivals: `enq` reads the title enqueued (`enq_mb` of destination),
//!   `enq_st` status entries, `sub` the title's Submits, `auto` queues that
//!   submitted themselves half full.
//! - Completions: `done` reads finished (`done_mb`), `fail` of them failed,
//!   `abort` cancelled or dropped by a close, `st_done` status entries
//!   written, `st_seen` status entries the title then looked at, and how long
//!   after (`seen_ms` mean, `seen_max_ms`): written but not yet looked at is
//!   the completed-unconsumed state.
//! - Where the workers' time went, in worker-seconds per second (10 workers
//!   all busy reading is `read=10.0`): `wait` is not work but submit to start
//!   summed over reads (queueing), then `read` (file), `inflate` (zlib),
//!   `unpack` (BCPack), `write` (into the destination, guards included),
//!   `guard` (of `write`: opening and closing the GPU side's guards),
//!   `job` (all of a read), `cpu` (the workers' CPU time: well below `job`
//!   means they wait for something, or for a core).
//! - Gauges: `unsub` enqueued not submitted, `held` held for the title's
//!   Submit, `waiting` submitted not started, `reading`/`inflating`/
//!   `unpacking`/`writing` workers by phase, `st_pend` status entries not yet
//!   written, `unconsumed` written but not looked at, `oldest_s` the longest
//!   a read now waiting or running has been submitted, `staged` bytes.
//! - Title: `requests` (its streaming request count), pools as used/capacity,
//!   `srl`/`srl_state` and `srl_state_s` (how long we have seen that state).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{FILETIME, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetThreadTimes};

static ON: AtomicBool = AtomicBool::new(false);

/// Whether the report runs (and so whether anything is counted).
pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Counters summed over an interval.
#[derive(Clone, Copy)]
pub(crate) enum C {
    EnqReads,
    EnqBytes,
    EnqStatuses,
    TitleSubmits,
    AutoSubmits,
    Done,
    Failed,
    Aborted,
    Bytes,
    StatusesDone,
    StatusesSeen,
    SeenUs,
    LatencyUs,
    WaitNs,
    ReadNs,
    InflateNs,
    UnpackNs,
    WriteNs,
    GuardNs,
    JobNs,
    Refused,
    OtherLane,
    Big,
}

const COUNTERS: usize = C::Big as usize + 1;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
static SEEN_MAX_US: AtomicU64 = AtomicU64::new(0);
static LATENCY_MAX_US: AtomicU64 = AtomicU64::new(0);
static JOB_MAX_US: AtomicU64 = AtomicU64::new(0);
/// Status entries written and not yet looked at by the title.
static UNCONSUMED: AtomicI64 = AtomicI64::new(0);

pub(crate) fn add(c: C, n: u64) {
    if on() {
        COUNT[c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// Adds the time since `since` to `c`, in nanoseconds.
pub(crate) fn add_since(c: C, since: Instant) {
    if on() {
        COUNT[c as usize].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

fn take(c: C) -> u64 {
    COUNT[c as usize].swap(0, Ordering::Relaxed)
}

/// What a worker is doing, for the gauges.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Idle,
    Reading,
    Inflating,
    Unpacking,
    Writing,
}

const WORKERS: usize = 256;
static PHASES: [AtomicU8; WORKERS] = [const { AtomicU8::new(0) }; WORKERS];
/// The workers' thread handles, for their CPU time.
static HANDLES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static NEXT_WORKER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static WORKER: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Called by each worker thread once, first thing.
pub(crate) fn worker_started() {
    let i = NEXT_WORKER.fetch_add(1, Ordering::Relaxed);
    WORKER.with(|w| w.set(i));
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle};
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: our own thread's pseudo handle made a real one.
    let ok = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok != 0 {
        super::lock(&HANDLES).push(handle as usize);
    }
}

pub(crate) fn phase(p: Phase) {
    if !on() {
        return;
    }
    let i = WORKER.with(std::cell::Cell::get);
    if let Some(slot) = PHASES.get(i) {
        slot.store(p as u8, Ordering::Relaxed);
    }
}

/// CPU time (user + kernel) of every worker so far, in nanoseconds.
fn workers_cpu_ns() -> u64 {
    let handles = super::lock(&HANDLES).clone();
    let ft = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) * 100;
    handles
        .iter()
        .map(|&h| {
            let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut a, mut b, mut kernel, mut user) = (zero, zero, zero, zero);
            // SAFETY: a thread handle we duplicated and keep open.
            if unsafe { GetThreadTimes(h as HANDLE, &mut a, &mut b, &mut kernel, &mut user) } != 0 {
                ft(kernel) + ft(user)
            } else {
                0
            }
        })
        .sum()
}

/// When each read not yet finished was submitted, by sequence number.
fn stamps() -> &'static Mutex<HashMap<u64, Instant>> {
    static STAMPS: OnceLock<Mutex<HashMap<u64, Instant>>> = OnceLock::new();
    STAMPS.get_or_init(Default::default)
}

fn interval() -> Option<f64> {
    std::env::var("VICTORY_STREAMSTAT")
        .ok()?
        .trim()
        .parse()
        .ok()
        .filter(|&s: &f64| s > 0.0)
}

pub(crate) fn submitted(seq: u64) {
    if on() {
        super::lock(stamps()).insert(seq, Instant::now());
    }
}

/// A worker took read `seq`: its wait since the submit.
pub(crate) fn started(seq: u64) {
    if !on() {
        return;
    }
    if let Some(&at) = super::lock(stamps()).get(&seq) {
        add(C::WaitNs, at.elapsed().as_nanos() as u64);
    }
}

pub(crate) fn finished(seq: u64, bytes: u32, failed: bool, job: Duration) {
    if !on() {
        return;
    }
    add(C::Done, 1);
    add(C::Failed, u64::from(failed));
    add(C::Bytes, u64::from(bytes));
    add(C::JobNs, job.as_nanos() as u64);
    JOB_MAX_US.fetch_max(job.as_micros() as u64, Ordering::Relaxed);
    if bytes >= 4 << 20 {
        add(C::Big, 1);
    }
    if let Some(at) = super::lock(stamps()).remove(&seq) {
        let us = at.elapsed().as_micros() as u64;
        add(C::LatencyUs, us);
        LATENCY_MAX_US.fetch_max(us, Ordering::Relaxed);
    }
}

/// Reads dropped without running (cancelled, or their queue closed).
pub(crate) fn dropped(seqs: impl IntoIterator<Item = u64>) {
    if !on() {
        return;
    }
    let mut stamps = super::lock(stamps());
    for seq in seqs {
        stamps.remove(&seq);
        add(C::Aborted, 1);
    }
}

pub(crate) fn title_submit() {
    add(C::TitleSubmits, 1);
}

/// Microseconds since the process's first use of this, never 0.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

/// A status entry was written; `stamp` is its slot for [`status_seen`].
pub(crate) fn status_written(stamp: &AtomicU64) {
    if !on() {
        return;
    }
    add(C::StatusesDone, 1);
    if stamp.swap(now_us(), Ordering::AcqRel) == 0 {
        UNCONSUMED.fetch_add(1, Ordering::Relaxed);
    }
}

/// The title looked at a written status entry (`seen`), or armed it again
/// without looking (`seen` false: not counted as a look).
pub(crate) fn status_seen(stamp: &AtomicU64, seen: bool) {
    if !on() {
        return;
    }
    let at = stamp.swap(0, Ordering::AcqRel);
    if at == 0 {
        return;
    }
    UNCONSUMED.fetch_sub(1, Ordering::Relaxed);
    if seen {
        let us = now_us().saturating_sub(at);
        add(C::StatusesSeen, 1);
        add(C::SeenUs, us);
        SEEN_MAX_US.fetch_max(us, Ordering::Relaxed);
    }
}

/// `N` bytes at `at`, if they all read.
fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut buf = [0; N];
    let mut n = 0;
    // SAFETY: our own process; a fault reading is a failed call.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const c_void,
            buf.as_mut_ptr().cast(),
            N,
            &mut n,
        )
    };
    (ok != 0 && n == N).then_some(buf)
}

/// `len` bytes at `at`, if they all read.
fn read_vec(at: usize, len: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; len];
    let mut n = 0;
    if len == 0 {
        return Some(buf);
    }
    // SAFETY: our own process; a fault reading is a failed call.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), at as *const c_void, buf.as_mut_ptr().cast(), len, &mut n)
    };
    (ok != 0 && n == len).then_some(buf)
}

fn dword(at: usize) -> Option<u32> {
    read(at).map(u32::from_le_bytes)
}

fn qword(at: usize) -> Option<u64> {
    read(at).map(u64::from_le_bytes)
}

/// A text record of the title's crash report (`{u64 time, u16 length,
/// text}`), as the report would print it.
fn record<const N: usize>(at: usize) -> Option<String> {
    let len = usize::from(u16::from_le_bytes(read::<2>(at + 8)?)).min(N);
    let text = read::<N>(at + 10)?;
    Some(
        String::from_utf8_lossy(&text[..len])
            .chars()
            .map(|c| if c.is_ascii_graphic() { c } else { '_' })
            .collect(),
    )
}

/// The SRL state as last seen, and since when.
static SRL: Mutex<Option<(String, Instant)>> = Mutex::new(None);

/// How far the first streaming request list's prestream window is loaded,
/// as the title's own check at `+0x2298ba0` reads it (retail 1.0.2.1): the
/// lists are pointers from `+0xab442d0` (count at `+0xab442cc`); a list has
/// its entries (0x84 bytes each) at +0x38 (count +0x34) and the window, as
/// entry numbers, at +0x48 (count +0x44). An entry is loaded when its byte
/// +0x7d is set, or when +0xc is set, +0x7f clear and bit 0 of +0x80 clear.
/// The list's state byte is at +0x28. Up to four entries not loaded are
/// named by their two hashes (+0, +4) and bytes +0xc, +0x7f, +0x80.
fn srl_window(base: usize) -> Option<String> {
    if read::<7>(base + 0x229_8bf5) != Some([0x4c, 0x8b, 0x48, 0x48, 0x4c, 0x8b, 0x50]) {
        return None;
    }
    let lists = dword(base + 0xab4_42cc)?;
    if lists == 0 {
        return Some(" srl_lists=0".into());
    }
    let list = qword(base + 0xab4_42d0)? as usize;
    let total = dword(list + 0x34)? as usize;
    let window = (dword(list + 0x44)? as usize).min(1 << 18);
    let state = read::<1>(list + 0x28)?[0];
    // Few reads: ReadProcessMemory is a server call under Wine. The window
    // first, then only the span of entries it names.
    let numbers: Vec<usize> = read_vec(qword(list + 0x48)? as usize, window * 4)?
        .as_chunks::<4>().0.iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .filter(|&k| k < total)
        .collect();
    let (low, high) = numbers.iter().fold((usize::MAX, 0), |(l, h), &k| (l.min(k), h.max(k + 1)));
    let span = if low < high && high - low <= 1 << 18 {
        read_vec(qword(list + 0x38)? as usize + low * 0x84, (high - low) * 0x84)?
    } else {
        Vec::new()
    };
    let (mut loaded, mut missing) = (0, Vec::new());
    for k in numbers {
        let Some(e) = span.get((k - low) * 0x84..(k - low + 1) * 0x84) else {
            continue;
        };
        let (c, f7d, f7f, f80) = (e[0xc], e[0x7d], e[0x7f], e[0x80]);
        if f7d != 0 || c != 0 && f7f == 0 && f80 & 1 == 0 {
            loaded += 1;
        } else if missing.len() < 4 {
            let word = |at: usize| u32::from_le_bytes([e[at], e[at + 1], e[at + 2], e[at + 3]]);
            missing.push(format!("{:08x}:{:08x}:{c}:{f7f}:{f80}", word(0), word(4)));
        }
    }
    Some(format!(
        " srl_lists={lists} srl_byte28={state} srl_entries={total} srl_loaded={loaded}/{window} srl_missing={}",
        if missing.is_empty() { "-".into() } else { missing.join(",") }
    ))
}

/// The title's side, read from globals of retail 1.0.2.1 (checked by the
/// building pool's allocate at `+0x5149a70`, `mov rcx, [pool]`, and its
/// trap at `+0x5149aec`; the SRL records by their setter at `+0x5b3a2ad`,
/// `lea rcx, [state]`).
fn title() -> String {
    let Some(base) = crate::runtime::main_image() else {
        return String::new();
    };
    if read::<3>(base + 0x514_9a70) != Some([0x48, 0x8b, 0x0d])
        || read::<1>(base + 0x514_9aec) != Some([0xcc])
    {
        return "title=unknown".into();
    }
    // A pool's header: item size at +8, capacity at +0xc, used at +0x10.
    let pool = |global: usize| {
        let at = qword(base + global).filter(|&p| p > 0x1_0000)? as usize;
        Some(format!("{}/{}", dword(at + 0x10)?, dword(at + 0xc)?))
    };
    let show = |v: Option<String>| v.unwrap_or_else(|| "-".into());
    let mb = |global: usize| show(qword(base + global).map(|v| (v >> 20).to_string()));
    // The crash report's "Current SRL Name/State" records (+0x5b3a310 and
    // +0x5b3a290 set them; "Prestream" from +0x227cea4, cleared by
    // +0x5b3a1e0 when the list goes).
    let srl = if read::<7>(base + 0x5b3_a2ad) == Some([0x48, 0x8d, 0x0d, 0x44, 0x6b, 0x91, 0x01]) {
        let name = show(record::<128>(base + 0x745_0d68));
        let state = show(record::<64>(base + 0x745_0df8));
        let mut seen = super::lock(&SRL);
        let since = match &*seen {
            Some((s, at)) if *s == state => *at,
            _ => {
                let now = Instant::now();
                *seen = Some((state.clone(), now));
                now
            }
        };
        format!(
            " srl={} srl_state={} srl_state_s={:.0}{}",
            if name.is_empty() { "-" } else { &name },
            if state.is_empty() { "-" } else { &state },
            since.elapsed().as_secs_f64(),
            srl_window(base).unwrap_or_default()
        )
    } else {
        String::new()
    };
    format!(
        "requests={} building={} object={} instancelist={} grass={} component={} pool192={} listnode={} virtual_used_mb={} physical_mb={}/{}{srl}",
        show(dword(base + 0x7bd_24f8).map(|v| v.to_string())),
        show(pool(0xa9e_c938)),
        show(pool(0xabb_e2e8)),
        show(pool(0xa9e_c948)),
        show(pool(0xa9e_c950)),
        show(pool(0x98d_79a8)),
        show(pool(0x8fe_1078)),
        show(pool(0x8fe_1088)),
        mb(0x71c_2798),
        mb(0x71c_2860),
        mb(0x71c_2868),
    )
}

/// Starts the report if asked for; `queues` describes DirectStorage's
/// queues (gauges as `key=value` words).
pub(crate) fn start(queues: fn() -> String) {
    let Some(seconds) = interval() else {
        return;
    };
    ON.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name("streamstat".into())
        .spawn(move || {
            let begun = Instant::now();
            let mut last = Instant::now();
            let mut last_cpu = workers_cpu_ns();
            loop {
                std::thread::sleep(Duration::from_secs_f64(seconds));
                let dt = last.elapsed().as_secs_f64().max(1e-3);
                last = Instant::now();
                let cpu = workers_cpu_ns();
                let cpu_s = cpu.saturating_sub(last_cpu) as f64 / 1e9;
                last_cpu = cpu;
                let rate = |c: C| take(c) as f64 / dt;
                let busy = |c: C| take(c) as f64 / 1e9 / dt;
                let done = take(C::Done);
                let latency = take(C::LatencyUs);
                let seen = take(C::StatusesSeen);
                let seen_us = take(C::SeenUs);
                let (reading, inflating, unpacking, writing) = PHASES.iter().fold((0, 0, 0, 0), |n, p| {
                    match p.load(Ordering::Relaxed) {
                        1 => (n.0 + 1, n.1, n.2, n.3),
                        2 => (n.0, n.1 + 1, n.2, n.3),
                        3 => (n.0, n.1, n.2 + 1, n.3),
                        4 => (n.0, n.1, n.2, n.3 + 1),
                        _ => n,
                    }
                });
                let oldest = super::lock(stamps())
                    .values()
                    .map(Instant::elapsed)
                    .max()
                    .unwrap_or_default();
                let words = format!(
                    "t={:.1} {} | enq={:.1} enq_mb={:.2} enq_st={:.1} sub={:.1} auto={:.1} \
                     done={:.1} done_mb={:.2} fail={:.1} abort={:.1} st_done={:.1} st_seen={:.1} \
                     seen_ms={:.1} seen_max_ms={:.1} latency_ms={:.1} latency_max_ms={:.1} \
                     job_max_ms={:.1} big={} refused={} other_lane={} \
                     wait={:.2} read={:.2} inflate={:.2} unpack={:.2} write={:.2} guard={:.2} job={:.2} cpu={:.2} \
                     reading={reading} inflating={inflating} unpacking={unpacking} writing={writing} \
                     unconsumed={} oldest_s={:.1} {}",
                    begun.elapsed().as_secs_f64(),
                    title(),
                    rate(C::EnqReads),
                    take(C::EnqBytes) as f64 / 1e6 / dt,
                    rate(C::EnqStatuses),
                    rate(C::TitleSubmits),
                    rate(C::AutoSubmits),
                    done as f64 / dt,
                    take(C::Bytes) as f64 / 1e6 / dt,
                    rate(C::Failed),
                    rate(C::Aborted),
                    rate(C::StatusesDone),
                    seen as f64 / dt,
                    seen_us as f64 / 1e3 / seen.max(1) as f64,
                    SEEN_MAX_US.swap(0, Ordering::Relaxed) as f64 / 1e3,
                    latency as f64 / 1e3 / done.max(1) as f64,
                    LATENCY_MAX_US.swap(0, Ordering::Relaxed) as f64 / 1e3,
                    JOB_MAX_US.swap(0, Ordering::Relaxed) as f64 / 1e3,
                    take(C::Big),
                    take(C::Refused),
                    take(C::OtherLane),
                    busy(C::WaitNs),
                    busy(C::ReadNs),
                    busy(C::InflateNs),
                    busy(C::UnpackNs),
                    busy(C::WriteNs),
                    busy(C::GuardNs),
                    busy(C::JobNs),
                    cpu_s / dt,
                    UNCONSUMED.load(Ordering::Relaxed),
                    oldest.as_secs_f64(),
                    queues(),
                );
                tracing::info!("streamstat: {words}");
            }
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "streamstat: no thread");
    }
}
