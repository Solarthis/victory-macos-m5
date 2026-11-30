//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub(crate) mod view_cache;
// Also built for tests, which run where `host` cannot.
#[cfg(any(windows, test))]
mod paged;
#[cfg(any(windows, test))]
mod view_local;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (Grand Theft Auto VI) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// A shader-visible heap in the title's memory, tracked: the title also
    /// copies descriptors into it itself, as bytes (`sync_heaps`).
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

#[cfg(windows)]
pub(crate) use host::fallback_samplers;

/// A title heap's host copy.
pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of Grand Theft Auto VI's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        // Submissions held off while a view heap is made and filled
        // (`Host::quiet`), from before `pending` is taken: `mirror` waits
        // for that with `SHADER_HEAPS` held, which a submission waits for.
        let _quiet = (self.desc.kind == VIEWS_KIND)
            .then(|| crate::host::host()?.quiet())
            .flatten();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                let _caller = crate::drawcost::exact::caller(crate::drawcost::exact::Caller::HeapMade);
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The descriptor handle for title slot `index` in this heap, if in range.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The host heap if it has already been created (never allocates or calls
    /// `Host::quiet`).
    #[cfg(windows)]
    pub(crate) fn made_host(&self) -> Option<&host::HostHeap> {
        self.host.get()?.as_ref()
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

#[cfg(any(windows, test))]
type Registration = (u64, u64, usize);

/// Registers a heap, retiring any range it overlaps. Descriptor handles carry
/// no heap identity, so two live heaps cannot unambiguously own one address.
#[cfg(any(windows, test))]
fn register_heap(heaps: &mut Vec<Registration>, (start, end): (u64, u64), at: usize) {
    heaps.retain(|&(old_start, old_end, _)| old_end <= start || end <= old_start);
    heaps.push((start, end, at));
}

/// Removes only this heap's registration.
#[cfg(any(windows, test))]
fn unregister_heap(heaps: &mut Vec<Registration>, at: usize) {
    heaps.retain(|&(_, _, heap)| heap != at);
}

#[cfg(any(windows, test))]
static AMBIGUOUS_RANGE: std::sync::Once = std::sync::Once::new();

/// The heap owning `handle`, if exactly one registered range contains it.
#[cfg(any(windows, test))]
fn heap_at(heaps: &[Registration], handle: u64) -> Option<usize> {
    let mut found = None;
    for &(start, end, at) in heaps {
        if (start..end).contains(&handle) && found.replace(at).is_some() {
            AMBIGUOUS_RANGE.call_once(|| {
                tracing::warn!(
                    handle,
                    "overlapping descriptor heaps: descriptor write refused"
                )
            });
            return None;
        }
    }
    found
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let _caller = crate::drawcost::exact::caller(crate::drawcost::exact::Caller::TitleWrite);
    #[cfg(feature = "diagnostics")]
    let waited = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MirrorWaitUs);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    drop(waited);
    let Some(at) = heap_at(&heaps, handle) else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// View heaps that this submission indexes directly or through table slots.
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct SyncScope {
    direct: std::collections::HashSet<usize>,
    table: std::collections::HashMap<usize, std::collections::BTreeSet<u32>>,
}

#[cfg(windows)]
impl SyncScope {
    pub(crate) fn heap(&mut self, viewed: &std::sync::Arc<crate::bindless::Viewed>) {
        self.direct.insert(std::sync::Arc::as_ptr(viewed) as usize);
    }

    pub(crate) fn slot(&mut self, viewed: &std::sync::Arc<crate::bindless::Viewed>, index: u32) {
        let key = std::sync::Arc::as_ptr(viewed) as usize;
        self.table.entry(key).or_default().insert(index);
    }
}

/// Mirrors what the title wrote into its shader-visible heaps without a
/// call: Grand Theft Auto VI copies descriptors (our records) into its heap
/// as bytes, so only a change of its memory shows them. Each slot of a page
/// written since the last sync is made again if its record changed (in the
/// world 1,300-14,400 slots a frame, against a few hundred views made by
/// calls). Called before each submission: shaders take descriptors from the
/// heap at indices in their data, where a slot never mirrored reads nothing.
#[cfg(windows)]
pub(crate) fn sync_heaps(scope: Option<&SyncScope>) {
    sync_heaps_as(scope, sync_in_place(), sync_fine(), sync_table_fine());
}

/// [`sync_heaps`], reading pages in place (`in_place`, [`sync_in_place`];
/// `crate::safecopy::install` done) and spread over `fine`'s threads
/// ([`sync_fine`]) as asked.
#[cfg(windows)]
fn sync_heaps_as(scope: Option<&SyncScope>, in_place: bool, fine: Option<&rayon::ThreadPool>, table_fine: Option<&rayon::ThreadPool>) {
    use crate::drawcost::exact::{self, Caller};
    // The submission's sync, or a round's (`begin_sync_round` set it), its
    // workers' too (`exactcost`).
    let _caller = exact::caller_unless_set(Caller::SyncSubmit);
    let tag = exact::current();
    /// A heap's start, its address, and the ranges written since the last
    /// sync, each with whether its pages had nothing mapped when taken.
    type Written = (u64, usize, Vec<(usize, usize, bool)>);
    // The written ranges of every heap, taken in one short hold of the lock.
    let work: Vec<Written> = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            .filter_map(|&(start, _, at)| {
                // SAFETY: registered heaps are live (removed when dropped).
                let heap = unsafe { &*(at as *const Heap) };
                // As before: ranges are taken only once the heap has its
                // host heap, so writes before that are not lost.
                let (Some(Some(host)), Some(written), Some(step)) =
                    (heap.host.get(), &heap.written, increment(heap.desc.kind))
                else {
                    return None;
                };
                if let Some(scope) = scope
                    && !heap.samplers()
                {
                    let key = std::sync::Arc::as_ptr(&host.viewed) as usize;
                    if !scope.direct.contains(&key) {
                        // Keep the dirty pages for the next shader that
                        // indexes this heap directly. Tables only need the
                        // records named by the recorded draw or dispatch.
                        if let Some(slots) = scope.table.get(&key) {
                            let _span = crate::drawcost::span(crate::drawcost::K::SubSyncTableTicks);
                            let _caller = exact::caller(Caller::SyncTable);
                            if let Some(pool) = table_fine {
                                sync_table_slots_parallel(pool, host, start, u64::from(step), heap.desc.count, slots);
                            } else {
                                sync_table_slots(host, start, u64::from(step), heap.desc.count, slots);
                            }
                        }
                        return None;
                    }
                }
                if !in_place {
                    // As before.
                    let runs = written.take(start as usize, usize::MAX);
                    return Some((start, at, runs.into_iter().map(|(a, b)| (a, b, false)).collect()));
                }
                // In place, the runs on pages with nothing mapped told apart:
                // those go through the kernel as before, not through a fault.
                let (copy, zero) = written.take_split(start as usize, usize::MAX);
                let mut runs: Vec<(usize, usize, bool)> =
                    copy.into_iter().map(|(a, b)| (a, b, false)).chain(zero.into_iter().map(|(a, b)| (a, b, true))).collect();
                runs.sort_unstable();
                Some((start, at, runs))
            })
            .collect()
    };
    // Then page by page, the lock held for one page at a time: title
    // threads writing views (`mirror`) wait on it, and held across every
    // page of every heap they waited ~100 ms a frame in the world (some
    // 650,000 slots checked a frame, 29 submissions). A heap is not dropped
    // while its page is made: `Heap::drop` takes the write lock to leave the
    // list, so a heap still listed under the lock is alive.
    let page_size = crate::watch::PAGE;
    if let Some(pool) = fine {
        // `VICTORY_SYNC_FINE`: the pages spread over threads of their own,
        // [`SYNC_FINE_PAGES`] a job.
        let pages: Vec<SyncPage> = work
            .iter()
            .flat_map(|(start, at, ranges)| {
                ranges.iter().flat_map(move |&(from, to, unmapped)| {
                    (from & !(page_size - 1)..to)
                        .step_by(page_size)
                        .map(move |page| SyncPage { start: *start, at: *at, from, to, page, unmapped })
                })
            })
            .collect();
        if pages.len() > SYNC_FINE_PAGES {
            use rayon::iter::ParallelIterator;
            use rayon::slice::ParallelSlice;
            SYNC_COUNTS[2].fetch_add(pages.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // What the submission lock's holder may do, its jobs may (no
            // job waits for that lock: `Host::quiet`).
            let holder = crate::host::holds_submissions();
            pool.install(|| {
                pages.par_chunks(SYNC_FINE_PAGES).for_each_init(
                    || vec![0u8; page_size],
                    |buf, job| {
                        let _caller = exact::caller(tag);
                        crate::host::as_holder(holder, || {
                            for page in job {
                                sync_page(page, buf, in_place);
                            }
                        });
                    },
                );
            });
            return;
        }
        let mut page_buf = vec![0u8; page_size];
        for page in &pages {
            sync_page(page, &mut page_buf, in_place);
        }
        return;
    }
    let mut page_buf = vec![0u8; page_size];
    for (start, at, ranges) in work {
        for (from, to, unmapped) in ranges {
            for page in (from & !(page_size - 1)..to).step_by(page_size) {
                if !sync_page(&SyncPage { start, at, from, to, page, unmapped }, &mut page_buf, in_place) {
                    break;
                }
            }
        }
    }
}

/// Copies the records of table slots needed by the submission. Consecutive
/// slots share a read, cut at a watch page so a hole cannot hide later slots.
#[cfg(windows)]
fn sync_table_slots(
    host: &host::HostHeap,
    start: u64,
    step: u64,
    count: u32,
    slots: &std::collections::BTreeSet<u32>,
) {
    let mut slots = slots.range(..count).copied().peekable();
    let mut bytes = Vec::new();
    while let Some(first) = slots.next() {
        let page = |slot| (start + u64::from(slot) * step) / crate::watch::PAGE as u64;
        let mut last = first + 1;
        while slots.peek().is_some_and(|&next| next == last && page(next) == page(first)) {
            slots.next();
            last += 1;
        }
        let from = start + u64::from(first) * step;
        bytes.resize((u64::from(last - first - 1) * step + 12) as usize, 0);
        if crate::host::read_into(from as *const u8, &mut bytes) {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::transfer(crate::copystat::Path::DescriptorRead, bytes.len());
                crate::copystat::add(crate::copystat::C::SyncSlots, u64::from(last - first));
            }
            host.sync_slots_bytes(first, last, start, step, from, &bytes);
        }
    }
}

/// Partition the requested slots into non-overlapping runs, bounded by pages.
#[cfg(any(windows, test))]
fn table_slot_runs(start: u64, step: u64, count: u32, page_size: u64, slots: &std::collections::BTreeSet<u32>) -> Vec<(u32, u32)> {
    let mut slots = slots.range(..count).copied().peekable();
    let mut runs = Vec::new();
    while let Some(first) = slots.next() {
        let page = |slot| (start + u64::from(slot) * step) / page_size;
        let mut last = first + 1;
        while slots.peek().is_some_and(|&next| next == last && page(next) == page(first)) {
            slots.next();
            last += 1;
        }
        runs.push((first, last));
    }
    runs
}

#[cfg(windows)]
fn sync_table_slots_parallel(pool: &rayon::ThreadPool, host: &host::HostHeap, start: u64, step: u64, count: u32, slots: &std::collections::BTreeSet<u32>) {
    use rayon::prelude::*;
    let runs = table_slot_runs(start, step, count, crate::watch::PAGE as u64, slots);
    let holder = crate::host::holds_submissions();
    pool.install(|| runs.par_iter().for_each_init(Vec::new, |bytes, &(first, last)| {
        let _caller = crate::drawcost::exact::caller(crate::drawcost::exact::Caller::SyncTable);
        crate::host::as_holder(holder, || {
            let from = start + u64::from(first) * step;
            bytes.resize((u64::from(last - first - 1) * step + 12) as usize, 0);
            if crate::host::read_into(from as *const u8, bytes) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::transfer(crate::copystat::Path::DescriptorRead, bytes.len());
                    crate::copystat::add(crate::copystat::C::SyncSlots, u64::from(last - first));
                }
                host.sync_slots_bytes(first, last, start, step, from, bytes);
            }
        });
    }));
}

/// A page of a heap's range written since the last sync, for
/// [`sync_heaps`]: the heap's start and address, the range, the page's
/// start (at or below `from`), and whether nothing was mapped there when the
/// range was taken.
#[cfg(windows)]
struct SyncPage {
    start: u64,
    at: usize,
    from: usize,
    to: usize,
    page: usize,
    unmapped: bool,
}

/// [`sync_heaps`] for one page, read into `page_buf` (at least a page):
/// false if the heap is gone or has no host heap (the rest of its range
/// need not be looked at).
#[cfg(windows)]
fn sync_page(&SyncPage { start, at, from, to, page, unmapped }: &SyncPage, page_buf: &mut [u8], in_place: bool) -> bool {
    let page_size = crate::watch::PAGE;
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(s, _, h)| (s, h) == (start, at)) {
        return false;
    }
    // SAFETY: listed under the lock we hold, so not yet dropped.
    let heap = unsafe { &*(at as *const Heap) };
    let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
        return false;
    };
    let step = u64::from(step);
    let (page, end) = (page.max(from), (page + page_size).min(to));
    let len = end - page;
    // By page: read the whole mapped range once; one with nothing mapped
    // (the title unmaps heap pages too) holds no records.
    let in_place = in_place && !unmapped;
    let read = if in_place {
        SYNC_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: our buffer of at least `len` bytes; a page of title memory
        // that is not there fails the copy instead of faulting.
        unsafe { crate::safecopy::copy(page_buf.as_mut_ptr(), page as *const u8, len) }
    } else {
        crate::host::read_into(page as *const u8, &mut page_buf[..len])
    };
    if !read {
        if in_place {
            SYNC_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return true;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::transfer(crate::copystat::Path::DescriptorRead, len);
    let (first, last) = ((page as u64 - start) / step, (end as u64 - start).div_ceil(step));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::SyncSlots,
        last.min(u64::from(heap.desc.count)).saturating_sub(first),
    );
    host.sync_slots_bytes(
        first as u32,
        last.min(u64::from(heap.desc.count)) as u32,
        start,
        step,
        page as u64,
        &page_buf[..len],
    );
    true
}

/// Since the last [`sync_line`]: pages [`sync_heaps`] read in place
/// ([`sync_in_place`]), those of them not all there, pages it spread over
/// threads ([`sync_fine`]), rounds asked of the heap-sync thread
/// ([`begin_sync_round`]), the microseconds submissions waited for them,
/// and rounds begun behind a submission's lists that the next one waited
/// for ([`wait_behind_round`]).
#[cfg(windows)]
static SYNC_COUNTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether [`sync_heaps`] reads a changed page of a heap's records where it
/// is, by a copy of our own that fails where a page is not there
/// (`crate::safecopy`), instead of through the kernel
/// (`VICTORY_SYNC_IN_PLACE=1`; off by default: `ReadProcessMemory`, as
/// before).
///
/// Ported from readmet3xt-lab/foxhound 769fe52 (from
/// Belobug/VIctory-Belobug-AMD 15ab94e; there the copy and the compare were
/// each a pass over the page, 7.4 and 5.3 ms a frame of six threads for 35
/// MB). Here the compare stays as it was (`HostHeap::sync_slots_bytes` reads
/// each record's view and generation against the slot's own): what goes is
/// the call into Wine's Unix side for every page, which touches every page
/// of the copy before it copies under a handler of its own. Changes nothing
/// of what is mirrored: a page that cannot be read is left, as before.
#[cfg(windows)]
fn sync_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_SYNC_IN_PLACE").is_some_and(|v| v != "0");
        let on = asked && crate::safecopy::install();
        if asked {
            tracing::info!(on, "the heaps' records read where they are (VICTORY_SYNC_IN_PLACE=1)");
        }
        on
    })
}

/// Pages [`sync_heaps`] gives one of its threads at a time
/// ([`sync_fine`]): foxhound 96dfd9b's fine jobs (2 pages and 64 records a
/// job in place of 8 and 256 there).
#[cfg(windows)]
const SYNC_FINE_PAGES: usize = 2;

/// The threads [`sync_heaps`] spreads its pages over, if it does
/// (`VICTORY_SYNC_FINE=1`, off by default: one page after another on the
/// submitting thread, as before; `VICTORY_SYNC_THREADS=<n>` threads, 4 if
/// not given, at most one fewer than the processors).
///
/// After readmet3xt-lab/foxhound 96dfd9b (from Belobug/VIctory-Belobug-AMD
/// a284ca7), which split that round's work finer: a round for one
/// submission found a dozen pages, two jobs on two of its six threads while
/// the submission waited. Our round had no threads of its own: here the
/// switch gives it some, with jobs that fine (the round's pages are those
/// written since the last, 400,000-580,000 slots a frame in the world, 36-659
/// ms a frame on the submitting thread in the Mac boots of 11-26). What is
/// mirrored is the same: pages are apart from one another and every slot's
/// own state is kept under the heap's locks, as for the title's threads
/// that write views meanwhile.
#[cfg(windows)]
fn sync_fine() -> Option<&'static rayon::ThreadPool> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0")) { return None; }
    sync_pool()
}

#[cfg(windows)]
fn sync_table_fine() -> Option<&'static rayon::ThreadPool> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_TABLE_FINE").is_some_and(|v| v != "0")) { return None; }
    sync_pool()
}

#[cfg(windows)]
fn sync_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let most = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(1).max(1));
        let threads = std::env::var("VICTORY_SYNC_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, most);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("heap sync {i}"))
            .build();
        match pool {
            Ok(pool) => {
                tracing::info!(threads, pages_a_job = SYNC_FINE_PAGES, "heap sync worker pool ready");
                Some(pool)
            }
            Err(error) => {
                tracing::warn!(%error, "heap sync worker pool unavailable; on the submitting thread");
                None
            }
        }
    })
    .as_ref()
}

/// When a submission's [`sync_heaps`] is begun on the heap-sync thread
/// ([`begin_sync_round`]) instead of being done in front of its preparing.
/// The switches compose: each one on adds its round.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SyncEarly {
    /// `VICTORY_HEAP_SYNC_AT_SUBMIT=1`: when the submission comes, before it
    /// waits for the submission lock; waited for before it takes the lock,
    /// and what was written since done under it as before.
    pub(crate) at_submit: bool,
    /// `VICTORY_HEAP_SYNC_FIRST=1`: as the submission takes the lock, beside
    /// the textures given up and the unordered views made again before it;
    /// with `at_submit` too, what was written since that round began.
    pub(crate) first: bool,
    /// `VICTORY_HEAP_SYNC_BEHIND=1`: as a submission's lists are sent, for
    /// the next one: run while the GPU runs them and while what they wrote
    /// goes back, waited for by the next submission at its sync, which
    /// then does what was written since (`Host::execute`).
    pub(crate) behind: bool,
}

#[cfg(windows)]
impl SyncEarly {
    /// Whether any round is begun early.
    pub(crate) fn any(self) -> bool {
        self.at_submit || self.first || self.behind
    }
}

/// Which [`SyncEarly`] rounds the switches ask for (all off by default).
/// `VICTORY_HEAP_SYNC_AT_SUBMIT` used to turn `VICTORY_HEAP_SYNC_FIRST` off
/// without a word (one or the other); now each adds its round.
///
/// Ported from readmet3xt-lab/foxhound d2e24b3 (from
/// Belobug/VIctory-Belobug-AMD 673be0e and a609a2f: the heaps' records asked
/// for at the title's submit, run while the submission waits in the line)
/// and 66f7e54 (a submission's round begun as it takes the lock, beside its
/// planning). Here submissions wait for one another at the submission lock
/// (`Host::execute`, one at a time from preparing to copy-back): a round
/// asked before that wait runs while another submission's work is on the
/// GPU. Not behaviour-neutral in timing: a record the title writes while
/// another submission's lists run may be mirrored before they end (as the
/// title's own view writes already are); the round under the lock still
/// finds what was written since. `behind` is the same rule begun one step
/// earlier, as the lists before are sent.
#[cfg(windows)]
pub(crate) fn sync_early() -> SyncEarly {
    static EARLY: std::sync::OnceLock<SyncEarly> = std::sync::OnceLock::new();
    *EARLY.get_or_init(|| {
        let on = |name: &str| std::env::var_os(name).is_some_and(|v| v != "0");
        let early = SyncEarly {
            at_submit: on("VICTORY_HEAP_SYNC_AT_SUBMIT"),
            first: on("VICTORY_HEAP_SYNC_FIRST"),
            behind: on("VICTORY_HEAP_SYNC_BEHIND"),
        };
        if early.any() {
            tracing::info!(?early, "the heaps' records begun on a thread of their own");
        }
        early
    })
}

/// The round [`begin_sync_round`] began behind the last submission's lists
/// (`VICTORY_HEAP_SYNC_BEHIND`), 0 if none is outstanding: the next
/// submission waits for it at its sync.
#[cfg(windows)]
static BEHIND_ROUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_HEAP_SYNC_BEHIND`: begins a round for the next submission, as
/// this one's lists are sent (by the submission lock's holder).
#[cfg(windows)]
pub(crate) fn begin_behind_round() {
    if let Some(round) = begin_sync_round() {
        BEHIND_ROUND.fetch_max(round, std::sync::atomic::Ordering::AcqRel);
    }
}

/// `VICTORY_HEAP_SYNC_BEHIND`: waits for the round begun behind the last
/// submission's lists, if one is outstanding; whether there was one.
#[cfg(windows)]
pub(crate) fn wait_behind_round() -> bool {
    let round = BEHIND_ROUND.swap(0, std::sync::atomic::Ordering::AcqRel);
    if round == 0 {
        return false;
    }
    wait_sync_round(round);
    SYNC_COUNTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

/// The heap-sync thread's rounds: the last asked for, the last done, and
/// whether one asked since that was done was asked by the submission lock's
/// holder.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64, bool)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0, false)), std::sync::Condvar::new());

/// Asks the heap-sync thread for a round of [`sync_heaps`] that begins
/// after this call (the thread is started on the first): its number, for
/// [`wait_sync_round`]. `None` if there is no such thread (then nothing was
/// asked; the caller syncs itself). A round asked by the submission lock's
/// holder (who waits for it) runs as that holder would (`Host::quiet`).
#[cfg(windows)]
pub(crate) fn begin_sync_round() -> Option<u64> {
    static THREAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let made = *THREAD.get_or_init(|| {
        std::thread::Builder::new()
            .name("victory heap sync".into())
            .spawn(|| loop {
                let (target, holder) = {
                    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                    while r.0 == r.1 {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                    }
                    let holder = std::mem::take(&mut r.2);
                    (r.0, holder)
                };
                // Every round asked up to `target` was asked before this one
                // began.
                let _ = std::panic::catch_unwind(|| {
                    let _caller = crate::drawcost::exact::caller(crate::drawcost::exact::Caller::SyncRound);
                    crate::host::as_holder(holder, || sync_heaps(None))
                });
                SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 = target;
                SYNC_ROUNDS.1.notify_all();
            })
            .is_ok()
    });
    if !made {
        return None;
    }
    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    r.0 += 1;
    r.2 |= crate::host::holds_submissions();
    let mine = r.0;
    drop(r);
    SYNC_ROUNDS.1.notify_all();
    SYNC_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(mine)
}

/// Waits until round `round` of [`begin_sync_round`] (or a later one) is done.
#[cfg(windows)]
pub(crate) fn wait_sync_round(round: u64) {
    let began = std::time::Instant::now();
    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    while r.1 < round {
        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
    }
    drop(r);
    SYNC_COUNTS[4].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Logs what the switches of [`sync_heaps`] did since the last call, per
/// frame, when one is on.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn sync_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [in_place, short, spread, rounds, waited, behind] = [0, 1, 2, 3, 4, 5].map(|i| SYNC_COUNTS[i].swap(0, Relaxed));
    let [quick, locked] = crate::bindless::quick_counts();
    if in_place + spread + rounds + quick + locked == 0 || frames <= 0.0 {
        return;
    }
    tracing::info!(
        "the heaps' records: pages read in place {:.1}/frame ({short} not all there; VICTORY_SYNC_IN_PLACE), on threads \
         {:.1}/frame (VICTORY_SYNC_FINE), rounds begun early {:.1}/frame ({:.1} behind the lists before, \
         VICTORY_HEAP_SYNC_BEHIND), {:.2} ms/frame waited for them (VICTORY_HEAP_SYNC_AT_SUBMIT, \
         VICTORY_HEAP_SYNC_FIRST, VICTORY_HEAP_SYNC_BEHIND); slot writes past the viewed lock {:.0}/frame, \
         under it {:.0}/frame (VICTORY_SPANS_QUICK)",
        in_place as f64 / frames,
        spread as f64 / frames,
        rounds as f64 / frames,
        behind as f64 / frames,
        waited as f64 / 1e3 / frames,
        quick as f64 / frames,
        locked as f64 / frames,
    );
}

/// Makes the views of slots `slots` that were left null (textures the title
/// placed itself, textures given up) in every shader-visible view heap, now
/// that shaders read them (`crate::shadow::take_reads`), and stamps what
/// they view as used (`crate::resource::evict`).
#[cfg(windows)]
pub(crate) fn make_read(slots: &[u32]) {
    let _caller = crate::drawcost::exact::caller(crate::drawcost::exact::Caller::MakeRead);
    if crate::heap_worker::on() {
        let frame = crate::queue::presented();
        let mut kick_heaps: Vec<usize> = Vec::new();
        let mut sync_uavs: Vec<(usize, u32)> = Vec::new();
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            for &(_, _, at) in heaps.iter() {
                // SAFETY: registered heaps are live (removed when dropped).
                let heap = unsafe { &*(at as *const Heap) };
                let Some(host) = heap.made_host() else {
                    continue;
                };
                if heap.desc.kind != VIEWS_KIND {
                    continue;
                }
                let mut unmade = Vec::new();
                for &i in slots.iter().filter(|&&i| i < heap.desc.count) {
                    host.stamp_read(i);
                    match host.unmade_read_kind(i) {
                        host::UnmadeRead::None => {}
                        host::UnmadeRead::Background => unmade.push(i),
                        host::UnmadeRead::Sync => sync_uavs.push((at, i)),
                    }
                }
                if !unmade.is_empty() {
                    host.prioritize_texture_slots(&unmade, frame);
                    kick_heaps.push(at);
                }
            }
            for (at, i) in sync_uavs {
                // SAFETY: registered heaps are live under `SHADER_HEAPS`.
                let heap = unsafe { &*(at as *const Heap) };
                if let (Some(host), Some(handle)) = (heap.made_host(), heap.handle(i)) {
                    host.mirror(i, handle, true);
                    host.stamp_read(i);
                }
            }
            // Kick while holding `SHADER_HEAPS.read()` so each heap stays live
            // while `kick` increments its refcount (never locks `Host::submitted`).
            for at in kick_heaps {
                // SAFETY: registered heaps are live under `SHADER_HEAPS`.
                crate::heap_worker::kick(unsafe { &*(at as *const Heap) });
            }
        }
        return;
    }
    // The placed textures those slots view are made first, without the
    // heaps' lock, which every title thread writing a view waits on (making
    // a texture takes up to milliseconds; title threads waited 1-6 s a frame,
    // runs evict2, noevict1). They are never released, so they outlive it;
    // the lock is held only to look the slots up and to make the views.
    let (placed, at): (Vec<View>, Vec<u32>) = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            // SAFETY: registered heaps are live (removed when dropped).
            .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
            .filter(|heap| heap.desc.kind == VIEWS_KIND)
            .filter_map(|heap| heap.host.get()?.as_ref().map(|host| (heap, host)))
            .flat_map(|(heap, host)| {
                slots.iter().filter(|&&i| i < heap.desc.count).filter_map(|&i| Some((host.unmade_placed(i)?, i)))
            })
            .unzip()
    };
    // mac: `VICTORY_FLICKER_WATCH=1`: the slots read while null, before
    // their textures are made.
    if crate::flicker::on() {
        flicker_reads(slots, &placed, &at);
    }
    #[cfg(test)]
    tests::while_making(slots);
    // Several at a time (each a committed texture; hundreds in a new shot,
    // 7 % of the submitting thread when made one by one, run evict5).
    crate::texture::in_parallel(placed.len(), |i| {
        let _ = host::placed_texture(&placed[i]);
    });
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        for &i in slots.iter().filter(|&&i| i < heap.desc.count) {
            host.mirror(i, start + u64::from(i) * u64::from(step), true);
            host.stamp_read(i);
        }
    }
}

/// mac: `VICTORY_FLICKER_WATCH=1`: logs which of `slots` (a submission's
/// shaders' first reads) were null when read: the views `placed` at slots
/// `at` (placed textures not made, [`HostHeap::unmade_placed`]) and the
/// other slots whose texture was given up. Before the textures are made, so
/// that "made already" means made before the read.
#[cfg(windows)]
fn flicker_reads(slots: &[u32], placed: &[View], at: &[u32]) {
    use crate::flicker::{Placed, Read, Why};
    let mut reads: Vec<Read> = Vec::new();
    for (view, &slot) in placed.iter().zip(at) {
        let why = crate::flicker::take(slot);
        let View::Placed(_, resource, desc) = view else { continue };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        let (width, height, mips, format) = crate::resource::desc_size(resource);
        let made_already = crate::resource::placed_made(address, resource);
        reads.push(Read { slot, why, placed: Some(Placed { address, width, height, mips, format, made_already }) });
    }
    let placed_at: std::collections::HashSet<u32> = at.iter().copied().collect();
    for &slot in slots.iter().filter(|s| !placed_at.contains(s)) {
        // A note of a slot made since (a draw read it through a table) is
        // dropped with it.
        if let Some(Why::GivenUp) = crate::flicker::take(slot) {
            reads.push(Read { slot, why: Some(Why::GivenUp), placed: None });
        }
    }
    crate::flicker::log_reads(crate::queue::presented(), slots.len(), &reads);
}

/// Wakes the background heap worker for any shader-visible view heap that has
/// queued texture slots or tracked bindless textures.
#[cfg(windows)]
pub(crate) fn kick_worker_heaps() {
    if !crate::heap_worker::on() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live under `SHADER_HEAPS`.
        let heap = unsafe { &*(at as *const Heap) };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        let Some(host) = heap.made_host() else {
            continue;
        };
        if host.has_queued_textures() || host.viewed.has_textures() {
            crate::heap_worker::kick(heap);
        }
    }
}

/// Makes again, in every shader-visible view heap, the unordered texture
/// views left null when their textures were given up
/// (`VICTORY_EVICT_HEAP_UAV`): from now on shaders write through heaps.
#[cfg(windows)]
pub(crate) fn remake_unordered() {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut made = 0;
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), Some(step), VIEWS_KIND) = (heap.host.get(), increment(heap.desc.kind), heap.desc.kind) {
            made += host.remake_unordered(start, u64::from(step));
        }
    }
    tracing::info!(made, "shaders write through heaps: unordered texture views made again");
}

/// The host textures (raw pointers) that slots `slots` of the
/// shader-visible view heaps view.
#[cfg(windows)]
pub(crate) fn read_textures(slots: &[u32]) -> std::collections::HashSet<usize> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut textures = std::collections::HashSet::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            textures.extend(host.textures_at(slots));
        }
    }
    textures
}

/// Every shader-visible view heap's title slots viewing one of the host
/// textures `textures` (raw pointers) are left null, made again when read
/// (`crate::resource::evict` gives those textures up). Dynamic slots stay
/// made for the lists that recorded them.
#[cfg(windows)]
pub(crate) fn evict(textures: &std::collections::HashSet<usize>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            host.evict(textures);
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the host heap behind the title heap at `heap` while that
/// heap cannot be released; None if it is gone or has no host heap.
#[cfg(windows)]
pub(crate) fn with_host<R>(heap: usize, f: impl FnOnce(&host::HostHeap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == heap) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped, which waits
    // for the lock we hold).
    let host = unsafe { &*(heap as *const Heap) }.host.get()?.as_ref()?;
    Some(f(host))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        crate::resident::cold(self.start);
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        unregister_heap(&mut heaps, at);
        // Nothing can find the heap by now. The table's lock is taken
        // inside the heaps' lock (`memory::bind`), never the other way
        // round, so it is taken here after the heaps' lock is let go.
        drop(heaps);
        crate::memory::release(at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(any(windows, test))]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // Render target and depth views: a packed 16-bit target may be
        // R8G8B8A8_UNORM on this GPU (`resource::target_format`).
        words[0] = crate::resource::target_format(words[0]);
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_RENDER_TARGET_VIEW_DESC,
        D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    };
    assert!(size_of::<D3D12_RENDER_TARGET_VIEW_DESC>() == 24);
    assert!(std::mem::offset_of!(D3D12_RENDER_TARGET_VIEW_DESC, Anonymous) == 8);
    assert!(size_of::<D3D12_DEPTH_STENCIL_VIEW_DESC>() == 24);
    assert!(std::mem::offset_of!(D3D12_DEPTH_STENCIL_VIEW_DESC, Anonymous) == 12);
    assert!(size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() == 40);
    assert!(std::mem::offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous) == 16);
    assert!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == 40);
    assert!(std::mem::offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, Anonymous) == 8);
};

/// Zeroes the union tail words an RTV or DSV dimension does not use so
/// uninitialized caller stack bytes do not cause false target-cache misses.
/// Unknown dimensions and dimension 0 keep every word unchanged.
fn sanitize_target_words(words: &mut [u32; 6], depth: bool) {
    let (start, used) = if depth {
        // D3D12_DSV_DIMENSION: 1D, 1D array, 2D, 2D array, 2D MS, 2D MS array.
        const USED: [usize; 7] = [0, 1, 3, 1, 3, 0, 2];
        (3, USED.get(words[1] as usize).copied())
    } else {
        // D3D12_RTV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS,
        // 2D MS array, 3D.
        const USED: [usize; 9] = [0, 3, 1, 3, 2, 4, 0, 2, 3];
        (2, USED.get(words[1] as usize).copied())
    };
    if let Some(used) = used.filter(|_| words[1] != 0) {
        words[start + used..6].fill(0);
    }
}

fn write_target_record(
    tag: u32,
    depth: bool,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    let desc_words = words(desc).map(|mut w| {
        sanitize_target_words(&mut w, depth);
        w
    });
    let record = RtvRecord {
        tag,
        described: u32::from(desc_words.is_some()),
        resource,
        desc: desc_words.unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    write_target_record(RTV_TAG, false, resource, desc, handle);
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    write_target_record(DSV_TAG, true, resource, desc, handle);
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
/// shortcut: views without a resource object (constant buffers, memory
/// views, samplers) are kept for the run; they are bounded by the title's
/// memory and sampler states. None can be freed by age: a descriptor naming
/// one may lie anywhere in title memory (a table written once at load, or
/// copied as bytes), and freeing the oldest left the world's tables null.
/// In Grand Theft Auto VI they are not few: constant buffer and placed views
/// at ever-new addresses, ~13,000 a second in the world (ram-1: 3.37 M
/// entries 195 s in, 2.6 GB). `VICTORY_VIEW_INDEX_RECENT` keeps only the
/// newest of them findable for reuse ([`Views::recent`]); their entries stay.
#[cfg_attr(test, derive(Default))]
struct Views {
    /// Each entry's view and generation, in chunks that never move: one
    /// `Vec` of them doubled by copying itself whole (4.35 GB at once in a
    /// late-scene boot, swap +660 MB in two minutes after it).
    list: Chunked<(View, u32)>,
    /// Live entries in [`index`](Self::index) holding constant buffer views
    /// (`[0]`) and placed memory views (`[1]`), kept O(1) as entries change.
    address_entries: [u64; 2],
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// With `VICTORY_VIEW_INDEX_RECENT=<n>`: the entries of views without a
    /// resource object that [`index`](Self::index) finds, oldest first.
    /// Past `n` the oldest view leaves the index, not the table: every
    /// descriptor naming its entry still reads it, and the same view made
    /// again gets an entry of its own. The index (a 136-byte key per entry,
    /// walked to a random leaf by every new view) stays the size of the
    /// newest `n`.
    recent: std::collections::VecDeque<u32>,
    /// Views [`recent`](Self::recent) took out of the index (diagnostics).
    unindexed: u64,
}

/// Entries per chunk of [`Chunked`].
const CHUNK: usize = 1 << 16;

/// A list in fixed chunks of [`CHUNK`] entries: an index stays valid and
/// growing never copies what is there.
struct Chunked<T> {
    chunks: Vec<Vec<T>>,
    len: usize,
}

impl<T> Chunked<T> {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, i: usize) -> Option<&T> {
        self.chunks.get(i / CHUNK)?.get(i % CHUNK)
    }

    fn push(&mut self, value: T) {
        if self.len % CHUNK == 0 {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        self.chunks
            .last_mut()
            .expect("a chunk with room")
            .push(value);
        self.len += 1;
    }
}

impl<T> Default for Chunked<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> std::ops::Index<usize> for Chunked<T> {
    type Output = T;

    fn index(&self, i: usize) -> &T {
        &self.chunks[i / CHUNK][i % CHUNK]
    }
}

impl<T> std::ops::IndexMut<usize> for Chunked<T> {
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.chunks[i / CHUNK][i % CHUNK]
    }
}

/// How many views without a resource object the index keeps findable
/// (`VICTORY_VIEW_INDEX_RECENT`, 0 or unset: all of them).
fn index_recent() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VIEW_INDEX_RECENT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Read by every view written and every slot a draw binds, on the
/// title's threads at once; written when a view is first seen or its
/// resource released.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Chunked::new(),
    address_entries: [0, 0],
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    recent: std::collections::VecDeque::new(),
    unindexed: 0,
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }
}

impl Views {
    /// Counts a new entry of a view without a resource object, which stays.
    fn count_address(&mut self, view: &View) {
        match view {
            View::Constant(..) => self.address_entries[0] += 1,
            View::Placed(..) => self.address_entries[1] += 1,
            _ => {}
        }
    }

    /// Looks up `view`, or inserts it: its `(index, generation)`.
    fn entry_kept(&mut self, view: View) -> (u32, u32) {
        self.entry_kept_with(view, index_recent())
    }

    /// [`entry_kept`](Self::entry_kept) keeping `recent` views without a
    /// resource object in the index (0: all).
    fn entry_kept_with(&mut self, view: View, recent: usize) -> (u32, u32) {
        if let Some(&i) = self.index.get(&view) {
            return (i, self.list[i as usize].1);
        }
        let ownerless = recent != 0
            && view.resources() == [0, 0]
            && matches!(view, View::Constant(..) | View::Placed(..));
        let i = match self.free.pop() {
            Some(i) => {
                self.list[i as usize].0 = view.clone();
                i
            }
            None => {
                self.list.push((view.clone(), 1));
                self.list.len() as u32 - 1
            }
        };
        let generation = self.list[i as usize].1;
        self.count_address(&view);
        for r in view.resources().into_iter().filter(|&r| r != 0) {
            self.by_resource.entry(r).or_default().push(i);
        }
        self.index.insert(view, i);
        if ownerless {
            self.recent.push_back(i);
            while self.recent.len() > recent {
                let Some(old) = self.recent.pop_front() else {
                    break;
                };
                // Only the index forgets it: the entry and its generation
                // stay for every descriptor that names it.
                let key = &self.list[old as usize].0;
                if self.index.get(key) == Some(&old) {
                    self.index.remove(key);
                    self.unindexed += 1;
                }
            }
        }
        (i, generation)
    }
}

/// Views without a resource object taken out of the index (`VICTORY_VIEW_INDEX_RECENT`).
#[cfg(any(all(windows, feature = "diagnostics"), test))]
pub(crate) fn views_unindexed() -> u64 {
    VIEWS.read().unwrap_or_else(|e| e.into_inner()).unindexed
}

/// O(1) view-table counts for diagnostics: `[slots_total, live, cbv_live, placed_live]`.
#[cfg(any(all(windows, feature = "diagnostics"), test))]
pub(crate) fn views_kept() -> [u64; 4] {
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    [
        views.list.len() as u64,
        views.index.len() as u64,
        views.address_entries[0],
        views.address_entries[1],
    ]
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    // A view seen before, as most are: its entry is found under the shared
    // lock, which keeps `forget` from making it stale while it is written.
    let known = {
        let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
        let found = views.index.get(&view).map(|&i| (i, views.list[i as usize].1));
        if let Some((i, generation)) = found {
            // SAFETY: the handle is a descriptor slot, at least 16 bytes.
            unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
        }
        found.is_some()
    };
    if known {
        #[cfg(windows)]
        mirror(handle);
        return;
    }
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let (i, generation) = views.entry_kept(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    drop(views);
    #[cfg(windows)]
    mirror(handle);
}

/// Bumped whenever [`forget`] invalidates a recorded view while holding `VIEWS`.
static VIEWS_FORGOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(any(windows, test))]
pub(crate) fn views_forgot() -> u64 {
    VIEWS_FORGOT.load(std::sync::atomic::Ordering::Acquire)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    let mut removed = false;
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        views.list[i as usize].1 = generation.wrapping_add(1).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        removed = true;
    }
    if removed {
        VIEWS_FORGOT.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// A current view whose resources cannot be freed while it is used: it holds
/// a reference on each resource object the view names (and none is made for
/// a resource the title's last release had already reached). The title's
/// release never waits for it. A release that would have been the last runs
/// at the pin's drop instead, on whichever thread drops it, so a pin is
/// dropped outside the locks the destructor takes (`VIEWS`, `bindless`,
/// `shadow`).
#[cfg(any(windows, test))]
pub(crate) struct ViewPin {
    view: View,
    held: [usize; 2],
}

#[cfg(any(windows, test))]
impl std::ops::Deref for ViewPin {
    type Target = View;

    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

#[cfg(any(windows, test))]
impl std::fmt::Debug for ViewPin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.view.fmt(f)
    }
}

#[cfg(any(windows, test))]
impl Drop for ViewPin {
    fn drop(&mut self) {
        for r in self.held.into_iter().filter(|&r| r != 0) {
            crate::object::release_ref(r as This);
        }
    }
}

/// The view of entry `i` if `generation` is still its own, pinned until the
/// returned value is dropped.
///
/// The references are taken under the shared lock. `Resource::drop` takes
/// the exclusive one (`forget`) before its memory goes, so the address of a
/// current entry's resource is still there to count on. A resource whose
/// count already reached zero is on its way out, and the view is not current
/// for it.
#[cfg(any(windows, test))]
fn view_at(i: u32, generation: u32) -> Option<ViewPin> {
    // `VICTORY_VIEW_LOCAL`: a view without a resource object, as kept the
    // last time it was looked up (such an entry never changes).
    let local = view_local::on();
    if local && let Some(view) = view_local::get(i, generation) {
        crate::drawcost::bind::count(crate::drawcost::bind::P::Local, 1);
        return Some(ViewPin { view, held: [0, 0] });
    }
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    let (view, current) = views.list.get(i as usize)?;
    if *current != generation {
        return None;
    }
    let view = view.clone();
    let mut held = [0usize; 2];
    let mut all = true;
    for (slot, r) in view.resources().into_iter().enumerate() {
        if r == 0 {
            continue;
        }
        if crate::object::try_add_ref(r as This) {
            held[slot] = r;
        } else {
            all = false;
        }
    }
    drop(views);
    if local && view.resources() == [0, 0] {
        view_local::put(i, generation, &view);
    }
    // Dropped here, with the lock released, if a resource was already gone:
    // the references taken on the others may be their last.
    let pin = ViewPin { view, held };
    all.then_some(pin)
}

/// For each record (tag, index, generation): whether it names a view that
/// is current, as [`view_at`] would find it (one lock for them all).
fn views_current_into(records: &[[u32; 3]], out: &mut Vec<bool>) {
    out.clear();
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    out.extend(records.iter().map(|&[tag, i, generation]| {
        tag == VIEW_TAG && views.list.get(i as usize).is_some_and(|(_, current)| *current == generation)
    }));
}

/// The view recorded at `handle`, if one is (and its resource is alive),
/// pinned until the returned value is dropped.
#[cfg(any(windows, test))]
pub(crate) fn view(handle: u64) -> Option<ViewPin> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()
}

/// The view recorded at `handle` and the `(generation << 32) | index` key that
/// identifies that specific record (`host::HostHeap::publish`).
#[cfg(any(windows, test))]
pub(crate) fn view_and_key(handle: u64) -> Option<(ViewPin, u64)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: as in `view`.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    Some((
        view_at(i, generation)?,
        u64::from(generation) << 32 | u64::from(i),
    ))
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
///
/// A null `desc` writes a null CBV (`Constant(0, 0)`), matching D3D12's
/// `CreateConstantBufferView` with a null description. Leaving the slot
/// untouched would keep a stale view active.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let view = match words(desc) {
        Some([lo, hi, size, _]) => {
            let address = u64::from(lo) | u64::from(hi) << 32;
            View::Constant(address, size)
        }
        None => View::Constant(0, 0),
    };
    record(handle, view);
}

/// Copies only the defined fields of a 56-byte `ResourceDesc`, leaving struct
/// padding words 1 (after `Dimension`) and 13 (after `Flags`) zeroed so
/// uninitialized caller stack bytes do not mint duplicate `VIEWS` entries.
/// Always on: both a deduplicated table entry and `VICTORY_VIEW_INDEX_RECENT`
/// walk fewer cold keys this way, and the fields themselves are unchanged.
fn placed_resource_words(desc: *const [u32; 14]) -> Option<[u32; 14]> {
    if desc.is_null() {
        return None;
    }
    let src = desc.cast::<u32>();
    let mut fields = [0u32; 14];
    // SAFETY: the caller supplies a 56-byte `ResourceDesc`, possibly unaligned.
    // `Dimension` occupies word 0; `Alignment` through `Flags` occupy words 2..13.
    unsafe {
        fields[0] = src.read_unaligned();
        fields[2..13].copy_from_slice(&src.add(2).cast::<[u32; 11]>().read_unaligned());
    }
    Some(fields)
}

/// Zeroes SRV alignment padding (word 3) and the unused tail of the view
/// union for known non-zero SRV/UAV dimensions so uninitialized caller bytes
/// do not defeat `VIEWS` deduplication. Unknown dimensions and dimension 0
/// keep every word unchanged.
fn sanitize_view_words(words: &mut [u32; 10], unordered: bool) {
    let (start, used) = if unordered {
        // D3D12_UAV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS,
        // 2D MS array, 3D.
        const USED: [usize; 9] = [0, 7, 1, 3, 2, 4, 0, 2, 3];
        (2, USED.get(words[1] as usize).copied())
    } else {
        // D3D12_SRV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS,
        // 2D MS array, 3D, cube, cube array, acceleration structure.
        const USED: [usize; 12] = [0, 5, 3, 5, 4, 6, 0, 2, 3, 3, 5, 2];
        (4, USED.get(words[1] as usize).copied())
    };
    if let Some(used) = used.filter(|_| words[1] != 0) {
        if !unordered {
            words[3] = 0;
        }
        words[start + used..10].fill(0);
    }
}

fn view_words(desc: *const [u32; 10], unordered: bool) -> Option<[u32; 10]> {
    let mut d = words(desc)?;
    sanitize_view_words(&mut d, unordered);
    Some(d)
}

fn placed_view_words(desc: *const [u32; 16], unordered: bool) -> Option<[u32; 16]> {
    let mut d = words(desc)?;
    let head: &mut [u32; 10] = (&mut d[..10]).try_into().expect("10-word prefix");
    sanitize_view_words(head, unordered);
    Some(d)
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, view_words(desc, false)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, view_words(desc, true));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) =
        (placed_resource_words(resource), placed_view_words(desc, false))
    {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) =
        (placed_resource_words(resource), placed_view_words(desc, true))
    {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track_resting(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    let at = std::ptr::from_ref::<Heap>(&heap) as usize;
    #[cfg(not(windows))]
    let _ = visible;
    let result = object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out);
    #[cfg(windows)]
    if visible && result == crate::object::S_OK {
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        register_heap(&mut heaps, (start, start + size), at);
        drop(heaps);
        // The heap sync reads the title's descriptors back every frame
        // (`VICTORY_WORKING_SET_CAP_MB`: kept in RAM).
        let what = if desc.kind == SAMPLERS { "sampler heap" } else { "view heap" };
        crate::resident::hot(start, size, what);
    }
    result
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
pub(crate) mod tests {
    /// Work to run while `make_read` makes the textures of a read slot (the
    /// slot), outside the heaps' lock.
    pub(crate) static WHILE_MAKING: std::sync::Mutex<Option<(u32, Work)>> = std::sync::Mutex::new(None);

    /// The work [`WHILE_MAKING`] runs.
    pub(crate) type Work = Box<dyn FnOnce() + Send>;

    pub(crate) fn while_making(slots: &[u32]) {
        let mut hook = WHILE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
        if hook.as_ref().is_some_and(|(slot, _)| slots.contains(slot))
            && let Some((_, work)) = hook.take()
        {
            drop(hook);
            work();
        }
    }

    use super::*;

    #[test]
    fn table_runs_cover_only_requested_slots_and_stop_at_pages() {
        let slots = [0, 1, 3, 127, 128, 129, 300].into_iter().collect();
        assert_eq!(table_slot_runs(0, 32, 200, 4096, &slots), vec![(0, 2), (3, 4), (127, 128), (128, 130)]);
    }

    use crate::object::{S_OK, slot};

    #[test]
    fn placed_view_resource_padding_deduplicates_only_when_enabled() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let resource = [3, 0, 0, 0, 8, 0, 8, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let mut padded = resource;
        padded[1] = 0xaaaa_aaaa;
        padded[13] = 0xbbbb_bbbb;
        for create in [create_placed_srv as extern "system" fn(_, _, _, _), create_placed_uav] {
            create(std::ptr::null(), &resource, &view_desc, handle);
            let first = slot;
            create(std::ptr::null(), &padded, &view_desc, handle);
            assert_eq!(slot, first, "only padding differs, so the entry is reused");
            let mut different = resource;
            different[12] = 4;
            create(std::ptr::null(), &different, &view_desc, handle);
            assert_ne!(slot, first, "flags must remain significant");
        }
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    /// `VICTORY_HEAP_SYNC_BEHIND`: a round begun behind a submission's lists
    /// is waited for by the next submission once; with none begun since,
    /// the one after waits for nothing.
    #[cfg(windows)]
    #[test]
    fn a_round_begun_behind_is_waited_for_once() {
        begin_behind_round();
        assert!(wait_behind_round(), "the round begun is outstanding");
        assert!(!wait_behind_round(), "nothing outstanding after it");
        // Two begun before a wait: the later covers the earlier.
        begin_behind_round();
        begin_behind_round();
        assert!(wait_behind_round());
        assert!(!wait_behind_round());
        let r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        assert!(r.1 >= 3, "the rounds asked were done");
    }

    /// A released view heap takes its title memory page table with it, also
    /// when no heap is made at its address afterwards (else the table, its
    /// 16.8 MiB mapping and the copies it names live on).
    #[cfg(windows)]
    #[test]
    fn a_released_view_heap_drops_its_page_table() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 1000,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let key = h as usize;
        assert!(heap(h).host().is_some(), "a host heap");
        let list = host.new_list().unwrap();
        assert!(crate::memory::bind(&list, key).is_some(), "a page table");
        assert!(crate::memory::has_table(key));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
        assert!(!crate::memory::has_table(key), "released with its heap");
    }

    #[test]
    fn registering_a_heap_retires_overlapping_ranges_but_keeps_adjacent_ones() {
        let mut heaps = vec![(10, 20, 1), (20, 30, 2), (30, 40, 3), (40, 50, 4)];
        register_heap(&mut heaps, (15, 35), 5);
        assert_eq!(heaps, [(40, 50, 4), (15, 35, 5)]);
        register_heap(&mut heaps, (35, 40), 6);
        assert_eq!(heaps, [(40, 50, 4), (15, 35, 5), (35, 40, 6)]);
    }

    #[test]
    fn lookup_is_half_open_and_refuses_ambiguous_ranges() {
        let heaps = [(10, 20, 1), (20, 30, 2)];
        assert_eq!(heap_at(&heaps, 10), Some(1));
        assert_eq!(heap_at(&heaps, 19), Some(1));
        assert_eq!(heap_at(&heaps, 20), Some(2));
        assert_eq!(heap_at(&heaps, 30), None);
        assert_eq!(heap_at(&[(10, 30, 1), (20, 40, 2)], 25), None);
    }

    #[test]
    fn unregistering_a_retired_heap_keeps_its_replacement() {
        let mut heaps = vec![(10, 20, 1)];
        register_heap(&mut heaps, (10, 20), 2);
        unregister_heap(&mut heaps, 1);
        assert_eq!(heaps, [(10, 20, 2)]);
    }

    #[cfg(windows)]
    struct HeapOwner(This);

    #[cfg(windows)]
    impl Drop for HeapOwner {
        fn drop(&mut self) {
            if !self.0.is_null() {
                slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
            }
        }
    }

    #[cfg(windows)]
    fn owner(desc: HeapDesc, placement: Placement) -> HeapOwner {
        let mut this = std::ptr::null();
        assert_eq!(create(desc, placement, &mut this), S_OK);
        HeapOwner(this)
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0).as_deref(), Some(&View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1).as_deref(), Some(&View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2).as_deref(), view(s0).as_deref());
        assert_eq!(view(s3).as_deref(), view(s1).as_deref());
        assert!(view(at(0) + 8).is_none());
        heap[0] = 0;
    }

    /// An object of ours that frees itself at its last release, as a
    /// resource does: its views go stale first (`forget`), and `FREED` notes
    /// its address.
    static FREED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

    fn freed(address: usize) -> bool {
        FREED.lock().unwrap().contains(&address)
    }

    extern "system" fn release_resource_like(this: This) -> u32 {
        if crate::object::refs(this) == 1 {
            forget(this as usize);
            FREED.lock().unwrap().push(this as usize);
        }
        crate::object::release_boxed::<crate::object::Object>(this)
    }

    /// A null CBV description overwrites the slot (D3D12 null CBV), so a
    /// later read does not see the previous view.
    #[test]
    fn null_cbv_clears_a_stale_view() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let a = slots.as_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], a);
        assert_eq!(view(a).as_deref(), Some(&View::Constant(0x1_0000_1000, 256)));
        create_cbv(null, std::ptr::null(), a);
        assert_eq!(view(a).as_deref(), Some(&View::Constant(0, 0)));
        create_srv(null, null, std::ptr::null(), a);
        assert_eq!(view(a).as_deref(), Some(&View::Shader(0, None)));
        create_cbv(null, std::ptr::null(), a);
        assert_eq!(view(a).as_deref(), Some(&View::Constant(0, 0)));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = crate::object::test_object(release_resource_like);
        let address = resource as usize;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a).as_deref(), Some(&View::Shader(address, None)));
        // The last release frees the object, and its views go stale.
        assert_eq!(crate::object::release_ref(resource), 0);
        assert!(view(a).is_none(), "stale after release");
        let again = crate::object::test_object(release_resource_like);
        create_srv(null, again, std::ptr::null(), b);
        assert_eq!(
            view(b).as_deref(),
            Some(&View::Shader(again as usize, None))
        );
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old[1..], new[1..], "a new entry or generation");
        assert_eq!(crate::object::release_ref(again), 0);
    }

    /// A final release with the view pinned does not wait: the title's call
    /// returns at once, the resource is kept alive, and the last pin's drop
    /// does the freeing (which makes the views stale then).
    #[test]
    fn a_pinned_resource_is_freed_by_the_last_pin() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let at = slots.as_ptr() as u64;
        let resource = crate::object::test_object(release_resource_like);
        let address = resource as usize;
        FREED.lock().unwrap().retain(|&a| a != address);
        create_srv(null, resource, std::ptr::null(), at);
        let first = view(at).expect("a current view");
        let second = view(at).expect("the same current view again");

        // The title releases its last reference with both pins held; the
        // call returns while the object is held by them.
        assert_eq!(crate::object::release_ref(resource), 2);
        assert!(!freed(address));
        assert!(view(at).is_some(), "the entry stays current while pinned");
        drop(first);
        assert!(!freed(address));
        drop(second);
        assert!(freed(address), "the last pin freed it");
        assert!(view(at).is_none(), "stale after the last pin");
    }

    /// A record the title copies into its shader-visible heap as bytes (no
    /// call) is made on the host at the next sync, and only then.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        let memory = crate::watch::tests::pool(1);
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            // Our record, written where no heap sees it, then copied in.
            let mut elsewhere = [0u64; 2];
            let at = elsewhere.as_mut_ptr() as u64;
            create_sampler(std::ptr::null(), &[21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0], at);
            let slot = memory as u64 + 5 * 16;
            // SAFETY: 16 bytes of each, ours; the heap's page is guarded
            // (our handler opens it).
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, slot as *mut u8, 16) };
            assert!(!host.made(5));
            sync_heaps(None);
            assert!(host.made(5), "made at the sync");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// `VICTORY_SYNC_IN_PLACE` and `VICTORY_SYNC_FINE`: records copied as
    /// bytes into a view heap of several pages are made at the next sync,
    /// read in place and on threads of their own, and a record cleared
    /// leaves its slot, as through the kernel on the submitting thread.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_read_in_place_and_on_threads() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        assert!(crate::safecopy::install());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().expect("threads");
        let pages = 3;
        let memory = crate::watch::tests::pool(pages);
        let per_page = (crate::watch::PAGE / 32) as u32;
        let count = pages as u32 * per_page;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement {
            address: memory as u64,
            size: u64::from(count) * 32,
        };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            // A view of no memory (as `heap_syncs_make_the_slots_whose_records_changed`),
            // written where no heap sees it, then copied into a slot of
            // each page.
            let mut elsewhere = [0u64; 4];
            let at = elsewhere.as_mut_ptr() as u64;
            create_cbv(std::ptr::null(), &[0, 0, 256, 0], at);
            let slots: Vec<u32> = (0..pages as u32).map(|p| p * per_page + 3 + p).collect();
            for &s in &slots {
                // SAFETY: 32 bytes of each, ours; the heap's pages are
                // guarded (our handler opens them).
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, (memory as u64 + u64::from(s) * 32) as *mut u8, 32) };
                assert!(!host.made(s));
            }
            let read = SYNC_COUNTS[0].load(std::sync::atomic::Ordering::Relaxed);
            sync_heaps_as(None, true, Some(&pool), None);
            assert!(slots.iter().all(|&s| host.made(s)), "made at the sync, read in place on threads");
            assert!(SYNC_COUNTS[0].load(std::sync::atomic::Ordering::Relaxed) >= read + pages as u64);
            // SAFETY: as above.
            unsafe { std::ptr::write_bytes((memory as u64 + u64::from(slots[1]) * 32) as *mut u8, 0, 32) };
            sync_heaps_as(None, true, None, None);
            assert!(host.made(slots[0]) && !host.made(slots[1]) && host.made(slots[2]), "a cleared record leaves its slot");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// Table-only syncs produce the same slots on the caller and the pool.
    #[cfg(windows)]
    #[test]
    fn table_sync_serial_and_workers_are_equivalent() {
        assert!(crate::host::host().is_some(), "test requires a host GPU");
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let pages = 2;
        let memory = crate::watch::tests::pool(pages);
        let count = (pages * crate::watch::PAGE / 32) as u32;
        let desc = HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 1 };
        let placement = Placement { address: memory as u64, size: u64::from(count) * 32 };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        {
            let host = heap(h).host().expect("host heap");
            let mut record = [0u64; 4];
            let at = record.as_mut_ptr() as u64;
            create_cbv(std::ptr::null(), &[0, 0, 256, 0], at);
            let slots: std::collections::BTreeSet<u32> = [2, 3, 7, count / 2, count / 2 + 1].into_iter().collect();
            let mut scope = SyncScope::default();
            for &i in &slots { scope.slot(&host.viewed, i); }
            for &i in &slots {
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, (memory as u64 + u64::from(i) * 32) as *mut u8, 32) };
            }
            sync_heaps_as(Some(&scope), false, None, None);
            let serial: Vec<_> = slots.iter().map(|&i| host.made(i)).collect();
            assert!(serial.iter().all(|&made| made));
            for &i in &slots {
                unsafe { std::ptr::write_bytes((memory as u64 + u64::from(i) * 32) as *mut u8, 0, 32) };
            }
            sync_heaps_as(Some(&scope), false, None, None);
            assert!(slots.iter().all(|&i| !host.made(i)));
            for &i in &slots {
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, (memory as u64 + u64::from(i) * 32) as *mut u8, 32) };
            }
            sync_heaps_as(Some(&scope), false, None, Some(&pool));
            assert_eq!(serial, slots.iter().map(|&i| host.made(i)).collect::<Vec<_>>());
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// A placed heap reused at the same address replaces the stale range;
    /// descriptor writes go only to the new heap.
    #[cfg(windows)]
    #[test]
    fn overlapping_placed_heaps_mirror_into_the_replacement() {
        let mut memory = vec![0u8; 2 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let placement = Placement {
            address,
            size: 2 * 32,
        };
        let old = owner(desc, placement);
        let new = owner(desc, placement);
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                heaps
                    .iter()
                    .filter(|&&(start, end, _)| (start..end).contains(&address))
                    .count(),
                1
            );
            assert_eq!(heap_at(&heaps, address), Some(new.0 as usize));
        }

        create_cbv(std::ptr::null(), &[0x1000, 1, 256, 0], address);
        assert!(heap(old.0).pending.lock().unwrap().is_empty());
        assert_eq!(heap(new.0).pending.lock().unwrap().as_slice(), [0]);

        drop(old);
        create_cbv(std::ptr::null(), &[0x2000, 1, 256, 0], address + 32);
        assert_eq!(heap(new.0).pending.lock().unwrap().as_slice(), [0, 1]);
    }

    /// A creation that does not hand out a heap must not retire an existing
    /// registration for the same memory.
    #[cfg(windows)]
    #[test]
    fn failed_overlapping_creation_keeps_the_existing_heap() {
        let mut memory = vec![0u8; 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 1,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let placement = Placement { address, size: 32 };
        let existing = owner(desc, placement);
        let extended = Extended(desc, placement);
        let bad_iid = [0xff; 16];
        let mut out = std::ptr::null();
        assert_ne!(
            create_heap(std::ptr::null(), &extended.0, &bad_iid, &mut out),
            S_OK
        );
        assert!(out.is_null());
        assert_eq!(
            create_heap(
                std::ptr::null(),
                &extended.0,
                &HEAP_IIDS[0],
                std::ptr::null_mut()
            ),
            crate::object::S_FALSE
        );
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(heap_at(&heaps, address), Some(existing.0 as usize));
        }
        create_cbv(std::ptr::null(), &[0x3000, 1, 256, 0], address);
        assert_eq!(heap(existing.0).pending.lock().unwrap().as_slice(), [0]);
    }

    /// Grand Theft Auto VI places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement { address, size: 64 * 32 };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Remove the placed heap from the registry before its memory can
        // be reused by another heap.
        release(h);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        release(h);

        #[cfg(windows)]
        {
            // Reuse the address without relying on the allocator to give it
            // to another test. The descriptor write must reach the new heap.
            assert_eq!(create(desc, placement, &mut h), S_OK);
            create_srv(std::ptr::null(), std::ptr::null(), std::ptr::null(), address);
            let reused = heap(h);
            let queued = reused.pending.lock().unwrap().as_slice() == [0];
            release(h);
            assert!(queued, "the descriptor write reached the heap at the reused address");
        }
    }

    #[test]
    fn placed_views_ignore_resource_desc_padding() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let null = std::ptr::null();
        let expected = [3, 0, 0, 0, 8, 0, 8, 0x1_0001, 28, 1, 0, 0, 0, 0];
        for (unordered, create) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _)),
            (true, create_placed_uav),
        ] {
            create(null, &expected, &view_desc, handle);
            let first = slot;
            let mut padded = expected;
            padded[1] = 0xaaaa_aaaa;
            padded[13] = 0xbbbb_bbbb;
            create(null, &padded, &view_desc, handle);
            assert_eq!(slot, first, "padding words 1 and 13 must deduplicate");
            assert_eq!(
                view(handle).as_deref(),
                Some(&View::Placed(unordered, expected, view_desc))
            );
            let mut other = expected;
            other[12] = 4; // Flags
            create(null, &other, &view_desc, handle);
            assert_ne!(slot, first, "non-padding Flags word must still differentiate");
        }
    }

    #[test]
    fn views_ignore_unused_srv_and_uav_words() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];

        // Every known SRV dimension (1..=11): word 3 and words[4+used..10] are zeroed.
        let srv_used: [(u32, usize); 11] = [
            (1, 5),
            (2, 3),
            (3, 5),
            (4, 4),
            (5, 6),
            (6, 0),
            (7, 2),
            (8, 3),
            (9, 3),
            (10, 5),
            (11, 2),
        ];
        for (dim, used) in srv_used {
            let mut clean = [0u32; 16];
            clean[0] = 28;
            clean[1] = dim;
            clean[2] = 0x1688;
            for k in 0..used {
                clean[4 + k] = 10 + k as u32;
            }
            clean[10] = 0x1000 + dim;
            clean[11] = 0x6;
            let mut noisy = clean;
            noisy[3] = 0xdead_beef;
            for w in &mut noisy[4 + used..10] {
                *w = 0xfeed_face;
            }

            create_placed_srv(null, &resource, &clean, handle);
            let first = slot;
            create_placed_srv(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "placed SRV dim {dim} unused words");
            assert_eq!(
                view(handle).as_deref(),
                Some(&View::Placed(false, resource, clean))
            );

            let clean10: [u32; 10] = clean[..10].try_into().unwrap();
            let noisy10: [u32; 10] = noisy[..10].try_into().unwrap();
            create_srv(null, null, &clean10, handle);
            let first_srv = slot;
            create_srv(null, null, &noisy10, handle);
            assert_eq!(slot, first_srv, "resource SRV dim {dim} unused words");
            assert_eq!(view(handle).as_deref(), Some(&View::Shader(0, Some(clean10))));

            if used > 0 {
                let mut diff = clean10;
                diff[4 + used - 1] += 1;
                create_srv(null, null, &diff, handle);
                assert_ne!(slot, first_srv, "SRV dim {dim} last used word must count");
            }
        }

        // Every known UAV dimension (1..=8): words[2+used..10] are zeroed.
        let uav_used: [(u32, usize); 8] = [
            (1, 7),
            (2, 1),
            (3, 3),
            (4, 2),
            (5, 4),
            (6, 0),
            (7, 2),
            (8, 3),
        ];
        for (dim, used) in uav_used {
            let mut clean = [0u32; 16];
            clean[0] = 28;
            clean[1] = dim;
            for k in 0..used {
                clean[2 + k] = 20 + k as u32;
            }
            clean[10] = 0x2000 + dim;
            clean[11] = 0x6;
            let mut noisy = clean;
            for w in &mut noisy[2 + used..10] {
                *w = 0xbadc_0ffe;
            }

            create_placed_uav(null, &resource, &clean, handle);
            let first = slot;
            create_placed_uav(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "placed UAV dim {dim} unused words");
            assert_eq!(
                view(handle).as_deref(),
                Some(&View::Placed(true, resource, clean))
            );

            let clean10: [u32; 10] = clean[..10].try_into().unwrap();
            let noisy10: [u32; 10] = noisy[..10].try_into().unwrap();
            create_uav(null, null, null, &clean10, handle);
            let first_uav = slot;
            create_uav(null, null, null, &noisy10, handle);
            assert_eq!(slot, first_uav, "resource UAV dim {dim} unused words");
            assert_eq!(
                view(handle).as_deref(),
                Some(&View::Unordered(0, 0, Some(clean10)))
            );

            if used > 0 {
                let mut diff = clean10;
                diff[2 + used - 1] += 1;
                create_uav(null, null, null, &diff, handle);
                assert_ne!(slot, first_uav, "UAV dim {dim} last used word must count");
            }
        }

        // Dimension 0 and unknown dimensions preserve every word untouched.
        for (unordered, dim) in [(false, 0u32), (false, 99), (true, 0), (true, 99)] {
            let raw = [28, dim, 0x1688, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77];
            let mut out = raw;
            sanitize_view_words(&mut out, unordered);
            assert_eq!(out, raw, "unknown/zero dim {dim} (uav={unordered}) preserved");
        }
    }

    /// Views without a resource object are never freed, however many are
    /// made after them: a slot written once still names its view (the
    /// world's tables went null once #414's cap of them was reached).
    #[test]
    fn ownerless_entries_are_kept() {
        let mut views = Views::default();
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let live_counts = |v: &Views| {
            let count = |f: fn(&View) -> bool| v.index.keys().filter(|k| f(k)).count() as u64;
            [
                count(|k| matches!(k, View::Constant(..))),
                count(|k| matches!(k, View::Placed(..))),
            ]
        };
        let named = |views: &Views, (i, generation): (u32, u32), view: &View| {
            views
                .list
                .get(i as usize)
                .is_some_and(|(v, g)| *g == generation && v == view)
        };
        let first = views.entry_kept(placed(0));
        let constant = views.entry_kept(View::Constant(0x5678, 256));
        for n in 1..5000u32 {
            views.entry_kept(placed(n));
            views.entry_kept(View::Constant(0x1_0000 + 256 * u64::from(n), 256));
        }
        assert!(named(&views, first, &placed(0)), "the first placed view");
        assert!(
            named(&views, constant, &View::Constant(0x5678, 256)),
            "the first constant view"
        );
        // Recording it again finds the same entry.
        assert_eq!(views.entry_kept(placed(0)), first);
        assert_eq!(views.index.len(), 2 * 5000);
        assert_eq!(views.address_entries, [5000, 5000]);
        assert_eq!(views.address_entries, live_counts(&views));
        let _ = views_kept();
    }

    /// `VICTORY_VIEW_INDEX_RECENT`: past the bound the oldest views without
    /// a resource object leave the index, never the table. A descriptor
    /// recorded for one still names it (same index and generation), the
    /// same view made again gets an entry of its own, views of resources
    /// stay findable, and the list crosses chunk boundaries unmoved.
    #[test]
    fn a_bounded_index_forgets_old_ownerless_views_but_keeps_their_entries() {
        let mut views = Views::default();
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let named = |views: &Views, (i, generation): (u32, u32), view: &View| {
            views
                .list
                .get(i as usize)
                .is_some_and(|(v, g)| *g == generation && v == view)
        };
        let resource = View::Shader(0x1234, None);
        let shader = views.entry_kept_with(resource.clone(), 4);
        let first = views.entry_kept_with(placed(0), 4);
        let entry_at = |views: &Views, i: u32| std::ptr::from_ref(&views.list[i as usize]) as usize;
        let first_at = entry_at(&views, first.0);
        let n = (CHUNK + 10) as u32;
        for k in 1..n {
            views.entry_kept_with(placed(k), 4);
        }
        // Four views without a resource object stay findable, and the view
        // of a resource.
        assert_eq!(views.index.len(), 4 + 1);
        assert_eq!(views.unindexed, u64::from(n) - 4);
        assert_eq!(views.recent.len(), 4);
        // The oldest entry still reads back, where it always was.
        assert!(named(&views, first, &placed(0)), "the first placed view");
        assert_eq!(entry_at(&views, first.0), first_at, "entries never move");
        assert!(views.list.len() > CHUNK, "past one chunk");
        // Made again it is a new entry; the old one still names it too.
        let again = views.entry_kept_with(placed(0), 4);
        assert_ne!(again.0, first.0);
        assert!(named(&views, first, &placed(0)) && named(&views, again, &placed(0)));
        // The newest are found again without a new entry.
        let len = views.list.len();
        assert_eq!(views.entry_kept_with(placed(n - 1), 4).0 as usize, len - 2);
        assert_eq!(views.list.len(), len);
        // The resource's view is never taken out.
        assert_eq!(views.entry_kept_with(resource, 4), shader);
        // Unbounded (0) keeps every view findable, as before.
        let mut all = Views::default();
        for k in 0..100 {
            all.entry_kept_with(placed(k), 0);
        }
        assert_eq!(all.index.len(), 100);
        assert_eq!(all.unindexed, 0);
        assert!(all.recent.is_empty());
        let _ = views_unindexed();
    }

    #[test]
    fn rtv_and_dsv_records_ignore_unused_union_words() {
        let mut slot = [0u64; 16];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();

        // RTV dims 1..=8: union starts at word 2.
        for (dim, used) in [
            (1u32, 3usize),
            (2, 1),
            (3, 3),
            (4, 2),
            (5, 4),
            (6, 0),
            (7, 2),
            (8, 3),
        ] {
            let mut clean = [28, dim, 0, 0, 0, 0];
            for k in 0..used {
                clean[2 + k] = 1 + k as u32;
            }
            let mut noisy = clean;
            for w in &mut noisy[2 + used..6] {
                *w = 0xdead_beef;
            }
            create_rtv(null, null, &clean, handle);
            let k_clean = rtv_record(handle).unwrap().key();
            create_rtv(null, null, &noisy, handle);
            let k_noisy = rtv_record(handle).unwrap().key();
            assert_eq!(k_noisy, k_clean, "RTV dim {dim} unused tail");
            if used > 0 {
                let mut diff = clean;
                diff[2 + used - 1] += 1;
                create_rtv(null, null, &diff, handle);
                assert_ne!(rtv_record(handle).unwrap().key(), k_clean, "RTV dim {dim} used word");
            }
        }

        // DSV dims 1..=6: Flags at word 2, union starts at word 3.
        for (dim, used) in [(1u32, 1usize), (2, 3), (3, 1), (4, 3), (5, 0), (6, 2)] {
            let mut clean = [40, dim, 1, 0, 0, 0];
            for k in 0..used {
                clean[3 + k] = 5 + k as u32;
            }
            let mut noisy = clean;
            for w in &mut noisy[3 + used..6] {
                *w = 0xfeed_face;
            }
            create_dsv(null, null, &clean, handle);
            let k_clean = dsv_record(handle).unwrap().key();
            create_dsv(null, null, &noisy, handle);
            let k_noisy = dsv_record(handle).unwrap().key();
            assert_eq!(k_noisy, k_clean, "DSV dim {dim} unused tail");
            if used > 0 {
                let mut diff = clean;
                diff[3 + used - 1] += 1;
                create_dsv(null, null, &diff, handle);
                assert_ne!(dsv_record(handle).unwrap().key(), k_clean, "DSV dim {dim} used word");
            }
            // DSV Flags (word 2) must always be preserved.
            let mut flags_diff = clean;
            flags_diff[2] ^= 2;
            create_dsv(null, null, &flags_diff, handle);
            assert_ne!(dsv_record(handle).unwrap().key(), k_clean, "DSV dim {dim} Flags");
        }

        // Unknown / zero dimensions keep every word; null desc records zeroed words.
        for (depth, dim) in [(false, 0u32), (false, 99), (true, 0), (true, 99)] {
            let raw = [28, dim, 1, 2, 3, 4];
            let mut out = raw;
            sanitize_target_words(&mut out, depth);
            assert_eq!(out, raw);
        }
        create_rtv(null, null, std::ptr::null(), handle);
        assert_eq!(rtv_record(handle).unwrap().key(), (0, [0; 7]));
        create_dsv(null, null, std::ptr::null(), handle);
        assert_eq!(dsv_record(handle).unwrap().key(), (0, [0; 7]));
    }
}
