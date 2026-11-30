//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: read-only
//! guards and the runtime's reports), all of it where the memory is not the
//! runtime's. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! The ranges brought up to date are those draws are known to read (vertex
//! and index buffer views, constant buffers in tables, root descriptors,
//! buffer views in tables) and, for shaders that index the heap
//! themselves, every buffer range the heap's views reach
//! (`crate::bindless`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

mod snapshot;
use snapshot::Snapshot;

fn merge_writeback(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    let n = title.len().min(host.len()).min(old.len());
    let mut changed = 0u8;
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, which is within all three slices.
        let (h, o, t) = unsafe {
            (
                host.as_ptr().add(i).cast::<u64>().read_unaligned(),
                old.as_ptr().add(i).cast::<u64>().read_unaligned(),
                title.as_ptr().add(i).cast::<u64>().read_unaligned(),
            )
        };
        if h == o {
            if h != t {
                // SAFETY: `i + 8 <= n`.
                unsafe { host.as_mut_ptr().add(i).cast::<u64>().write_unaligned(t) };
            }
        } else {
            for k in i..i + 8 {
                let mask = 0u8.wrapping_sub(u8::from(host[k] != old[k]));
                let delta = (title[k] ^ host[k]) & mask;
                title[k] ^= delta;
                host[k] = title[k];
                changed |= delta;
            }
        }
        i += 8;
    }
    for k in i..n {
        let mask = 0u8.wrapping_sub(u8::from(host[k] != old[k]));
        let delta = (title[k] ^ host[k]) & mask;
        title[k] ^= delta;
        host[k] = title[k];
        changed |= delta;
    }
    changed != 0
}

/// The runs of 4-byte words (offsets, cut to the length) where `new` differs
/// from `was`: what a write-back must write, and nothing else.
///
/// Title threads keep running while we copy back: writing a whole merged
/// piece puts back, over any title store made since we read the piece, the
/// bytes we read (an object header the title wrote came out zero or as the
/// floats of the memory's previous object, and its GC fell on it). Only the
/// words the merge changed are written; a title store into one of those is
/// a write to the same word as a shader, as on the console.
fn changed_runs(new: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    const WORD: usize = 4;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, (a, b)) in new.chunks(WORD).zip(was.chunks(WORD)).enumerate() {
        if a != b {
            let (from, to) = (i * WORD, (i * WORD + a.len()).min(new.len()));
            match runs.last_mut() {
                Some((_, end)) if *end == from => *end = to,
                _ => runs.push((from, to)),
            }
        }
    }
    runs
}

/// Writes the runs (offsets into `src`) to title memory at `dst`, marking
/// them ours. Returns the bytes written. Through the runtime's own views of
/// the pages where it has them and `VICTORY_PROTECT_OWN` is on
/// ([`crate::watch::write_own`]): no protection call.
#[track_caller]
fn write_runs(dst: usize, src: &[u8], runs: &[(usize, usize)]) -> usize {
    let absolute: Vec<(usize, usize)> = runs.iter().map(|&(a, b)| (dst + a, dst + b)).collect();
    if crate::watch::write_own(&absolute, |at| src[at - dst..].as_ptr()) {
        return runs.iter().map(|&(a, b)| b - a).sum();
    }
    let mut written = 0;
    let _writing = crate::watch::writing_runs(dst, runs);
    for &(from, to) in runs {
        crate::host::write_mapped((dst + from) as *mut u8, src[from..].as_ptr(), to - from);
        written += to - from;
    }
    written
}

#[test]
fn changed_runs_cover_only_changed_words() {
    let was = vec![0u8; 40];
    let mut new = was.clone();
    new[1] = 1; // word 0
    new[5] = 1; // word 1, joins word 0
    new[16] = 1; // word 4
    new[39] = 1; // last word
    assert_eq!(changed_runs(&new, &was), vec![(0, 8), (16, 20), (36, 40)]);
    assert_eq!(changed_runs(&new[..38], &was[..38]), vec![(0, 8), (16, 20)]);
    new[37] = 1;
    assert_eq!(changed_runs(&new[..38], &was[..38]), vec![(0, 8), (16, 20), (36, 38)]);
    assert!(changed_runs(&was, &was).is_empty());
}

#[test]
fn writeback_merge_matches_bytewise_oracle() {
    for len in [0, 1, 63, 64, 65, 193, 65_536] {
        let old = vec![0x11; len];
        for stride in [1, 5, 67, len + 1] {
            let mut title = old.clone();
            let mut host = old.clone();
            for index in (0..len).step_by(3) {
                title[index] = 0x22;
            }
            for index in (0..len).step_by(stride) {
                host[index] = if index % 2 == 0 { 0x22 } else { 0x33 };
            }
            let expected: Vec<_> = host
                .iter()
                .zip(&old)
                .zip(&title)
                .map(|((&gpu, &previous), &cpu)| if gpu == previous { cpu } else { gpu })
                .collect();
            let changed = expected != title;
            assert_eq!(merge_writeback(&mut title, &mut host, &old), changed);
            assert_eq!(title, expected);
            assert_eq!(host, expected);
        }
    }
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// The pages changed since the copy took them (none: the memory is not
    /// the runtime's, copied whole each time).
    tracked: Option<crate::watch::Tracked>,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<std::collections::HashSet<(usize, usize)>>,
    /// The copy's bytes before the submission ran where its shaders write:
    /// what the GPU wrote differs. Overlapping declarations share their captured bytes.
    before: Mutex<Snapshot>,
    /// Its first bit in the buffer views' written-pages bitmap, one per
    /// 64 KiB title page it touches (tracked memory only): writes through
    /// views of it are marked there ([`Shadow::mark_entry`]).
    marks: Option<u32>,
    /// Widened three-channel views reading this copy, refreshed when their
    /// source bytes change. The fourth component is part of the key: float
    /// views need the bits of 1.0, integer views need the integer 1.
    widened: Mutex<WidenedViews>,
    /// Serializes source mutations with widened-cache construction and refresh.
    ///
    /// Lock order, outermost first: `widened_source`, then `before` and
    /// `pending`, then `widened`. `Shadow::widened` holds `widened_source`
    /// across `upload_buffer`, which takes no lock of ours (a plain D3D12
    /// resource creation), and takes `widened` only for short lookups
    /// inside it. Every path that writes the copy's bytes (`update`,
    /// `copy_back_or_not`, `copy_back_marked`, `copy_back_page`) takes
    /// `widened_source` first and then calls `refresh_widened`, which takes
    /// only `widened`; none of them calls another that takes it again, as
    /// the mutex is not reentrant.
    widened_source: Mutex<()>,
    has_widened: AtomicBool,
    /// Where it starts in `buffer` (0 but for copies sharing a buffer), and
    /// the run of the shared buffer it holds ([`Arena`]), given back when it
    /// goes.
    base: u64,
    slice: Option<Slice>,
    /// True when the title's virtual range `[start, start + len)` is
    /// `mach_vm_remap`-aliased onto `buffer`'s physical pages (zero-copy).
    aliased: bool,
    /// The last presented frame a view or a list asked for it
    /// ([`Shadow::touch`]), for [`release_idle`].
    used: AtomicU64,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not looked up yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// Whether it holds what shaders wrote and title memory does not
    /// ([`Shadow::keeps_gpu_writes`]): never given up while idle then.
    gpu_only: AtomicBool,
    // The title address is a placeholder and may have unmapped tiles.
    #[cfg(feature = "diagnostics")]
    sparse: bool,
}

/// A 16-byte-element host copy of a three-channel 32-bit buffer view. D3DMetal
/// reads R32G32B32 typed SRVs as R32G32; an R32G32B32A32 view over this copy
/// keeps the title's 12-byte stride and supplies `w` in the source format.
pub(crate) struct Widened {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) w: u32,
    source: Arc<Shadow>,
}

// SAFETY: the resource is free-threaded; `data` is a persistent mapping
// written only by the submitting thread.
unsafe impl Send for Widened {}
// SAFETY: as above.
unsafe impl Sync for Widened {}

/// Widened views by source range and fourth-component bits.
type WidenedViews = Vec<(u64, u64, u32, std::sync::Weak<Widened>)>;

/// Widened views by title range, including views whose exact shadow differs
/// from the parent shadow a raw UAV writes.
static WIDENED_RANGES: Mutex<Vec<(u64, u64, std::sync::Weak<Widened>)>> = Mutex::new(Vec::new());
/// Whether any widened view has been made. Writes are retained from the start
/// of a list, so the first view made after a write can still consume them.
pub(crate) static WIDENED_ANY: AtomicBool = AtomicBool::new(false);

fn live_widened() -> Vec<Arc<Widened>> {
    let mut ranges = WIDENED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if ranges.len().is_power_of_two() {
        ranges.retain(|(_, _, view)| view.strong_count() > 0);
    }
    ranges.iter().filter_map(|(_, _, view)| view.upgrade()).collect()
}

/// Every live widened view, for lists tracking which ones caught up with writes.
pub(crate) fn widened_all() -> Vec<Arc<Widened>> {
    live_widened()
}

/// Live widened views overlapping a title-memory range, across shadows.
pub(crate) fn widened_in(from: usize, to: usize) -> Vec<Arc<Widened>> {
    if from >= to {
        return Vec::new();
    }
    live_widened()
        .into_iter()
        .filter(|view| {
            let end = view.start.saturating_add(view.len);
            view.start < to as u64 && (from as u64) < end
        })
        .collect()
}

#[cfg(test)]
type WidenedPause = (Arc<std::sync::Barrier>, Arc<std::sync::Barrier>);
#[cfg(test)]
static WIDENED_AFTER_REFRESH: Mutex<Vec<(u64, WidenedPause)>> = Mutex::new(Vec::new());

impl Widened {
    /// The normal shadow this cache was expanded from.
    pub(crate) fn source(&self) -> Arc<Shadow> {
        self.source.clone()
    }

    /// The whole elements of this view touched by `[from, to)`, as indices
    /// into the widened buffer. Raw UAV writes can touch part of an element.
    pub(crate) fn overlap(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let start = self.start as usize;
        let end = start.saturating_add(self.len as usize);
        let from = from.max(start);
        let to = to.min(end);
        (from < to).then(|| ((from - start) / 12, (to - start).div_ceil(12)))
    }

    fn refresh(&self, shadow: &Shadow, from: usize, to: usize) {
        let start = self.start as usize;
        let end = start + self.len as usize;
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        let first = (from - start) / 12;
        let last = (to - start).div_ceil(12);
        // SAFETY: the source range is inside the shadow and the destination
        // has one 16-byte element for each 12 source bytes.
        unsafe {
            let source = shadow.data.wrapping_add(start - shadow.start as usize);
            #[cfg(feature = "diagnostics")]
            if shadow.sparse {
                // CPU views of sparse tiles can contain holes. Copy a chunk
                // at a time through the mapped-page reader before widening.
                let mut bytes = vec![0; PAGE / 12 * 12];
                for begin in (first..last).step_by(bytes.len() / 12) {
                    let count = (last - begin).min(bytes.len() / 12);
                    crate::host::copy_mapped(
                        bytes.as_mut_ptr(), source.wrapping_add(begin * 12), count * 12, false,
                    );
                    for (i, record) in bytes[..count * 12].as_chunks::<12>().0.iter().enumerate() {
                        let to = self.data.add((begin + i) * 16);
                        std::ptr::copy_nonoverlapping(record.as_ptr(), to, 12);
                        to.add(12).cast::<u32>().write_volatile(self.w);
                    }
                }
                return;
            }
            for i in first..last {
                let at = source.add(i * 12);
                let to = self.data.add(i * 16);
                std::ptr::copy_nonoverlapping(at, to, 12);
                to.add(12).cast::<u32>().write_volatile(self.w);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn read_host(&self, n: usize) -> Vec<u32> {
        assert!(4 * n <= (self.len / 12 * 16) as usize);
        // SAFETY: inside the mapped widened buffer; the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.cast::<u32>(), n).to_vec() }
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<crate::recent::Pool> = Mutex::new(crate::recent::Pool::new());

/// Prefer a warm buffer that leaves room to grow, then any that fits. The
/// pool is already sorted by capacity, and holds only emptied snapshots.
fn pooled(required: usize, preferred: usize) -> Option<Vec<u8>> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.take(preferred).or_else(|| pool.take(required))
}

/// Returns a snapshot buffer to the pool, which keeps the largest up to
/// [`POOL_BYTES`] in all: a world submission snapshots several copies, and
/// fresh buffers cost a page fault per 4 KiB touched (millions per frame).
/// What no snapshot used for a while goes at the present ([`trim_pool`]).
fn give_back(v: Vec<u8>) {
    let now = std::time::Instant::now();
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.give(v, now, POOL_BYTES);
}

/// At each present: frees the largest pooled buffer no snapshot took lately
/// (the peak of a heavy frame, which `pooled` never picks again once lighter
/// frames fit smaller ones), outside the pool's lock.
pub(crate) fn trim_pool() {
    let now = std::time::Instant::now();
    let freed = POOL.lock().unwrap_or_else(|e| e.into_inner()).trim(now);
    drop(freed);
}

/// Snapshot memory kept for reuse at most.
const POOL_BYTES: usize = 512 << 20;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console; results the CPU reads go to cacheable memory). After foxhound
/// 50c15a1.
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, at.saturating_add(len) as u64));
}

/// The title lets go of `[at, at + len)` (`len` 0: of the allocation at
/// `at`), or unmaps it: write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    if all.is_empty() {
        return;
    }
    all.retain(|&(from, to)| if len == 0 { from != at } else { to <= at || from >= end });
}

/// Whether all of `[start, start + len)` lies in one region of
/// write-combined title memory (regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter().any(|&(from, to)| from <= start && start.saturating_add(len) <= to)
}

/// `VICTORY_WC_NO_BACK=1` (foxhound 50c15a1, off by default): what shaders
/// write in copies of write-combined title memory stays in the copy and is
/// not copied back into title memory (no snapshot, compare or copy-back of
/// those ranges). On an RTX 4070 SUPER seven of the eight largest compared
/// ranges of a gameplay frame lay in it, and leaving copies of 1 MiB or
/// more on the card took gameplay from 38.3 to 33.3 ms and cutscenes from
/// 47.3 to 36.3 ms (foxhound 2f81d0c, with `VICTORY_WC_NO_BACK_MIN_KB=1024`).
///
/// What it risks: the title's CPU reading what shaders wrote there reads
/// older bytes; a page the title writes is refreshed whole into the copy and
/// takes back what shaders wrote in it since; another host copy of the same
/// bytes (a texture placed there) does not see what shaders wrote.
fn wc_no_back() -> bool {
    #[cfg(test)]
    if WC_FOR_TESTS.with(std::cell::Cell::get).is_some() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// The smallest copy whose shader writes [`wc_no_back`] keeps, in bytes
/// (`VICTORY_WC_NO_BACK_MIN_KB`, unset or 0: every one). With every copy
/// kept a 4070 SUPER's cutscenes went near black (small results the title
/// reads back, such as exposure, came back stale); foxhound runs 1024.
fn wc_no_back_min() -> u64 {
    #[cfg(test)]
    if let Some(min) = WC_FOR_TESTS.with(std::cell::Cell::get) {
        return min;
    }
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1024)
    })
}

#[cfg(test)]
thread_local! {
    /// [`wc_no_back`] on, with this smallest copy in bytes, for the tests of
    /// one thread.
    static WC_FOR_TESTS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Bytes shaders were declared to write in copies [`wc_no_back`] keeps them
/// in, and those copies found write-combined, since the last frame line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);
pub(crate) static WC_COPIES: AtomicU64 = AtomicU64::new(0);
/// Pages shaders marked in such copies that stayed there
/// ([`copy_back_marks`]), since the last frame line.
pub(crate) static WC_MARKED: AtomicU64 = AtomicU64::new(0);

/// The frame line's part of [`wc_no_back`] (only with it on).
pub(crate) fn wc_line(frames: f64) {
    if !wc_no_back() {
        return;
    }
    let left = WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let copies = WC_COPIES.swap(0, Ordering::Relaxed);
    let marked = WC_MARKED.swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "write-combined title memory: {left:.1} MB/frame declared written by shaders left in its copies, \
         {marked:.0} pages/frame shaders marked there not copied back, \
         {copies} more copies found write-combined (VICTORY_WC_NO_BACK, at least {} KiB)",
        wc_no_back_min() >> 10
    );
}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// `n` dwords of the copy at title address `address` (tests).
    #[cfg(test)]
    pub(crate) fn read_host(&self, address: u64, n: usize) -> Vec<u32> {
        let at = (address - self.start) as usize;
        assert!(at + 4 * n <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<u32>(), n).to_vec() }
    }

    /// Writes `bytes` into the copy at title address `address`, as shaders
    /// do (tests).
    #[cfg(test)]
    pub(crate) fn write_host(&self, address: u64, bytes: &[u8]) {
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let at = (address - self.start) as usize;
        assert!(at + bytes.len() <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(at), bytes.len()) };
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(address as usize, address as usize + bytes.len());
        }
    }

    /// Up to 64 bytes of the copy at title address `address`, as floats, and
    /// which copy it is (diagnostics: what shaders see there).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len.min(64) as usize).min((self.len as usize).saturating_sub(at)) / 4;
        if self.sparse {
            let mut bytes = [0; 64];
            let here = self.data.wrapping_add(at);
            if !crate::host::read_into(here, &mut bytes[..n * 4]) {
                return format!("sparse buffer {:#x}+{:#x}, unmapped", self.start, self.len);
            }
            let floats: Vec<_> = bytes[..n * 4].as_chunks::<4>().0.iter()
                .map(|&word| f32::from_ne_bytes(word)).collect();
            return format!("sparse buffer {:#x}+{:#x} {floats:?}", self.start, self.len);
        }
        // SAFETY: inside the mapping (checked); a racing GPU write only makes
        // the logged value stale.
        let v = unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<f32>(), n) };
        format!("copy {:#x}+{:#x} {v:?}", self.start, self.len)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.base
    }

    /// Byte offset where this copy starts in `buffer` (0 unless sharing a
    /// buffer: `Arena` slices or `VICTORY_UNIFIED` views).
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// Where the title memory it copies starts, and its length.
    pub(crate) fn range(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// A widened copy of `len` bytes at `address` for a three-channel
    /// 32-bit typed SRV. The source stays in its normal 12-byte layout;
    /// this copy has 16-byte elements with the requested `w` bits.
    pub(crate) fn widened(
        self: &Arc<Self>,
        address: u64,
        len: u64,
        w: u32,
    ) -> Option<Arc<Widened>> {
        if len == 0 || !len.is_multiple_of(12) {
            return None;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let found = || {
            self.widened
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|&&(start, size, fourth, _)| {
                    start == address && size == len && fourth == w
                })
                .and_then(|(_, _, _, view)| view.upgrade())
        };
        if let Some(view) = found() {
            return Some(view);
        }
        let count = len / 12;
        let (buffer, data) = host()?.shared_buffer(count * 16)?;
        let widened = Arc::new(Widened {
            buffer,
            data,
            start: address,
            len,
            w,
            source: self.clone(),
        });
        widened.refresh(self, address as usize, (address + len) as usize);
        #[cfg(test)]
        if let Some((ready, resume)) = WIDENED_AFTER_REFRESH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(start, _)| *start == self.start)
            .map(|(_, barriers)| barriers.clone())
        {
            ready.wait();
            resume.wait();
        }
        let mut views = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread may have made the same view while this one was
        // being allocated.
        if let Some(view) = views
            .iter()
            .find(|&&(start, size, fourth, _)| {
                start == address && size == len && fourth == w
            })
            .and_then(|(_, _, _, view)| view.upgrade())
        {
            return Some(view);
        }
        if views.len().is_power_of_two() {
            views.retain(|(_, _, _, view)| view.strong_count() > 0);
        }
        views.push((address, len, w, Arc::downgrade(&widened)));
        drop(views);
        let mut ranges = WIDENED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if ranges.len().is_power_of_two() {
            ranges.retain(|(_, _, view)| view.strong_count() > 0);
        }
        ranges.push((address, len, Arc::downgrade(&widened)));
        // mac: one line when the run's first widened view is made (do world
        // runs have any: `VICTORY_WIDENED_IN_PLACE` saves only then).
        if !WIDENED_ANY.swap(true, Ordering::AcqRel) {
            tracing::info!(address = format_args!("{address:#x}"), len, "the first widened RGB32 view is made");
        }
        self.has_widened.store(true, Ordering::Release);
        Some(widened)
    }

    fn refresh_widened(&self, from: usize, to: usize) {
        let views: Vec<_> = self
            .widened
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|(_, _, _, view)| view.upgrade())
            .collect();
        for view in views {
            view.refresh(self, from, to);
        }
    }

    /// After a submission whose shaders wrote title memory at addresses they
    /// computed (`crate::memory`), somewhere in the 64 KiB page at `page`:
    /// the bytes of the page (cut to the copy) that differ from title memory
    /// go back into it, when the title has not written the page since the
    /// copy took it (then title memory is the copy as it was before the
    /// submission, and what differs is what the GPU wrote). Returns the
    /// bytes written; a page the title wrote meanwhile keeps the title's
    /// bytes (logged once).
    // shortcut: a page the copy holds only in part (at its ends) has no
    // "copied" mark and is compared without the title-write check.
    pub(crate) fn copy_back_page(&self, page: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (page.max(start), (page + PAGE).min(end));
        if from >= to {
            return 0;
        }
        if self.aliased {
            if self.has_widened.load(Ordering::Acquire) {
                let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                self.refresh_widened(from, to);
            }
            crate::watch::notify_written(from, to - from);
            return 0;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        // The normal shadow holds the GPU's bytes even when title memory
        // already matches or cannot be written; widened views still need them.
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        // A page taken while it rests is changed with nothing to say the
        // title wrote it: what the copy held of it tells the shaders' bytes.
        let rested = self.tracked.as_ref().and_then(|t| t.rest_saved(page / PAGE));
        // Held only in part (`VICTORY_MEM_SUBPAGE`): as a changed page (the
        // copy's other bytes are older than the title's), the title's bytes
        // kept; it counts as changed again.
        if let Some(t) = &self.tracked
            && rested.is_none()
            && t.release_part(page / PAGE)
        {
            return 0;
        }
        if let Some(t) = &self.tracked
            && rested.is_none()
            && t.changed(page / PAGE)
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    page = format_args!("{page:#x}"),
                    "the title and translated shaders both wrote a page of title memory in one submission: the title's bytes kept (logged once)"
                )
            });
            return 0;
        }
        let n = to - from;
        // SAFETY: inside the mapping; only the submitting thread writes it.
        let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), n) };
        let mut title = vec![0u8; n];
        if !crate::host::read_into(from as *const u8, &mut title) {
            return 0;
        }
        let read = title.clone();
        let differs = match &rested {
            None => title != *host,
            // The title's bytes with the shaders' put in, in the copy too.
            Some(before) => merge_writeback(&mut title, host, &before[from - page..to - page]),
        };
        if rested.is_some() && self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        let written = if differs { write_runs(from, host, &changed_runs(host, &read)) } else { 0 };
        // Our write is not the title's: the copy holds the page as it is.
        if let Some(t) = &self.tracked
            && (differs || rested.is_some())
        {
            t.taken(&[page / PAGE]);
            t.refreshed(from, host);
        }
        written
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        crate::drawcost::add(crate::drawcost::K::RefreshCalls, 1);
        let _timed = crate::drawcost::span(crate::drawcost::K::RefreshTicks);
        self.touch();
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// A view or a list asks for the copy in this frame. The refresh of
    /// every copy a page table names does not count: it would keep them all.
    fn touch(&self) {
        let frame = crate::queue::presented();
        if self.used.load(Ordering::Relaxed) != frame {
            self.used.store(frame, Ordering::Relaxed);
        }
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Arc<Shadow> {
        Shadow::new_at(buffer, data, gpu, start, len, None)
    }

    /// [`Shadow::new_at`] of an exact copy cut from `from`: its write
    /// tracking takes `from`'s pages ([`crate::watch::track_copy_within`])
    /// when `from` is tracked.
    fn new_cut(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        slice: Slice,
        from: Option<&Arc<Shadow>>,
    ) -> Arc<Shadow> {
        match from.and_then(|f| f.tracked.as_ref()) {
            Some(parent) => {
                crate::drawcost::add(crate::drawcost::K::ExactPagesFromCopy, 1);
                let tracking = crate::drawcost::exact::span(crate::drawcost::K::ExactTrackTicks);
                let tracked = crate::watch::track_copy_within(parent, start as usize, len as usize, exact_batch());
                drop(tracking);
                Shadow::with_tracking(buffer, data, gpu, start, len, Some(slice), tracked)
            }
            None => Shadow::new_at(buffer, data, gpu, start, len, Some(slice)),
        }
    }

    /// [`Shadow::new`] of a copy in a run of a shared buffer (`data` and
    /// `gpu` are the run's).
    fn new_at(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64, slice: Option<Slice>) -> Arc<Shadow> {
        use crate::drawcost::{K, exact};
        // Timed only while an exact copy is made (`exactcost`).
        let tracking = exact::span(K::ExactTrackTicks);
        let tracked = crate::watch::track_copy(start as usize, len as usize, true);
        drop(tracking);
        Shadow::with_tracking(buffer, data, gpu, start, len, slice, tracked)
    }

    /// The copy of [`Shadow::new_at`] with its write tracking made.
    fn with_tracking(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        slice: Option<Slice>,
        tracked: Option<crate::watch::Tracked>,
    ) -> Arc<Shadow> {
        use crate::drawcost::{K, exact};
        let marking = exact::span(K::ExactMarksTicks);
        let marks = tracked.as_ref().and_then(|_| marks().take(pages(start, len)));
        drop(marking);
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: slice.map_or(0, |s| s.offset),
            slice,
            aliased: false,
            used: AtomicU64::new(crate::queue::presented()),
            wc: AtomicU8::new(0),
            gpu_only: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            sparse: false,
        });
        if let Some(base) = marks {
            let _marking = exact::span(K::ExactMarksTicks);
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// A zero-copy shadow whose title range `[start, start + len)` shares
    /// physical pages with `buffer` (`mach_vm_remap`).
    pub(crate) fn new_aliased(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
    ) -> Arc<Shadow> {
        Shadow::new_aliased_at(buffer, data, gpu, start, len, 0)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn new_sparse(buffer: ID3D12Resource, gpu: u64, start: u64, len: u64) -> Arc<Self> {
        Self::new_alias(buffer, start as *mut u8, gpu, start, len, 0, true)
    }

    /// [`Shadow::new_aliased`] of a range shown from byte `base` of
    /// `buffer` on (`data` and `gpu` are that byte's): a view of physical
    /// pages that starts inside its section (`VICTORY_UNIFIED`).
    pub(crate) fn new_aliased_at(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        base: u64,
    ) -> Arc<Shadow> {
        Self::new_alias(buffer, data, gpu, start, len, base, false)
    }

    fn new_alias(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        base: u64,
        _sparse: bool,
    ) -> Arc<Self> {
        let marks = marks().take(pages(start, len));
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base,
            slice: None,
            aliased: true,
            used: AtomicU64::new(crate::queue::presented()),
            wc: AtomicU8::new(0),
            gpu_only: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            sparse: _sparse,
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    #[cfg(test)]
    pub(crate) fn is_aliased(&self) -> bool {
        self.aliased
    }

    /// The view-mark entry (`victory_shader::emit`, "Write marks") of a
    /// view of this copy whose first byte is at title address `start`: the
    /// bit of that byte's page and its offset in the page. None where
    /// writes through it are not marked (memory not tracked, or no bits
    /// left): such views declare what they write ([`Shadow::gpu_writes`]).
    pub(crate) fn mark_entry(&self, start: u64) -> Option<(u32, u32)> {
        let base = self.marks?;
        let page = (start >> 16).checked_sub(self.start >> 16)?;
        Some((base + u32::try_from(page).ok()?, (start & 0xFFFF) as u32))
    }

    /// Whether writes through views of this copy are marked.
    pub(crate) fn marked(&self) -> bool {
        self.marks.is_some()
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    ///
    /// `marked`: the shaders mark the pages they write through this copy's
    /// views (`victory_shader::emit`, "Write marks"): no snapshot then, only
    /// the pages they marked are compared ([`Shadow::copy_back_marked`]).
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64, marked: bool) {
        let len = len.min(self.left(address));
        if self.keeps_gpu_writes() {
            // Write-combined title memory (`VICTORY_WC_NO_BACK`): what shaders
            // write stays in the copy.
            self.gpu_only.store(true, Ordering::Relaxed);
            WC_LEFT.fetch_add(len, Ordering::Relaxed);
        } else {
            list.defer_gpu_write(self, address as usize, len as usize, marked && self.marked());
        }
        list.mark_widened_write(self, address as usize, len as usize);
    }

    /// Whether what shaders write in this copy stays there and is never
    /// copied back into title memory ([`wc_no_back`]): a copy of at least
    /// [`wc_no_back_min`] bytes of write-combined title memory whose pages
    /// are tracked. A copy refreshed whole would take the title's older
    /// bytes over the shaders' at its next refresh; one sharing the title's
    /// pages (`aliased`) has nothing to copy back.
    fn keeps_gpu_writes(&self) -> bool {
        wc_no_back()
            && !self.aliased
            && self.tracked.is_some()
            && self.len >= wc_no_back_min()
            && self.write_combined()
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); looked up once.
    fn write_combined(&self) -> bool {
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    WC_COPIES.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// per copy and submission, segments covering the ranges the submission
    /// declares (the world declares overlapping views of its 174 MB heap
    /// dozens of times; one segment over all of them copied most of the
    /// heap), in reused memory (fresh snapshots cost ~2.3 million page
    /// faults per world frame).
    ///
    /// With `marked`, nothing is kept: the pages are armed instead, so that
    /// a title write there before the copy-back keeps the page's bytes from
    /// before it ([`crate::watch::Tracked::arm`]).
    pub(crate) fn writing(&self, address: usize, len: usize, marked: bool) {
        if self.aliased {
            return;
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((address, address + len));
        if marked && let Some(t) = &self.tracked {
            t.arm(address, address + len);
            return;
        }
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::SnapshotUs);
        // SAFETY: inside the mapping.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(from), to - from) };
        let copied = before.capture(from, host);
        #[cfg(feature = "diagnostics")]
        if copied != 0 {
            crate::copystat::add(crate::copystat::C::SnapshotBytes, copied as u64);
            crate::copystat::snapshot(self.start, self.len, copied as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = copied;
    }

    /// `[address, address + len)` expanded outward to 64 KiB page
    /// boundaries and cut to the copy (`[start, start + len)`): whole pages
    /// so [`crate::watch::Tracked::take`] guards them for
    /// [`Shadow::copy_back_marked`].
    pub(crate) fn page_range(&self, address: u64, len: u64) -> (u64, u64) {
        let end = self.start.saturating_add(self.len);
        let from = address.clamp(self.start, end);
        let to = address.saturating_add(len).clamp(from, end);
        if from >= to {
            return (from, 0);
        }
        let page = PAGE as u64;
        let from = (from & !(page - 1)).max(self.start);
        let to = to.checked_next_multiple_of(page).unwrap_or(end).min(end);
        (from, to - from)
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written.
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_or_not(address, len, true)
    }

    /// After the submission ran: what its shaders wrote in the range stays
    /// in the copy and does not go into title memory (they computed it
    /// from memory with no copy, `crate::memory`).
    pub(crate) fn keep_writes(&self, address: usize, len: usize) {
        self.copy_back_or_not(address, len, false);
    }

    fn copy_back_or_not(&self, address: usize, len: usize, back: bool) -> usize {
        if self.aliased {
            let (from, to) = self.inside(address, len);
            if from < to {
                let start = self.start as usize;
                if self.has_widened.load(Ordering::Acquire) {
                    let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(start + from, start + to);
                }
                crate::watch::notify_written(start + from, to - from);
            }
            return 0;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        if back && from < to && snapshot.covers(from, to) {
            #[cfg(feature = "diagnostics")]
            let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::CompareUs);
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission, title memory read only where the GPU wrote.
            const PIECE: usize = 64 << 10;
            let mut title = vec![0u8; PIECE];
            let mut read = Vec::with_capacity(PIECE);
            let mut scratch = Vec::new();
            let mut synced = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let title = &mut title[..n];
                // A whole piece is compared once per submission, whichever
                // declared ranges overlap it: then what the GPU wrote there
                // went back.
                if n == PIECE && !snapshot.compared.insert(start + at) {
                    at += n;
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::CompareBytes, n as u64);
                if let Some(old) = snapshot.changed_piece(at, host, &mut scratch)
                    && crate::host::read_into((start + at) as *const u8, title)
                {
                    // Title memory with the GPU's bytes put in; the copy
                    // takes the title's bytes in turn. Only the words that
                    // changed go back (`changed_runs`).
                    read.clear();
                    read.extend_from_slice(title);
                    if merge_writeback(title, host, old) {
                        written += write_runs(start + at, title, &changed_runs(title, &read));
                    }
                    synced.push((start + at) / PAGE);
                    // The copy took the title's bytes: so did what it holds
                    // of a resting page.
                    if let Some(t) = &self.tracked {
                        t.refreshed(start + at, host);
                    }
                }
                if self.has_widened.load(Ordering::Acquire) {
                    self.refresh_widened(start + at, start + at + n);
                }
                at += n;
            }
            // Pages made equal to title memory are current in the copy, so
            // our own write is not taken for the title's; others keep what
            // they had (a title write there shows at the next refresh).
            let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
            if let Some(t) = &self.tracked {
                let whole: Vec<usize> = synced.into_iter().filter(|p| (first..last).contains(p)).collect();
                t.taken(&whole);
                // A page still resting starts over from the copy's bytes.
                for &page in &whole {
                    let a = (page * PAGE).max(start);
                    let b = ((page + 1) * PAGE).min(start + self.len as usize);
                    // SAFETY: inside the mapping.
                    t.refreshed(a, unsafe { std::slice::from_raw_parts(self.data.add(a - start), b - a) });
                }
            }
        }
        // Kept GPU writes stay in the normal shadow for later submissions;
        // their widened readers must follow even though nothing goes back.
        if !back && from < to && self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(start + from, start + to);
        }
        // Every submitted step that declared the range is done with it (one
        // submission runs at a time), and the snapshot with the last range.
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.remove(&(address, address + len));
        if pending.is_empty() {
            snapshot.clear();
            if let Some(t) = &self.tracked {
                t.disarm();
            }
        }
        written
    }

    /// After a submission whose shaders marked the 64 KiB title page at
    /// `page` as written through views of this copy: the bytes they changed
    /// go into title memory, and the copy takes the title's others. What
    /// they changed is what differs from the copy's bytes before the
    /// submission: title memory where the title has not written the page
    /// since the copy took it, else what the page held when the title first
    /// wrote it ([`crate::watch::Tracked::saved`], if the page was armed).
    /// Returns the bytes written.
    // shortcut: a page the title wrote that was not armed (a write through
    // the heap's views no list declared) keeps the title's bytes, losing
    // the shaders' there (counted).
    pub(crate) fn copy_back_marked(&self, pages: &[usize]) -> usize {
        if self.aliased {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            let mut run: Option<(usize, usize)> = None;
            let flush = |from: usize, to: usize| {
                if self.has_widened.load(Ordering::Acquire) {
                    let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(from, to);
                }
                crate::watch::notify_written(from, to - from);
            };
            for &page in pages {
                let (from, to) = (page.max(start), (page + PAGE).min(end));
                if from >= to {
                    continue;
                }
                match run {
                    Some((r_from, r_to)) if r_to == from => run = Some((r_from, to)),
                    Some((r_from, r_to)) => {
                        flush(r_from, r_to);
                        run = Some((from, to));
                    }
                    None => run = Some((from, to)),
                }
            }
            if let Some((from, to)) = run {
                flush(from, to);
            }
            return 0;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = &self.tracked else {
            return 0;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        // What goes back (address ranges), and the pages equal to title
        // memory once it has: written, then guarded, all at once (each
        // opening and guarding is a Wine call and a guard-lock round trip,
        // ~1,000 pages a frame in #50's world).
        let mut writes: crate::watch::Runs = Vec::new();
        let mut taken = Vec::new();
        let mut compared = Vec::new();
        let mut title = Vec::new();
        let mut read = Vec::new();
        for &page in pages {
            let (from, to) = (page.max(start), (page + PAGE).min(end));
            if from >= to {
                continue;
            }
            // Our own write below must not save the page for this copy again.
            t.unarm(page / PAGE);
            let saved = t.saved(page / PAGE);
            // Held only in part (`VICTORY_MEM_SUBPAGE`): the copy's other
            // bytes are older than the title's, so the title's bytes are not
            // the copy's from before. Kept, as when such a page stayed
            // changed; it counts as changed again.
            if t.release_part(page / PAGE) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::MarkedKept, 1);
                continue;
            }
            if saved.is_none() && t.changed(page / PAGE) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::MarkedKept, 1);
                continue;
            }
            let n = to - from;
            // SAFETY: inside the mapping; only the submitting thread writes it.
            let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), n) };
            title.resize(n, 0);
            if !crate::host::read_into(from as *const u8, &mut title) {
                continue;
            }
            // Only the words that change go back (`changed_runs`): title
            // threads may write the page meanwhile.
            let runs = match &saved {
                // The title's bytes are the copy's from before: what differs
                // is the shaders'.
                None => changed_runs(host, &title),
                Some(before) => {
                    let before = &before[from - page..to - page];
                    read.clear();
                    read.extend_from_slice(&title);
                    if merge_writeback(&mut title, host, before) {
                        changed_runs(&title, &read)
                    } else {
                        Vec::new()
                    }
                }
            };
            for (a, b) in runs {
                let (a, b) = (from + a, from + b);
                match writes.last_mut() {
                    Some((_, end)) if *end == a => *end = b,
                    _ => writes.push((a, b)),
                }
            }
            if self.has_widened.load(Ordering::Acquire) {
                self.refresh_widened(from, to);
            }
            compared.push((from, to));
            // Equal to title memory now: taken, unless it holds the page in part.
            if from == page && to == page + PAGE {
                taken.push(page / PAGE);
            }
        }
        let mut written = 0;
        // All of them at once through the runtime's own views of the pages,
        // where it has them (`VICTORY_PROTECT_OWN`): one shared hold of the
        // guard lock, no protection call; else run by run as before. The
        // source bytes are the shadow's, stable as below.
        if crate::watch::write_own(&writes, |at| self.data.wrapping_add(at - start).cast_const()) {
            written = writes.iter().map(|&(a, b)| b - a).sum();
            writes.clear();
        }
        for (from, to) in writes {
            let len = to - from;
            // Opened as `write_runs` opens: no soft view (`VICTORY_SOFT_VIEWS`)
            // is materialized for it, as `write_mapped` writes those pages
            // through their section and their guard is only in our books.
            let _writing = crate::watch::writing_runs(from, &[(0, len)]);
            // SAFETY: this run is inside the shadow. The GPU is done and
            // widened_source keeps the merged bytes stable until the write.
            let src = unsafe { self.data.add(from - start) };
            crate::host::write_mapped(from as *mut u8, src, len);
            written += len;
        }
        if !taken.is_empty() {
            t.taken(&taken);
        }
        // A page still resting starts over from the copy's bytes.
        for (from, to) in compared {
            // SAFETY: inside the mapping.
            t.refreshed(from, unsafe { std::slice::from_raw_parts(self.data.add(from - start), to - from) });
        }
        written
    }

    /// [`Shadow::copy_back_marked`] for a copy that keeps what its shaders
    /// write ([`Shadow::keeps_gpu_writes`]): nothing goes back and nothing
    /// is guarded; the copy's widened readers follow the pages, as they do
    /// for kept writes ([`Shadow::keep_writes`]).
    fn keep_marked(&self, pages: &[usize]) {
        if self.aliased || !self.has_widened.load(Ordering::Acquire) {
            return;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        for &page in pages {
            let (from, to) = (page.max(start), (page + PAGE).min(end));
            if from < to {
                self.refresh_widened(from, to);
            }
        }
    }

    /// Whether the title wrote none of the copy's memory since the copy took
    /// it (tracked memory only): [`Shadow::update`] would copy nothing.
    pub(crate) fn clean(&self) -> bool {
        if self.aliased {
            return !self.has_widened.load(Ordering::Acquire);
        }
        self.tracked.as_ref().is_some_and(crate::watch::Tracked::clean)
    }

    /// Its tracker's bit: `crate::watch::clean_bit` of it is
    /// [`Shadow::clean`] (none for memory that is not tracked: never clean).
    pub(crate) fn dirty_bit(&self) -> Option<u32> {
        self.tracked.as_ref().and_then(crate::watch::Tracked::bit)
    }

    /// From ScarlettMac 4921b7e6: whether [`Shadow::update`] of
    /// `[address, address + len)` would copy nothing and change nothing
    /// (`VICTORY_SYNC_EPOCH`, `crate::mac_switches::sync_epoch`): the copy is
    /// not aliased, the range is all tracked memory (an untracked part is
    /// copied whole at each use), no list declared that shaders write in it
    /// (ScarlettMac's rule; `update` copies the same nothing there, kept to
    /// stay strict), and no page of it is in the tracker's changed set
    /// ([`crate::watch::Tracked::unchanged`]), which is all `update` takes
    /// for tracked memory: then its take finds no run to copy, no unmapped
    /// run to zero, and nothing to put into a snapshot.
    pub(crate) fn synced(&self, address: usize, len: usize) -> bool {
        if self.aliased {
            return false;
        }
        let Some(t) = &self.tracked else {
            return false;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to || !t.untracked(from, to).is_empty() {
            return false;
        }
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.iter().any(|&(a, b)| a < to && b > from) {
            return false;
        }
        drop(pending);
        t.unchanged(from, to)
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        if self.aliased {
            if self.has_widened.load(Ordering::Acquire) {
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let (from, to) = (address.max(start), address.saturating_add(len).min(end));
                if from < to {
                    let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(from, to);
                }
            }
            return 0;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        if self.clean() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if self.tracked.is_some() {
            return self.update_tracked(from, to, !busy.is_empty());
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame). Under them, the title's bytes
            // as well, as nothing says what it wrote since: a submission
            // waits for the one before it, so none of this submission's
            // shaders has run yet, and a constant the title wrote there
            // would stay stale for the whole submission. The same bytes go
            // into the snapshot `writing` took, so copy-back tells the
            // shader's write from them.
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                let (a, e) = (a.max(from), e.min(to));
                if a > at {
                    bytes += self.update_untracked(at, a);
                }
                if e > a.max(at) {
                    let (a, e) = (a.max(at), e);
                    bytes += self.update_untracked(a, e);
                    self.sync_snapshot(a, e);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_untracked(at, to);
            }
            return bytes;
        }
        self.update_untracked(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where the
    /// memory is tracked: the pages the title wrote since they were taken,
    /// in one [`crate::watch::Tracked::take`], so that a page wholly in the
    /// range is guarded even where shaders write part of it (split at those
    /// ranges it stayed changed, and [`Shadow::copy_back_marked`] dropped
    /// what they wrote).
    ///
    /// `busy`: a list submitted earlier declared that shaders write in the
    /// range. A submission waits for the one before it, so none of this
    /// submission's shaders has run yet: the pages the title wrote are
    /// copied as anywhere else. Skipped, the title's constants there stayed
    /// stale for the whole submission (a dispatch read its sizes as zeros
    /// and looped until the device was removed). The same bytes go into the
    /// snapshot `writing` took, so copy-back neither takes them for the
    /// GPU's nor puts them back over a later title write.
    fn update_tracked(&self, from: usize, to: usize, busy: bool) -> usize {
        let Some(t) = &self.tracked else {
            return 0;
        };
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let (runs, unmapped) = t.take_split(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WatchUs, started.elapsed().as_micros() as u64);
        let start = self.start as usize;
        let mut before = busy.then(|| self.before.lock().unwrap_or_else(|e| e.into_inner()));
        let mut sync_before = |a: usize, b: usize| {
            if let Some(before) = &mut before {
                self.sync_snapshot_in(before, a, b);
            }
        };
        let mut copied = 0;
        for (a, b) in runs {
            copied += self.copy(a, b);
            sync_before(a, b);
        }
        for (a, b) in unmapped {
            // SAFETY: inside the mapping (`take_split` cuts to the buffer).
            unsafe { self.data.add(a - start).write_bytes(0, b - a) };
            if self.has_widened.load(Ordering::Acquire) {
                self.refresh_widened(a, b);
            }
            sync_before(a, b);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, (b - a) as u64);
        }
        // Parts on memory that is not the runtime's: whole, as below.
        for (a, b) in t.untracked(from, to) {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            copied += self.copy(a, b);
            sync_before(a, b);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::WholeBytes, (b - a) as u64);
                add(C::WholeUs, started.elapsed().as_micros() as u64);
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
        }
        copied
    }

    /// Puts the copy's bytes of `[a, b)` (title addresses), just updated,
    /// into the snapshot a submission that is writing took.
    fn sync_snapshot(&self, a: usize, b: usize) {
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_snapshot_in(&mut before, a, b);
    }

    fn sync_snapshot_in(&self, before: &mut Snapshot, a: usize, b: usize) {
        let start = self.start as usize;
        let (a, b) = (a - start, b - start);
        // SAFETY: the caller refreshed these bytes inside the mapped shadow.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(a), b - a) };
        before.refresh(a, host);
    }

    /// [`Shadow::update`] of untracked `[from, to)` (inside the buffer).
    fn update_untracked(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WholeBytes, (to - from) as u64);
            add(C::WholeUs, started.elapsed().as_micros() as u64);
        }
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        #[cfg(feature = "diagnostics")]
        crate::copystat::transfer(crate::copystat::Path::Refresh, to - from);
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        if let Some(t) = &self.tracked {
            // SAFETY: `to - from` bytes inside the mapping, just copied.
            t.refreshed(from, unsafe { std::slice::from_raw_parts(at, to - from) });
        }
        to - from
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        use crate::drawcost::{self, K, exact};
        // An exact copy's give-back timed (`exactcost`), its write tracking
        // with it (here rather than after, with the other fields).
        let timed = self.slice.is_some().then(exact::now).flatten();
        if let Some(slice) = self.slice {
            arena().give_back(slice);
        }
        if let Some(base) = self.marks {
            let mut m = marks();
            m.owners.remove(&base);
            m.give_back(base, pages(self.start, self.len));
        }
        if timed.is_some() {
            let untracking = drawcost::span(K::ExactDropTrackTicks);
            drop(self.tracked.take());
            drop(untracking);
            let ticks = exact::elapsed(timed);
            drawcost::add(K::ExactDrops, 1);
            drawcost::add(K::ExactDropTicks, ticks);
            exact::dropped(self.start, self.len, ticks);
        }
    }
}

/// The 64 KiB title pages `[start, start + len)` touches.
fn pages(start: u64, len: u64) -> u32 {
    ((start + len.max(1) - 1) >> 16).saturating_sub(start >> 16) as u32 + 1
}

/// The bits of the buffer views' written-pages bitmap (`victory_shader::
/// emit`, "Write marks"): a run per tracked copy, a bit per title page it
/// touches, for as long as it lives.
#[derive(Default)]
struct Marks {
    /// Free runs below `end`, by first bit: their length.
    free: BTreeMap<u32, u32>,
    /// Bits handed out at some time: those past it are clear.
    end: u32,
    /// The copy holding each run, by its first bit.
    owners: BTreeMap<u32, std::sync::Weak<Shadow>>,
}

static MARKS: Mutex<Marks> = Mutex::new(Marks {
    free: BTreeMap::new(),
    end: 0,
    owners: BTreeMap::new(),
});

fn marks() -> std::sync::MutexGuard<'static, Marks> {
    MARKS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Marks {
    /// A run of `n` bits: its first. None when the bitmap is full (the last
    /// bit takes the marks of offsets past it, so it is never handed out).
    fn take(&mut self, n: u32) -> Option<u32> {
        if let Some((&at, &len)) = self.free.iter().find(|&(_, &len)| len >= n) {
            self.free.remove(&at);
            if len > n {
                self.free.insert(at + n, len - n);
            }
            return Some(at);
        }
        if self.end + n < victory_shader::emit::VIEW_WRITE_BITS {
            self.end += n;
            return Some(self.end - n);
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no bits left in the views' written-pages bitmap: copies made now declare their shaders' writes"));
        None
    }

    /// The run of `n` bits at `at` is free again (joined to its neighbours).
    fn give_back(&mut self, mut at: u32, mut n: u32) {
        if let Some((&before, &len)) = self.free.range(..at).next_back()
            && before + len == at
        {
            self.free.remove(&before);
            (at, n) = (before, n + len);
        }
        if let Some(len) = self.free.remove(&(at + n)) {
            n += len;
        }
        self.free.insert(at, n);
    }
}

/// The buffer views' written-pages bitmap: the buffer, its mapping (bits
/// as dwords) and host GPU address.
struct Bitmap {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded; the mapping is read and cleared
// only between submissions, which run one at a time.
unsafe impl Send for Bitmap {}
// SAFETY: as above.
unsafe impl Sync for Bitmap {}

/// The two bitmaps of [`bitmap`], each made when first asked for.
static BITMAPS: [std::sync::OnceLock<Option<Bitmap>>; 2] =
    [const { std::sync::OnceLock::new() }; 2];

/// The bitmap of other shaders, or (`memory`) of shaders that use title
/// memory, whose marks go back only while it is not withheld
/// (`crate::memory::withholding`).
fn bitmap(memory: bool) -> Option<&'static Bitmap> {
    BITMAPS[usize::from(memory)]
        .get_or_init(|| {
            // Written pages, then one read mark per heap index, then the lock
            // words of emulated 64-bit atomics.
            let bytes = u64::from(victory_shader::emit::VIEW_WRITES_BYTES);
            let (buffer, data) = host()?.shared_buffer(bytes)?;
            crate::host::name(&buffer, || "views' written pages and read slots".into());
            // SAFETY: our mapped buffer of `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Bitmap {
                _buffer: buffer,
                data: data as usize,
                gpu,
            })
        })
        .as_ref()
}

/// The host GPU address of the buffer views' written-pages bitmap, for the
/// root UAV of shaders that mark their writes (`memory`: shaders that use
/// title memory, see [`bitmap`]).
pub(crate) fn view_writes(memory: bool) -> Option<u64> {
    bitmap(memory).map(|b| b.gpu)
}

/// Frees the lock words of emulated 64-bit atomics (`victory_shader::emit`,
/// "Atomic locks") in the bitmaps made so far, after a submission the host
/// GPU ended: a lane that held a lock when its shader was cut short never
/// frees it, and every later atomic on that lock would wait out its bound
/// and go on without it (#240). Returns how many were taken. No submission
/// runs then, so no lane holds one.
pub(crate) fn free_atomic_locks() -> usize {
    let dwords = (victory_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
    BITMAPS
        .iter()
        .filter_map(|b| b.get()?.as_ref())
        .map(|b| {
            // SAFETY: the mapped buffer of `dwords` dwords; the GPU is done
            // with it (one submission runs at a time, and none runs now).
            let words = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, dwords) };
            free_locks(words)
        })
        .sum()
}

/// Clears the lock words in `words`, a bitmap buffer's dwords, leaving the
/// written pages and read marks before them and the give-up count after
/// them. Returns how many were taken.
fn free_locks(words: &mut [u32]) -> usize {
    let first = (victory_shader::emit::ATOMIC_LOCKS_AT / 4) as usize;
    let locks = &mut words[first..first + victory_shader::emit::ATOMIC_LOCKS as usize];
    let taken = locks.iter().filter(|&&w| w != 0).count();
    locks.fill(0);
    taken
}

/// After a submission: how many lanes gave up waiting for a 64-bit
/// atomic's lock since the last call and went on without it, so that their
/// updates may be lost (`victory_shader::emit`, "Atomic locks"; #240). The
/// counts are cleared.
pub(crate) fn take_gave_up() -> u64 {
    let dwords = (victory_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
    BITMAPS
        .iter()
        .filter_map(|b| b.get()?.as_ref())
        .map(|b| {
            // SAFETY: the mapped buffer of `dwords` dwords; the GPU is done
            // with it (one submission runs at a time, and none runs now).
            let words = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, dwords) };
            take_count(words)
        })
        .sum()
}

/// Takes the give-up count from `words`, a bitmap buffer's dwords.
fn take_count(words: &mut [u32]) -> u64 {
    u64::from(std::mem::take(
        &mut words[(victory_shader::emit::ATOMIC_LOCKS_GAVE_UP_AT / 4) as usize],
    ))
}

/// Heap slots whose texture views shaders read: the marks seen so far (a
/// slot's stays set in the bitmap until [`forget_read`]), and the slots to
/// clear at the next [`take_reads`].
static READS: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// After a submission: the heap slots its shaders first read texture views
/// at (`victory_shader::emit`, "Read marks"), each once until
/// [`forget_read`]. Clears the slots forgotten since first.
pub(crate) fn take_reads() -> Vec<u32> {
    let words = (victory_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (victory_shader::emit::VIEW_READS / 32) as usize;
    // Both bitmaps: shaders that use title memory mark their reads in theirs.
    let mut maps: Vec<&mut [u32]> = [false, true]
        .into_iter()
        .filter_map(bitmap)
        // SAFETY: the mapped bitmap's read marks; the GPU is done with them
        // (one submission runs at a time).
        .map(|b| unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) })
        .collect();
    if maps.is_empty() {
        return Vec::new();
    }
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, forgotten) = &mut *reads;
    seen.resize(words, 0);
    for slot in forgotten.drain(..) {
        let (w, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        if w < words {
            maps.iter_mut().for_each(|bits| bits[w] &= !bit);
            seen[w] &= !bit;
        }
    }
    let mut new = Vec::new();
    for (w, s) in seen.iter_mut().enumerate() {
        let mut fresh = maps.iter().fold(0, |x, bits| x | bits[w]) & !*s;
        *s |= fresh;
        while fresh != 0 {
            new.push(w as u32 * 32 + fresh.trailing_zeros());
            fresh &= fresh - 1;
        }
    }
    new
}

/// The heap slots shaders read texture views at since the last call (both
/// bitmaps), whose marks are cleared: what the title used (eviction stamps,
/// `crate::resource::evict`). Between submissions, after [`take_reads`]
/// has seen every mark: its own record of slots seen keeps a slot read
/// again from being reported as new.
pub(crate) fn reads_since() -> Vec<u32> {
    let words = (victory_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (victory_shader::emit::VIEW_READS / 32) as usize;
    let mut slots = Vec::new();
    for b in [false, true].into_iter().filter_map(bitmap) {
        // SAFETY: the mapped bitmap's read marks; no submission runs.
        let bits = unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) };
        for (w, word) in bits.iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            while x != 0 {
                slots.push(w as u32 * 32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Heap slot `slot` now holds a texture view left null: its next read is
/// marked again.
pub(crate) fn forget_read(slot: u32) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.push(slot);
}

/// After a submission: every page its shaders marked as written through
/// views goes back ([`Shadow::copy_back_marked`]), but for pages in
/// `withheld` (ranges of copies that lists whose writes stay out of title
/// memory declared) and, with `memory_withheld`, pages that shaders using
/// title memory marked; the bitmaps are cleared. Before the copy-backs of
/// declared ranges, which disarm the copies.
// shortcut: marks do not tell lists apart: a page that a withheld list and
// another both wrote through views goes back unless the withheld list
// declared it.
pub(crate) const PARALLEL_REFRESH_MIN_BYTES: usize = 512 << 10;
pub(crate) const PARALLEL_COPY_BACK_MIN_BYTES: usize = 64 << 10;

fn parallel_copies_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

pub(crate) fn parallel_copies_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parallel_copies_enabled_value(std::env::var_os("VICTORY_PARALLEL_COPIES").as_deref()))
}

/// Whether `(start, len)` ranges are pairwise disjoint.
#[cfg(test)]
pub(crate) fn ranges_disjoint(ranges: &[(u64, u64)]) -> bool {
    spans_disjoint(
        ranges
            .iter()
            .map(|&(start, len)| (start, start.saturating_add(len)))
            .collect(),
    )
}

fn spans_disjoint(mut spans: Vec<(u64, u64)>) -> bool {
    spans.sort_unstable();
    spans.windows(2).all(|w| w[0].1 <= w[1].0)
}

/// Copy-back workers must own different watch pages. Distinct virtual pages
/// may still share backing memory, so ranges with a reported alias stay serial.
pub(crate) fn copy_back_ranges_disjoint(ranges: &[(u64, u64)]) -> bool {
    let page = PAGE as u64;
    let spans = ranges
        .iter()
        .filter(|&&(_, len)| len != 0)
        .map(|&(start, len)| (start / page, start.saturating_add(len).div_ceil(page)));
    spans_disjoint(spans.collect())
        && !ranges.iter().any(|&(start, len)| {
            len != 0 && crate::watch::aliased(start as usize, len as usize)
        })
}

#[cfg(test)]
thread_local! {
    static MARKED_COPY_BACK_PARALLEL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn copy_back_marks(withheld: &[(Arc<Shadow>, usize, usize)], memory_withheld: bool) {
    let (mut marked, mut held) = (Vec::new(), Vec::new());
    for memory in [false, true] {
        let Some(b) = bitmap(memory) else {
            continue;
        };
        let words = (victory_shader::emit::VIEW_WRITE_BITS / 32) as usize;
        // SAFETY: the mapped bitmap; the GPU is done with it (one submission
        // runs at a time).
        let bits = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, words) };
        // Marks of offsets past the bitmap land in its last bit, no copy's.
        bits[words - 1] = 0;
        let used = (marks().end as usize).div_ceil(32).min(words);
        for (w, word) in bits[..used].iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            let into = if memory && memory_withheld { &mut held } else { &mut marked };
            while x != 0 {
                into.push((w * 32) as u32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MarkedUs);
    marked.sort_unstable();
    marked.dedup();
    let page_of = |m: &Marks, n: u32| {
        let (&base, copy) = m.owners.range(..=n).next_back()?;
        let copy = copy.upgrade()?;
        let k = n - base;
        (k < pages(copy.start, copy.len)).then(|| {
            let page = (((copy.start >> 16) + u64::from(k)) << 16) as usize;
            (copy, page)
        })
    };
    // Held back: dropped from the copies (`crate::memory::drop_withheld`).
    if !held.is_empty() {
        let m = marks();
        for (_, page) in held.into_iter().filter_map(|n| page_of(&m, n)) {
            crate::memory::drop_withheld(page, PAGE);
        }
    }
    if marked.is_empty() {
        return;
    }
    let pages: Vec<(Arc<Shadow>, usize)> = {
        let m = marks();
        marked.iter().filter_map(|&n| page_of(&m, n)).collect()
    };
    // Per copy, in page order, so its pages go back together.
    let mut by_copy: Vec<(Arc<Shadow>, Vec<usize>)> = Vec::new();
    for (copy, page) in pages {
        if withheld
            .iter()
            .any(|(c, a, n)| Arc::ptr_eq(c, &copy) && *a < page + PAGE && page < a + n)
        {
            continue;
        }
        match by_copy.iter_mut().find(|(c, _)| Arc::ptr_eq(c, &copy)) {
            Some((_, list)) => list.push(page),
            None => by_copy.push((copy, vec![page])),
        }
    }
    for (_, list) in &mut by_copy {
        list.sort_unstable();
        list.dedup();
    }
    // `VICTORY_WC_NO_BACK`: what shaders wrote in a copy of write-combined
    // title memory stays in it, marked or not (`Shadow::gpu_writes` keeps
    // such a copy's declared ranges out of the copy-back). Its pages' marks
    // were taken above all the same; only its widened readers follow.
    let (kept, by_copy): (Vec<_>, Vec<_>) = by_copy.into_iter().partition(|(copy, _)| copy.keeps_gpu_writes());
    for (copy, list) in &kept {
        WC_MARKED.fetch_add(list.len() as u64, Ordering::Relaxed);
        copy.keep_marked(list);
    }
    let total_bytes: usize = by_copy.iter().map(|(_, list)| list.len() * PAGE).sum();
    let shadow_ranges: Vec<(u64, u64)> = by_copy.iter().map(|(copy, _)| copy.range()).collect();
    let parallel = parallel_copies_enabled()
        && by_copy.len() >= 2
        && total_bytes >= PARALLEL_COPY_BACK_MIN_BYTES
        && copy_back_ranges_disjoint(&shadow_ranges);
    #[cfg(test)]
    MARKED_COPY_BACK_PARALLEL.with(|taken| taken.set(Some(parallel)));
    if parallel {
        let total_pages: usize = by_copy.iter().map(|(_, list)| list.len()).sum();
        let total_written = std::sync::atomic::AtomicUsize::new(0);
        crate::texture::in_parallel(by_copy.len(), |i| {
            let (copy, list) = &by_copy[i];
            let written = copy.copy_back_marked(list);
            total_written.fetch_add(written, Ordering::Relaxed);
        });
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::MarkedPages, total_pages as u64);
            crate::copystat::add(
                crate::copystat::C::MarkedBytes,
                total_written.into_inner() as u64,
            );
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (total_pages, total_written);
        return;
    }
    for (copy, list) in by_copy {
        let written = copy.copy_back_marked(&list);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::MarkedPages, list.len() as u64);
            crate::copystat::add(crate::copystat::C::MarkedBytes, written as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = written;
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every draw's views (`find`) on the title's threads, at once.
static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// Counts copies made and title buffers released: [`all`] may differ when
/// it changed.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The generation of [`all`]: read it before calling that.
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// Epoch for [`find`]'s per-thread lookup cache; bumped on every change to
/// `BUFFERS`, `ALIASED`, or `LOOSE` (while holding that table's write lock).
static LOOKUP_EPOCH: AtomicU64 = AtomicU64::new(1);

fn lookup_changed() {
    LOOKUP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
    lookup_changed();
}

/// The longest title buffer registered so far (it stays after the buffer is
/// released): a buffer starting further below an address than this cannot
/// hold it. Changed under `BUFFERS`' lock.
static MAX_SPAN: AtomicU64 = AtomicU64::new(0);

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    MAX_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert(
        (start, resource),
        Entry {
            end: start.saturating_add(len),
            shadow: None,
        },
    );
    lookup_changed();
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    if let Some(entry) = map.remove(&(start, resource)) {
        if entry.shadow.is_some() {
            changed();
        } else {
            lookup_changed();
        }
    }
}

/// The innermost entry holding `[address, end)`: the one starting closest
/// below `address` that reaches `end`, among those starting at most `span`
/// (the longest entry's length) below `end`. Big buffers hold many smaller
/// ones (a heap's placed buffers), so the one holding an address past
/// those can be any number of entries back.
///
/// The cost is the entries starting within `span` below `end`, which a
/// single very long buffer makes many: the lookup walks back until one
/// reaches `end`, where the old search stopped after 64 entries. It runs
/// under the buffers' lock on every lookup.
fn enclosing(map: &BTreeMap<(u64, usize), Entry>, span: u64, address: u64, end: u64) -> Option<(u64, usize)> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range((lowest, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k)
}

/// Zero-copy title regions aliased onto host buffers (`crate::alias`), by start address.
static ALIASED: RwLock<BTreeMap<u64, Arc<Shadow>>> = RwLock::new(BTreeMap::new());
static ALIASED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Regions never overlap (every caller of [`register_aliased`] asks this
/// first), so only the last one starting at or below `start` can reach it.
/// One region per title view (`VICTORY_UNIFIED`) makes thousands of them,
/// and scanning all those within the longest one's span below an address
/// cost each lookup that missed them.
pub(crate) fn has_aliased_overlap(start: u64, end: u64) -> bool {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    if map
        .range(..=start)
        .next_back()
        .is_some_and(|(&s, sh)| s + sh.len > start)
    {
        return true;
    }
    map.range(start..end).next().is_some()
}

#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn register_aliased(shadow: Arc<Shadow>) {
    let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
    if map.insert(shadow.start, shadow).is_none() {
        ALIASED_COUNT.fetch_add(1, Ordering::Release);
    }
    changed();
}

/// Atomically checks for overlap and registers `shadow` in [`ALIASED`].
/// Returns `false` (without modifying the map) if any existing aliased region
/// overlaps `[shadow.start, shadow.start + shadow.len)`.
pub(crate) fn try_register_aliased(shadow: Arc<Shadow>) -> bool {
    let start = shadow.start;
    let Some(end) = start.checked_add(shadow.len) else {
        return false;
    };
    let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
    if map
        .range(..=start)
        .next_back()
        .is_some_and(|(&s, sh)| s + sh.len > start)
        || map.range(start..end).next().is_some()
    {
        return false;
    }
    map.insert(start, shadow);
    ALIASED_COUNT.fetch_add(1, Ordering::Release);
    changed();
    true
}

pub(crate) fn unregister_aliased(start: u64) -> bool {
    let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
    let removed = map.remove(&start).is_some();
    if removed {
        ALIASED_COUNT.fetch_sub(1, Ordering::Release);
        changed();
    }
    removed
}

fn find_aliased(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    // Regions never overlap ([`has_aliased_overlap`]): the one holding
    // `address`, if any, is the last starting at or below it.
    map.range(..=address)
        .next_back()
        .filter(|(_, s)| s.start + s.len >= end)
        .map(|(_, s)| s.clone())
}

/// Number of sets in the per-thread 2-way lookup cache (power of two).
const LOOKUP_SETS: usize = 2048;

#[derive(Default)]
struct LookupSlot {
    address: u64,
    end: u64,
    shadow: std::sync::Weak<Shadow>,
}

struct LookupCache {
    epoch: u64,
    dirty: bool,
    slots: Box<[[LookupSlot; 2]]>,
}

impl LookupCache {
    fn new(epoch: u64) -> Self {
        let slots = std::iter::repeat_with(|| [LookupSlot::default(), LookupSlot::default()])
            .take(LOOKUP_SETS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            epoch,
            dirty: false,
            slots,
        }
    }

    fn clear_if_stale(&mut self, epoch: u64) {
        if self.epoch != epoch {
            if self.dirty {
                for pair in &mut self.slots {
                    *pair = [LookupSlot::default(), LookupSlot::default()];
                }
                self.dirty = false;
            }
            self.epoch = epoch;
        }
    }

    fn get(&mut self, epoch: u64, address: u64, end: u64) -> Option<Arc<Shadow>> {
        if self.epoch != epoch {
            self.clear_if_stale(epoch);
            return None;
        }
        let pair = &mut self.slots[lookup_set(address, end)];
        for way in 0..2 {
            if pair[way].address == address && pair[way].end == end {
                if let Some(shadow) = pair[way].shadow.upgrade() {
                    if way == 1 {
                        pair.swap(0, 1);
                    }
                    return Some(shadow);
                }
                pair[way] = LookupSlot::default();
            }
        }
        None
    }

    fn insert(&mut self, epoch: u64, address: u64, end: u64, shadow: &Arc<Shadow>) {
        self.clear_if_stale(epoch);
        let pair = &mut self.slots[lookup_set(address, end)];
        let entry = LookupSlot {
            address,
            end,
            shadow: Arc::downgrade(shadow),
        };
        if pair[0].address == address && pair[0].end == end {
            pair[0] = entry;
        } else {
            pair[1] = std::mem::replace(&mut pair[0], entry);
        }
        self.dirty = true;
    }
}

fn lookup_set(address: u64, end: u64) -> usize {
    let mut h = address ^ end.rotate_left(29);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as usize) & (LOOKUP_SETS - 1)
}

fn lookup_cache_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

fn lookup_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lookup_cache_enabled_value(std::env::var_os("VICTORY_LOOKUP_CACHE").as_deref()))
}

std::thread_local! {
    static LOOKUP_CACHE: std::cell::RefCell<Option<LookupCache>> = const { std::cell::RefCell::new(None) };
}

/// Hits and misses of [`find`]'s per-thread lookup cache (diagnostics).
#[cfg(feature = "diagnostics")]
static LOOKUP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`LOOKUP_STATS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_lookups(frames: f64) {
    let hits = LOOKUP_STATS[0].swap(0, Ordering::Relaxed);
    let misses = LOOKUP_STATS[1].swap(0, Ordering::Relaxed);
    let total = hits + misses;
    if total > 0 {
        tracing::info!(
            "shadow lookup cache: {:.0} hits/frame, {:.0} misses/frame ({:.1}% hit)",
            hits as f64 / frames,
            misses as f64 / frames,
            hits as f64 * 100.0 / total as f64
        );
    }
}

/// Logs the host buffers the copies of title memory hold, once per report:
/// one per title buffer and one per window of loose memory, and the
/// zero-copy aliases, whose host buffers are the title's own memory
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_held() {
    // SAFETY: live buffers.
    let size = |s: &Arc<Shadow>| unsafe { s.buffer.GetDesc() }.Width;
    let held = |sizes: Vec<u64>| (sizes.len(), sizes.iter().sum::<u64>() as f64 / 1e6);
    let buffers = held(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_ref().map(size))
            .collect(),
    );
    let loose = held(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(size)
            .collect(),
    );
    let aliased = held(
        ALIASED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| s.len)
            .collect(),
    );
    tracing::info!(
        "host buffer copies held: {:.0} MB in all: title buffers {} ({:.0} MB), loose windows {} ({:.0} MB); \
         aliased regions {} ({:.0} MB, the title's own memory, not extra)",
        buffers.1 + loose.1,
        buffers.0,
        buffers.1,
        loose.0,
        loose.1,
        aliased.0,
        aliased.1,
    );
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    use crate::drawcost::{self, K};
    drawcost::add(K::Finds, 1);
    let end = address.checked_add(len.max(1))?;
    if !lookup_cache_enabled() {
        drawcost::add(K::FindMisses, 1);
        let _missing = drawcost::span(K::FindMissTicks);
        let shadow = find_uncached(address, end)?;
        shadow.touch();
        return Some(shadow);
    }
    let epoch = LOOKUP_EPOCH.load(Ordering::Acquire);
    let hit = LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.as_mut().and_then(|cache| cache.get(epoch, address, end))
    });
    if let Some(shadow) = hit {
        #[cfg(feature = "diagnostics")]
        LOOKUP_STATS[0].fetch_add(1, Ordering::Relaxed);
        shadow.touch();
        return Some(shadow);
    }
    #[cfg(feature = "diagnostics")]
    LOOKUP_STATS[1].fetch_add(1, Ordering::Relaxed);
    drawcost::add(K::FindMisses, 1);
    let missing = drawcost::span(K::FindMissTicks);
    let shadow = find_uncached(address, end)?;
    drop(missing);
    shadow.touch();
    LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = guard.get_or_insert_with(|| LookupCache::new(epoch));
        cache.insert(epoch, address, end, &shadow);
    });
    Some(shadow)
}

fn find_uncached(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if let Some(shadow) = find_aliased(address, end) {
        return Some(shadow);
    }
    {
        let map = buffers_read();
        let Some(key) = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end) else {
            drop(map);
            return loose(address, end);
        };
        if let Some(shadow) = map.get(&key).and_then(|entry| entry.shadow.clone()) {
            return Some(shadow);
        }
    }
    let mut map = buffers();
    let key = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end);
    let Some(key) = key else {
        drop(map);
        return loose(address, end);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(1 << 16))?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        entry.shadow = Some(Shadow::new(buffer, data, gpu, key.0, len));
        released().remade(key.0);
        changed();
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (Grand
/// Theft Auto VI's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches. Smaller windows retain
/// fewer unused bytes and require more host buffers and page-table entries.
fn loose_window_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if crate::switch::on("VICTORY_SMALL_LOOSE_WINDOWS") {
            256 << 10
        } else {
            4 << 20
        }
    })
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

/// The longest window in `LOOSE`. Changed under its lock.
static LOOSE_SPAN: AtomicU64 = AtomicU64::new(0);

/// Below this nothing is ever mapped (the null page and its guard area).
const LOWEST_MAPPED: u64 = 0x10000;

/// The window copy holding `[address, end)` among `windows` (by start and
/// length, none longer than `span`), the innermost if several do.
fn enclosing_window<V>(windows: &BTreeMap<(u64, u64), V>, span: u64, address: u64, end: u64) -> Option<&V> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    windows
        .range((lowest, 0)..=(address, u64::MAX))
        .rev()
        .find(|&(&(s, l), _)| s.saturating_add(l) >= end)
        .map(|(_, v)| v)
}

/// The window copy for `[address, end)` outside buffers: one already made
/// that holds it (a range spanning two windows has one of its own, which
/// later ranges in it share), else a new one. None for memory that is not
/// committed (a stale or null address): 4 MiB of zeros would not help.
fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if address < LOWEST_MAPPED {
        return None;
    }
    let window = loose_window_bytes();
    let start = address & !(window - 1);
    let len = end.checked_next_multiple_of(window)? - start;
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = enclosing_window(&map, LOOSE_SPAN.load(Ordering::Relaxed), address, end) {
        return Some(shadow.clone());
    }
    if !crate::texture::committed(address as *const u8, 1) {
        return None;
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let shadow = Shadow::new(buffer, data, gpu, start, len);
    released().remade(start);
    LOOSE_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert((start, len), shadow.clone());
    changed();
    Some(shadow)
}

/// The copy a buffer view of `len` bytes at `address`, whose elements are
/// `element` bytes, reads: the innermost title buffer's ([`find`]), unless
/// the view does not start on an element of that copy. A host view counts
/// its first element from its buffer's start; a console view starts at any
/// address, and the title places structured views at ring positions inside
/// its big GPU heap (the meshlet culling's 456-byte constants, the colour
/// bakes' parameter blocks: refused, their slots read zeros, every meshlet
/// culled). Such a view gets a copy of its own bytes, starting at its
/// address (`true` with it), which lives while a heap slot made from the
/// view or a list holds it.
pub(crate) fn for_view(address: u64, len: u64, element: u64) -> Option<(Arc<Shadow>, bool)> {
    let shadow = find(address, len)?;
    if element == 0 || shadow.offset(address).is_multiple_of(element) {
        return Some((shadow, false));
    }
    #[cfg(feature = "diagnostics")]
    VIEWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    exact_as_in(address, len, element, exact_outside(), Some(&shadow)).map(|(s, _)| (s, true))
}

/// Asks for, and copies made of, views off their copy's elements, the
/// copies' bytes and the largest (diagnostics).
#[cfg(feature = "diagnostics")]
static VIEWS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Logs [`VIEWS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
pub(crate) fn log_views(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [asks, made, bytes, largest] = [0, 1, 2, 3].map(|i| VIEWS[i].swap(0, Relaxed));
    let live = EXACT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .values()
        .filter(|w| w.strong_count() > 0)
        .count();
    let (chunks, held) = {
        let a = arena();
        // SAFETY: live buffers.
        let size = |c: &(ID3D12Resource, usize, u64, BTreeMap<u64, u64>)| unsafe { c.0.GetDesc() }.Width;
        let held: u64 = a.chunks.iter().map(|c| size(c) - c.3.values().sum::<u64>()).sum();
        (a.chunks.len(), held)
    };
    if asks > 0 {
        tracing::info!(
            "buffer views off their copy's elements: {:.0} asked for/frame, {:.0} copies made/frame ({:.1} KB), largest {largest} bytes, {live} live in {chunks} shared buffers ({:.1} MB held)",
            asks as f64 / frames,
            made as f64 / frames,
            bytes as f64 / frames / 1e3,
            held as f64 / 1e6
        );
    }
}

/// Copies of single views' bytes ([`for_view`]), by (start, length), held
/// by the heap slots made from them and the lists that use them: a copy is
/// found again for as long as a slot shows it, so draws refresh the copy
/// the GPU reads (a capped cache dropped copies slots still showed, and a
/// new copy of the same bytes took the refreshes). With the size the map
/// is next pruned of dead entries at.
static EXACT: Mutex<ExactMap> = Mutex::new((0, BTreeMap::new()));

/// What [`EXACT`] holds: the size it is next pruned at, and each (start,
/// length, element)'s copy.
type ExactMap = (usize, BTreeMap<(u64, u64, u64), std::sync::Weak<Shadow>>);

/// Sets of [`ExactCache`] (a power of two), two ways each.
const EXACT_SETS: usize = 2048;

/// A thread's answers of [`exact`] (`VICTORY_PREPARE_CACHE`): (start,
/// length, element) to the copy, held weakly. While a copy lives it is its
/// key's in `EXACT` (an entry is replaced only once its copy died, and
/// pruning drops dead ones only), so an answer that still upgrades is the
/// one `EXACT` gives.
#[allow(clippy::type_complexity)]
struct ExactCache {
    sets: Box<[[((u64, u64, u64), std::sync::Weak<Shadow>); 2]]>,
}

impl ExactCache {
    fn new() -> Self {
        Self {
            sets: std::iter::repeat_with(|| [((0, 0, 0), std::sync::Weak::new()), ((0, 0, 0), std::sync::Weak::new())])
                .take(EXACT_SETS)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    fn set(key: (u64, u64, u64)) -> usize {
        lookup_set(key.0 ^ key.2.rotate_left(47), key.0.wrapping_add(key.1))
            & (EXACT_SETS - 1)
    }

    fn get(&mut self, key: (u64, u64, u64)) -> Option<Arc<Shadow>> {
        let set = &mut self.sets[Self::set(key)];
        for way in 0..2 {
            if set[way].0 == key {
                if let Some(shadow) = set[way].1.upgrade() {
                    if way == 1 {
                        set.swap(0, 1);
                    }
                    return Some(shadow);
                }
                set[way] = ((0, 0, 0), std::sync::Weak::new());
            }
        }
        None
    }

    fn insert(&mut self, key: (u64, u64, u64), shadow: &Arc<Shadow>) {
        let set = &mut self.sets[Self::set(key)];
        let entry = (key, Arc::downgrade(shadow));
        if set[0].0 == key {
            set[0] = entry;
        } else {
            set[1] = std::mem::replace(&mut set[0], entry);
        }
    }
}

std::thread_local! {
    static EXACT_CACHE: std::cell::RefCell<Option<ExactCache>> = const { std::cell::RefCell::new(None) };
}

/// Whether [`exact`] makes a copy without holding `EXACT`
/// (`VICTORY_EXACT_OUTSIDE`: `1`, or `abK` with the draw cost profile's
/// A/B schedule; off by default). Making one takes a run of a shared buffer
/// (`ARENA`) and registers its pages' write tracking (`watch::track_copy`,
/// under the guards' lock, which faults and refreshes take too). Held
/// across that, `EXACT` kept every thread whose view's copy was made
/// already waiting behind each new one: ~375 ms a heavy frame summed over
/// the title's threads, for ~575 copies (boot pr-1). Outside it, a thread
/// that missed makes its copy, takes the lock again and keeps the copy put
/// in first: another thread's, if one came first (its own goes back).
fn exact_outside() -> bool {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        crate::drawcost::Experiment::parse(std::env::var("VICTORY_EXACT_OUTSIDE").ok().as_deref(), false)
    })
    .on()
}

#[cfg(test)]
std::thread_local! {
    /// Exact copies this thread made ([`make_exact`], tests).
    static MADE_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Work run when this thread's [`exact`] missed and is about to make its
    /// copy outside the lock (tests).
    static WHILE_MAKING: std::cell::RefCell<Option<Box<dyn Fn()>>> = const { std::cell::RefCell::new(None) };
}

/// Exact copies this thread made so far (tests).
#[cfg(test)]
pub(crate) fn exact_made_here() -> u64 {
    MADE_HERE.with(std::cell::Cell::get)
}

/// How [`exact_as`] came by its copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Got {
    /// A live copy made before (this thread's cache, or `EXACT`).
    Found,
    /// Made by this call, and the key's now.
    Made,
    /// Made by this call outside the lock, but another thread's copy of the
    /// key was put in first: that one (this call's went back).
    Lost,
}

/// [`exact`], its copy made under `EXACT` or (`outside`) without it. Either
/// way the copy put in first is the key's while it lives, and every caller
/// gets that one.
#[cfg(test)]
fn exact_as(address: u64, len: u64, element: u64, outside: bool) -> Option<(Arc<Shadow>, Got)> {
    exact_as_in(address, len, element, outside, None)
}

/// [`exact_as`] of a view inside `from`, the copy it is cut from: a new copy
/// tracks `from`'s pages ([`exact_pages`]).
fn exact_as_in(address: u64, len: u64, element: u64, outside: bool, from: Option<&Arc<Shadow>>) -> Option<(Arc<Shadow>, Got)> {
    use crate::drawcost::{self, K};
    drawcost::add(K::Exacts, 1);
    let _looking = drawcost::span(K::ExactTicks);
    // By the caller, the view's kind and its size (`exactcost`).
    let _call = drawcost::exact::call(len);
    let key = (address, len, element);
    let caching = crate::resource::prepare_cache();
    if caching
        && let Some(shadow) = EXACT_CACHE.with(|c| c.try_borrow_mut().ok()?.get_or_insert_with(ExactCache::new).get(key))
    {
        drawcost::add(K::ExactCached, 1);
        return Some((shadow, Got::Found));
    }
    let keep = |shadow: Arc<Shadow>, got: Got| {
        if caching {
            EXACT_CACHE.with(|c| {
                if let Ok(mut c) = c.try_borrow_mut() {
                    c.get_or_insert_with(ExactCache::new).insert(key, &shadow);
                }
            });
        }
        Some((shadow, got))
    };
    let mut guard = lock_exact();
    if let Some(shadow) = live_exact(&guard, key) {
        drop(guard);
        return keep(shadow, Got::Found);
    }
    if !outside {
        let shadow = make_exact(address, len, element, from)?;
        put_exact(&mut guard, key, &shadow);
        drop(guard);
        retain_made(&shadow);
        return keep(shadow, Got::Made);
    }
    drop(guard);
    #[cfg(test)]
    WHILE_MAKING.with(|w| {
        if let Some(work) = &*w.borrow() {
            work();
        }
    });
    let made = make_exact(address, len, element, from)?;
    let mut guard = lock_exact();
    if let Some(first) = live_exact(&guard, key) {
        drop(guard);
        drawcost::add(K::ExactLost, 1);
        drawcost::exact::lost(len);
        // Given back without the lock: its run, its marks, its pages'
        // tracking (a copy of no slot, like the hundreds that die a frame).
        drop(made);
        return keep(first, Got::Lost);
    }
    put_exact(&mut guard, key, &made);
    drop(guard);
    retain_made(&made);
    keep(made, Got::Made)
}

/// [`retain_exact`] of a copy just made (no lock held).
fn retain_made(copy: &Arc<Shadow>) {
    if exact_keep() || KEEPING.load(Ordering::Relaxed) {
        let mut expired = Vec::new();
        retain_exact(copy.clone(), &mut expired);
        drop(expired);
    }
}

/// [`EXACT`], the wait for it timed.
fn lock_exact() -> std::sync::MutexGuard<'static, ExactMap> {
    let _locking = crate::drawcost::span(crate::drawcost::K::ExactLockTicks);
    EXACT.lock().unwrap_or_else(|e| e.into_inner())
}

/// The live copy `EXACT` has of `key`.
fn live_exact(map: &ExactMap, key: (u64, u64, u64)) -> Option<Arc<Shadow>> {
    map.1.get(&key).and_then(std::sync::Weak::upgrade)
}

/// `shadow` is `key`'s copy in `EXACT` now.
fn put_exact(map: &mut ExactMap, key: (u64, u64, u64), shadow: &Arc<Shadow>) {
    let (prune_at, copies) = map;
    // Ring positions change every frame: entries die by the hundred.
    if copies.len() >= *prune_at {
        copies.retain(|_, w| w.strong_count() > 0);
        *prune_at = (2 * copies.len()).max(1024);
    }
    copies.insert(key, Arc::downgrade(shadow));
}

/// Whether exact copies are held for a few presented frames after a heap
/// slot gives them up and after they are made (`VICTORY_EXACT_KEEP`: `1`, or
/// `abK` with the draw cost profile's A/B schedule; off by default), so that
/// a slot made again with a view the title wrote before finds its copy
/// instead of making a new one. A new copy costs its write tracking's
/// registration under the guards' lock taken alone, and giving it back the
/// same: ~0.6 ms each in the deep robbery scene, where those locks wait for
/// faults and refreshes holding it shared (heapsync lane, `exactcost`).
pub(crate) fn exact_keep() -> bool {
    // Tests: this thread's pin, off unless pinned on (the environment's
    // switch would change what other tests count).
    #[cfg(test)]
    return KEEP_EXACT_HERE.with(std::cell::Cell::get).unwrap_or(false);
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
        ON.get_or_init(|| crate::drawcost::Experiment::parse(std::env::var("VICTORY_EXACT_KEEP").ok().as_deref(), false))
            .on()
    }
}

#[cfg(test)]
std::thread_local! {
    /// [`exact_keep`] on this thread (tests): none, off.
    static KEEP_EXACT_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// The presented frame [`retain_exact`] reads on this thread (tests).
    static KEEP_FRAME_HERE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether [`retain_exact`] with the switch off gives up what it holds:
/// always, but in tests only on a thread that pinned it off (other tests run
/// beside the one holding copies).
fn drain_when_off() -> bool {
    #[cfg(test)]
    return KEEP_EXACT_HERE.with(std::cell::Cell::get) == Some(false);
    #[cfg(not(test))]
    true
}

/// The presented frame, for [`retain_exact`].
fn keep_frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = KEEP_FRAME_HERE.with(std::cell::Cell::get) {
        return frame;
    }
    crate::queue::presented()
}

/// Whether a new exact copy tracks the pages of the copy it is cut from
/// instead of asking the kernel whose memory its range is, and whether a copy
/// a heap slot gives up goes after the slot's lock (`VICTORY_EXACT_PAGES`:
/// `1`, or `abK` with the draw cost profile's A/B schedule; off by default).
/// In the deep robbery scene ~340 copies a frame are made, 84 % of them for
/// draws' table entries on the title's recording threads: 77 ms a frame of
/// their ~113 ms in `Shadow::new_at` was that question
/// (`watch::runtime_pages`, under the runtime's memory lock), and dropped
/// under the slot's lock a copy waits there for the guards' lock alone.
pub(crate) fn exact_pages() -> bool {
    #[cfg(test)]
    if let Some(on) = PAGES_HERE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| crate::drawcost::Experiment::parse(std::env::var("VICTORY_EXACT_PAGES").ok().as_deref(), false))
        .on()
}

/// Whether a new exact copy's write tracking is registered without the
/// guards' lock on the thread making it (`VICTORY_EXACT_BATCH`: `1`, or `abK`
/// with the draw cost profile's A/B schedule; off by default; with
/// [`exact_pages`]): the registrar thread registers every copy made since
/// its last turn under one hold of the lock alone, and a copy still waiting
/// at its first take is registered then (`crate::watch::track_copy_within`).
/// With the kernel's question gone (`VICTORY_EXACT_PAGES`), the copies' wait
/// for that lock grew from 63 to 140-210 ms a frame (ex-ab-2).
pub(crate) fn exact_batch() -> bool {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    ON.get_or_init(|| crate::drawcost::Experiment::parse(std::env::var("VICTORY_EXACT_BATCH").ok().as_deref(), false))
        .on()
}

#[cfg(test)]
std::thread_local! {
    /// [`exact_pages`] on this thread (tests): none, the environment's.
    static PAGES_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Presented frames [`retain_exact`] holds a copy (`VICTORY_EXACT_KEEP_FRAMES`,
/// 4 by default, 1-64).
fn keep_frames() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_EXACT_KEEP_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4)
            .clamp(1, 64)
    })
}

/// Most copies [`retain_exact`] holds at once (frames without presents, a
/// load, must not hold every copy they make).
const KEEP_MOST: usize = 1 << 15;

/// The copies [`retain_exact`] holds, by the presented frame they were
/// given to it in, and how many in all.
static KEPT_EXACT: Mutex<(std::collections::VecDeque<(u64, Vec<Arc<Shadow>>)>, usize)> =
    Mutex::new((std::collections::VecDeque::new(), 0));

/// Whether [`KEPT_EXACT`] holds any copy.
static KEEPING: AtomicBool = AtomicBool::new(false);

/// `copy`, given up by a heap slot or just made: an exact copy (`VICTORY_EXACT_KEEP`
/// on) is held until [`keep_frames`] presented frames have passed; copies whose
/// time is up go into `expired`, for the caller to drop outside its locks. Any
/// other copy, or with the switch off, goes now (and with it off, every copy
/// still held goes into `expired`).
pub(crate) fn retain_exact(copy: Arc<Shadow>, expired: &mut Vec<Arc<Shadow>>) {
    if !exact_keep() {
        // `VICTORY_EXACT_PAGES`: given back after the caller's lock.
        if exact_pages() && copy.slice.is_some() {
            expired.push(copy);
        } else {
            drop(copy);
        }
        if drain_when_off() && KEEPING.swap(false, Ordering::AcqRel) {
            let mut held = KEPT_EXACT.lock().unwrap_or_else(|e| e.into_inner());
            expired.extend(held.0.drain(..).flat_map(|(_, copies)| copies));
            held.1 = 0;
        }
        return;
    }
    if copy.slice.is_none() {
        return;
    }
    crate::drawcost::add(crate::drawcost::K::ExactKept, 1);
    let frame = keep_frame();
    let mut held = KEPT_EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (frames, count) = &mut *held;
    if frames.back().is_some_and(|&(at, _)| at == frame) {
        if let Some((_, copies)) = frames.back_mut() {
            copies.push(copy);
        }
    } else {
        frames.push_back((frame, vec![copy]));
    }
    *count += 1;
    while frames.len() > 1
        && frames.front().is_some_and(|&(at, _)| frame.saturating_sub(at) > keep_frames() || *count > KEEP_MOST)
    {
        if let Some((_, copies)) = frames.pop_front() {
            *count -= copies.len();
            expired.extend(copies);
        }
    }
    KEEPING.store(true, Ordering::Release);
}

/// A new copy of the `len` bytes at `address`: a run of a shared buffer,
/// its start a whole number of `element`s in.
fn make_exact(address: u64, len: u64, element: u64, from: Option<&Arc<Shadow>>) -> Option<Arc<Shadow>> {
    use crate::drawcost::{self, K};
    drawcost::add(K::ExactMade, 1);
    #[cfg(test)]
    MADE_HERE.with(|n| n.set(n.get() + 1));
    let _making = drawcost::span(K::ExactMakeTicks);
    // Its parts, by caller (`exactcost`): from here to the end.
    let making = drawcost::exact::making();
    let taking = drawcost::exact::span(K::ExactArenaTicks);
    let (buffer, data, gpu, slice) = arena().take(len, element)?;
    drop(taking);
    let tracking = drawcost::span(K::ExactNewTicks);
    let new_at = drawcost::exact::now();
    let shadow = Shadow::new_cut(buffer, data, gpu, address, len, slice, from.filter(|_| exact_pages()));
    let new_ticks = drawcost::exact::elapsed(new_at);
    drop(tracking);
    drawcost::exact::made(making, address, len, new_ticks);
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        VIEWS[1].fetch_add(1, Relaxed);
        VIEWS[2].fetch_add(len, Relaxed);
        VIEWS[3].fetch_max(len, Relaxed);
    }
    Some(shadow)
}

/// A run of an [`Arena`] buffer: the buffer, where the run starts, its
/// bytes.
#[derive(Clone, Copy)]
struct Slice {
    chunk: usize,
    offset: u64,
    len: u64,
}

/// Shared buffers for the copies of single views ([`exact`]): they are
/// small (~2 KB on average) and come and go by the hundred a frame, and a
/// buffer of their own each cost a kernel call to make and one to free on
/// the title's threads and the submitting one (300-820 a frame), and 64 KiB
/// of memory each (~5,000 live).
#[derive(Default)]
struct Arena {
    /// Each buffer, its mapping and host address, and its free runs
    /// (offset → bytes).
    chunks: Vec<(ID3D12Resource, usize, u64, BTreeMap<u64, u64>)>,
}

/// Bytes of each arena buffer (a larger copy gets one of its size).
const CHUNK: u64 = 16 << 20;

static ARENA: Mutex<Arena> = Mutex::new(Arena { chunks: Vec::new() });

fn arena() -> std::sync::MutexGuard<'static, Arena> {
    ARENA.lock().unwrap_or_else(|e| e.into_inner())
}

impl Arena {
    /// A run of `len` bytes starting at a multiple of `element` (and of 256)
    /// in a shared buffer: the buffer, the run's mapping and host address.
    fn take(&mut self, len: u64, element: u64) -> Option<(ID3D12Resource, *mut u8, u64, Slice)> {
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let align = 256 / gcd(256, element.max(1)) * element.max(1);
        let len = len.max(1).next_multiple_of(4);
        let fits = |free: &BTreeMap<u64, u64>| {
            free.iter().find_map(|(&at, &n)| {
                let start = at.next_multiple_of(align);
                (start + len <= at + n).then_some((at, n, start))
            })
        };
        let found = self.chunks.iter().enumerate().find_map(|(c, chunk)| fits(&chunk.3).map(|f| (c, f)));
        let (chunk, (at, n, start)) = match found {
            Some(found) => found,
            None => {
                let size = CHUNK.max((len + align).next_multiple_of(1 << 16));
                let (buffer, data) = host()?.shared_buffer(size)?;
                crate::host::name(&buffer, || format!("title views {size:#x}"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let free = BTreeMap::from([(0, size)]);
                self.chunks.push((buffer, data as usize, gpu, free));
                let c = self.chunks.len() - 1;
                (c, fits(&self.chunks[c].3)?)
            }
        };
        let (buffer, data, gpu, free) = &mut self.chunks[chunk];
        free.remove(&at);
        if start > at {
            free.insert(at, start - at);
        }
        if at + n > start + len {
            free.insert(start + len, at + n - start - len);
        }
        let slice = Slice { chunk, offset: start, len };
        Some((buffer.clone(), (*data + start as usize) as *mut u8, *gpu + start, slice))
    }

    /// A run goes back, joined to its free neighbours.
    fn give_back(&mut self, slice: Slice) {
        let Some((_, _, _, free)) = self.chunks.get_mut(slice.chunk) else { return };
        let (mut at, mut n) = (slice.offset, slice.len);
        if let Some((&before, &m)) = free.range(..at).next_back()
            && before + m == at
        {
            free.remove(&before);
            (at, n) = (before, n + m);
        }
        if let Some(m) = free.remove(&(at + n)) {
            n += m;
        }
        free.insert(at, n);
    }
}

/// Every host copy of title memory made so far (buffers, aliases, and windows).
/// Presented frames a copy goes unasked for before [`release_idle`] may
/// give it up.
const IDLE_FRAMES: u64 = 60;

/// Title addresses of copies [`release_idle`] gave up, to count those made
/// again (bounded: cleared when it grows past [`Released::CAP`]).
#[derive(Default)]
struct Released {
    starts: std::collections::HashSet<u64>,
    remade: u64,
}

impl Released {
    const CAP: usize = 1 << 16;

    fn remade(&mut self, start: u64) {
        if self.starts.remove(&start) {
            self.remade += 1;
        }
    }
}

static RELEASED: std::sync::LazyLock<Mutex<Released>> = std::sync::LazyLock::new(Mutex::default);

fn released() -> std::sync::MutexGuard<'static, Released> {
    RELEASED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`release_idle`] runs: `VICTORY_RELEASE_COPIES=0` turns it off.
fn release_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELEASE_COPIES").is_none_or(|v| v != "0"))
}

/// Whether `copy`, one of the copies of `[start, start + len)`, can go:
/// nothing but the table that found it and the page tables' own layouts
/// (`tables` of them) holds it, no submission's writes to it are still to
/// go back, and no view or list asked for it in [`IDLE_FRAMES`] frames.
/// A list that holds it, a heap slot made from it, a widened view of it or
/// a list still reading an older layout all hold it too, so it stays.
fn idle(copy: &Arc<Shadow>, tables: usize, frame: u64) -> bool {
    !copy.aliased
        // What shaders wrote there is nowhere else (`VICTORY_WC_NO_BACK`).
        && !copy.gpu_only.load(Ordering::Relaxed)
        && Arc::strong_count(copy) <= 1 + tables
        && frame.saturating_sub(copy.used.load(Ordering::Relaxed)) >= IDLE_FRAMES
        && copy.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// While the computer's memory runs low: gives up copies of title memory
/// no view or list asked for lately, the longest unasked first, until about
/// `want` bytes went (all such copies if fewer). A copy is made again, from
/// title memory, the next time a view or a list asks for it; until then
/// page tables stop naming it (the generation changes), and its memory goes
/// once the last layout naming it is rewritten. Host copies of title memory
/// grew to 7.6 GB in 20 minutes of the world on a 16 GB Mac, and none ever
/// went while the title kept its buffers. Returns the copies and bytes.
pub(crate) fn release_idle(frame: u64, want: u64) -> (usize, u64) {
    if want == 0 || !release_enabled() {
        return (0, 0);
    }
    let tables = crate::memory::tables();
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = buffers();
        let mut loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        /// Where a candidate is kept: a title buffer's entry or a loose window.
        enum Held {
            Buffer((u64, usize)),
            Loose((u64, u64)),
        }
        let mut candidates: Vec<(u64, u64, Held)> = map
            .iter()
            .filter_map(|(&key, e)| e.shadow.as_ref().map(|c| (Held::Buffer(key), c)))
            .chain(loose.iter().map(|(&key, c)| (Held::Loose(key), c)))
            .filter(|(_, c)| idle(c, tables, frame))
            .map(|(held, c)| (c.used.load(Ordering::Relaxed), c.len, held))
            .collect();
        candidates.sort_unstable_by_key(|&(used, ..)| used);
        let mut taken = 0;
        for (_, len, held) in candidates {
            if taken >= want {
                break;
            }
            let copy = match held {
                Held::Loose(key) => loose.remove(&key),
                Held::Buffer(key) => map.get_mut(&key).and_then(|e| e.shadow.take()),
            };
            if let Some(copy) = copy {
                taken += len;
                gone.push(copy);
            }
        }
        if !gone.is_empty() {
            changed();
        }
    }
    let (count, bytes) = (gone.len(), gone.iter().map(|c| c.len).sum::<u64>());
    if !gone.is_empty() {
        let mut r = released();
        if r.starts.len() > Released::CAP {
            r.starts.clear();
        }
        r.starts.extend(gone.iter().map(|c| c.start));
        tracing::info!(
            copies = gone.len(),
            mb = bytes / (1 << 20),
            made_again = r.remade,
            "host copies of title memory given up while memory is low"
        );
    }
    // The copies' buffers go with the last layout naming them, on the
    // thread that rewrites it; these references go now.
    drop(gone);
    (count, bytes)
}

pub(crate) fn all() -> Vec<Arc<Shadow>> {
    let mut all: Vec<Arc<Shadow>> = ALIASED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .cloned()
        .collect();
    all.extend(buffers_read().values().filter_map(|e| e.shadow.clone()));
    all.extend(LOOSE.lock().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = ALIASED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|s| (s.gpu, s.start, s.len))
        .collect();
    all.extend(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len))),
    );
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod parallel_copy_tests;
#[cfg(test)]
mod snapshot_bench;
#[cfg(test)]
mod widened_bench;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A shader's read mark of heap slot `slot` in the bitmap of shaders
    /// that use title memory (`memory`) or of the others.
    pub(crate) fn mark_read(memory: bool, slot: u32) {
        let b = bitmap(memory).expect("a host GPU");
        let bit = victory_shader::emit::VIEW_READS + slot;
        // SAFETY: a bit of the mapped bitmap; no submission runs (the caller
        // holds the submission lock).
        unsafe { *(b.data as *mut u32).add((bit / 32) as usize) |= 1 << (bit % 32) };
    }

    /// After a submission the host GPU ended, every lock word of the
    /// emulated 64-bit atomics is free again, and the written pages and read
    /// marks before them and the give-up count after them stay as they were
    /// (#240). The count is taken once.
    #[test]
    fn freeing_atomic_locks_keeps_pages_and_read_marks() {
        let dwords = (victory_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
        let first = (victory_shader::emit::ATOMIC_LOCKS_AT / 4) as usize;
        let end = first + victory_shader::emit::ATOMIC_LOCKS as usize;
        let mut words = vec![0xA5A5_A5A5u32; dwords];
        assert_eq!(
            free_locks(&mut words),
            victory_shader::emit::ATOMIC_LOCKS as usize,
            "every lock word counted as taken"
        );
        assert!(
            words[..first].iter().all(|&w| w == 0xA5A5_A5A5),
            "pages and read marks kept"
        );
        assert!(words[first..end].iter().all(|&w| w == 0), "every lock free");
        assert_eq!(words[end..], [0xA5A5_A5A5], "the give-up count kept");
        words[first + 7] = 1;
        assert_eq!(free_locks(&mut words), 1, "one lock left taken");
        assert_eq!(free_locks(&mut words), 0, "none the second time");
        assert_eq!(take_count(&mut words), 0xA5A5_A5A5, "the give-up count");
        assert_eq!(take_count(&mut words), 0, "taken once");
    }

    /// The title writes a constant under a range an earlier list of the
    /// submission declared as written by shaders: the refresh before the
    /// submission runs still brings it to the copy, a shader's write still
    /// goes back, and a title write made after the refresh is not undone.
    #[test]
    fn title_writes_under_a_busy_range_are_copied() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        // An earlier list declares all of it as written by shaders.
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert!(copy.update(p + PAGE + 16, 16) > 0, "the title's write is copied");
        assert_eq!(host(PAGE + 20), 0x55, "the title's constant reaches the copy");
        // The shaders run: one byte written. The title writes meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: a byte of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        copy.copy_back(p, len);
        // SAFETY: bytes of our pool.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa, "the shader's write goes back");
            assert_eq!(title(PAGE + 20).read_volatile(), 0x66, "the title's later write stays");
        }
        unregister(p, p as u64);
    }

    /// A copy may go only when nothing else holds it, no submission's writes
    /// to it wait to go back, and no view or list asked for it lately. (The
    /// local reference here stands in for one page table's layout.)
    #[test]
    fn only_an_unheld_settled_unasked_copy_is_idle() {
        let p = crate::watch::tests::pool(1);
        register(p, p as u64, PAGE as u64);
        let Some(copy) = find(p as u64, PAGE as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let asked = copy.used.load(Ordering::Relaxed);
        let later = asked + IDLE_FRAMES;
        assert!(!idle(&copy, 1, later - 1), "asked for lately");
        assert!(idle(&copy, 1, later), "unasked, unheld and settled");
        assert!(!idle(&copy, 0, later), "held by more than the tables");
        let held = copy.clone();
        assert!(!idle(&copy, 1, later), "a list holds it");
        drop(held);
        copy.writing(p, PAGE, false);
        assert!(!idle(&copy, 1, later), "a submission's writes are still to go back");
        copy.copy_back(p, PAGE);
        assert!(idle(&copy, 1, later), "settled again");
        copy.used.store(later, Ordering::Relaxed);
        assert!(!idle(&copy, 1, later), "asked for again");
        unregister(p, p as u64);
    }

    /// The same where title memory is not tracked (what Rosetta gets for
    /// all of it): the title's constant under the busy range still reaches
    /// the copy, and copy-back still tells the shader's write from it.
    #[test]
    fn untracked_title_writes_under_a_busy_range_are_copied() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let len = 2 * PAGE;
        // Private memory without write watching is not the runtime's.
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(p != 0);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU here
        };
        assert!(copy.tracked.is_none(), "plain private memory is not tracked");
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        // The refresh below crosses an earlier snapshot fragment. Both busy
        // declarations must use the refreshed bytes as their baseline.
        copy.writing(p + PAGE + 18, 4, false);
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert_eq!(copy.update(p + PAGE + 16, 16), 16, "the busy range is copied");
        assert_eq!(host(PAGE + 20), 0x55, "the title's constant reaches the copy");
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: our allocation; the CPU writes again after the refresh.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        // Only the word the shader changed goes back (`changed_runs`).
        assert_eq!(copy.copy_back(p, len), 4, "the shader's word goes back");
        assert_eq!(copy.copy_back(p + PAGE + 18, 4), 0, "no GPU write here");
        // SAFETY: bytes of our allocation.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa, "the shader's write goes back");
            assert_eq!(title(PAGE + 20).read_volatile(), 0x66, "the later title write stays");
        }
        drop(copy);
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A title buffer over a pool and, after it, a plain allocation (memory
    /// that is not the runtime's): the pool is tracked and guarded; the
    /// plain allocation's bytes are copied at each use and never guarded,
    /// so a value the title keeps there reaches the copy, and again after
    /// the title changes it.
    #[test]
    fn bytes_off_the_runtimes_memory_are_copied_at_each_use() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(q as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let word = (plain + 64) as *mut u32;
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a word of our plain allocation.
        unsafe { word.write_volatile(0x1234) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x1234]);
        assert!(!copy.clean(), "never clean: part of it is not tracked");
        // SAFETY: as above.
        unsafe { word.write_volatile(0x5678) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x5678], "the title's change reaches the copy");
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(plain), PAGE_READWRITE, "the plain allocation is not");
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// A busy range over a tracked pool page and the plain allocation after
    /// it still takes the title's changes on the plain page. The refresh is
    /// asked for both one changed dword and a view wider than the copy.
    #[test]
    fn untracked_title_writes_under_a_mixed_busy_range_are_copied() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(
                            q as *const _,
                            PAGE,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let tracked = copy.tracked.as_ref().expect("the pool page is tracked");
        assert_eq!(tracked.untracked(pool, pool + len), [(plain, plain + PAGE)]);
        assert!(!copy.clean(), "the plain page is always refreshed");
        let word = (plain + 64) as *mut u32;
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { word.write_volatile(0x1234_5678) };
        assert_eq!(
            copy.update(pool, len),
            len,
            "the initial contents reach the copy"
        );
        assert_eq!(copy.read_host(word as u64, 1), [0x1234_5678]);
        // An earlier list declares the whole mixed range as written by shaders.
        copy.writing(pool, len, false);
        // SAFETY: a dword of our plain allocation.
        unsafe { word.write_volatile(0x90ab_cdef) };
        assert_eq!(copy.update(word as usize, 4), 4, "the busy dword is copied");
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0x90ab_cdef],
            "the title's dword reaches the copy"
        );
        // SAFETY: as above.
        unsafe { word.write_volatile(0xfedc_ba09) };
        assert_eq!(
            copy.update(pool - 16, len + 32),
            PAGE,
            "a widened busy view takes the plain page"
        );
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0xfedc_ba09],
            "the later dword reaches the copy too"
        );
        assert_eq!(
            copy.copy_back(pool, len),
            0,
            "the refreshed copy holds no shader write"
        );
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// Runs of the shared buffers start a whole number of elements (and of
    /// 256 bytes) in, do not overlap, and join again when given back.
    #[test]
    fn arena_runs_are_aligned_to_their_elements_and_join_again() {
        if host().is_none() {
            return; // no host GPU here
        }
        let mut arena = Arena::default();
        let (_, _, _, a) = arena.take(100, 456).unwrap();
        let (_, _, _, b) = arena.take(5000, 16).unwrap();
        let (_, _, _, c) = arena.take(4, 4).unwrap();
        assert!(a.offset % 456 == 0 && a.offset % 256 == 0 && b.offset % 256 == 0);
        let mut runs = [a, b, c].map(|s| (s.offset, s.offset + s.len));
        runs.sort_unstable();
        assert!(runs.windows(2).all(|w| w[0].1 <= w[1].0), "{runs:?}");
        for s in [b, a, c] {
            arena.give_back(s);
        }
        assert_eq!(arena.chunks.len(), 1);
        assert_eq!(arena.chunks[0].3.len(), 1, "one free run again");
        // Larger than a buffer: one of its own.
        let (_, _, _, d) = arena.take(CHUNK + 1, 4).unwrap();
        assert_eq!((arena.chunks.len(), d.chunk), (2, 1));
    }

    /// Four threads ask for `key`'s exact copy at once (outside the lock:
    /// each makes its copy only once all of them missed).
    fn ask_at_once(key: (u64, u64, u64), outside: bool) -> Vec<(Arc<Shadow>, Got)> {
        const THREADS: usize = 4;
        let start = Arc::new(std::sync::Barrier::new(THREADS));
        let missed = Arc::new(std::sync::Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let (start, missed) = (start.clone(), missed.clone());
                std::thread::spawn(move || {
                    WHILE_MAKING.with(|w| {
                        *w.borrow_mut() = Some(Box::new(move || {
                            missed.wait();
                        }))
                    });
                    start.wait();
                    exact_as(key.0, key.1, key.2, outside).expect("a copy")
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    }

    /// Threads asking at once for the copy of one view off its copy's
    /// elements all get one copy. Under `EXACT` the first makes it and the
    /// others find it; made outside the lock (`VICTORY_EXACT_OUTSIDE`) each
    /// thread that missed makes its own, the first put in is the key's and
    /// the others go back. Once it died, the key gets a new one.
    #[test]
    fn threads_asking_at_once_for_a_views_exact_copy_get_one_copy() {
        if host().is_none() {
            return; // no host GPU here
        }
        // Write-watched memory: the copies track their page.
        let p = crate::watch::tests::pool(1) as u64;
        for (at, outside) in [(100, false), (104, true)] {
            // Four 456-byte elements at a ring position.
            let key = (p + at, 4 * 456, 456);
            let got = ask_at_once(key, outside);
            let count = |kind: Got| got.iter().filter(|(_, g)| *g == kind).count();
            let expected = if outside { (0, 1, 3) } else { (3, 1, 0) };
            assert_eq!((count(Got::Found), count(Got::Made), count(Got::Lost)), expected, "outside {outside}");
            let first = got[0].0.clone();
            assert!(got.iter().all(|(s, _)| Arc::ptr_eq(s, &first)), "every caller has the key's copy");
            assert_eq!(Arc::strong_count(&first), got.len() + 1, "the copies given back are gone");
            let again = exact_as(key.0, key.1, key.2, outside).expect("a copy");
            assert!(again.1 == Got::Found && Arc::ptr_eq(&again.0, &first), "found while it lives");
            let gone = Arc::downgrade(&first);
            drop((got, first, again));
            assert!(gone.upgrade().is_none(), "released with its callers");
            assert_eq!(exact_as(key.0, key.1, key.2, outside).map(|(_, g)| g), Some(Got::Made), "made again");
        }
    }

    /// With `VICTORY_EXACT_KEEP`, an exact copy just made or given up by a
    /// slot is held for `keep_frames` presented frames: asked for again in
    /// that time it is found, not made; once its time is up it goes. With the
    /// switch off, what is held goes too.
    #[test]
    fn exact_copies_given_up_are_held_for_a_few_frames_with_the_keep_switch() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1) as u64;
        KEEP_EXACT_HERE.with(|k| k.set(Some(true)));
        KEEP_FRAME_HERE.with(|f| f.set(Some(1000)));
        let key = (p + 200, 2 * 456, 456);
        let (copy, got) = exact_as(key.0, key.1, key.2, false).expect("a copy");
        assert_eq!(got, Got::Made);
        let first = Arc::downgrade(&copy);
        // Given up by its slot (its last holder): held.
        let mut expired = Vec::new();
        retain_exact(copy, &mut expired);
        assert!(expired.is_empty() && first.upgrade().is_some(), "held while its time lasts");
        let (again, got) = exact_as(key.0, key.1, key.2, false).expect("a copy");
        assert!(got == Got::Found && Arc::ptr_eq(&again, &first.upgrade().unwrap()), "found, not made again");
        drop(again);
        // Past its time: the next copy held lets it go.
        KEEP_FRAME_HERE.with(|f| f.set(Some(1000 + keep_frames() + 1)));
        let (second, got) = exact_as(p + 4096, 456, 456, false).expect("a copy");
        assert_eq!(got, Got::Made);
        let later = Arc::downgrade(&second);
        retain_exact(second, &mut expired);
        drop(expired);
        assert!(first.upgrade().is_none(), "gone once its time is up");
        assert!(later.upgrade().is_some(), "the later one is held");
        // Switch off: given up now, and what is held goes.
        KEEP_EXACT_HERE.with(|k| k.set(Some(false)));
        let (third, _) = exact_as(p + 8192, 456, 456, false).expect("a copy");
        let off = Arc::downgrade(&third);
        let mut expired = Vec::new();
        retain_exact(third, &mut expired);
        drop(expired);
        assert!(off.upgrade().is_none() && later.upgrade().is_none(), "nothing held with the switch off");
        assert!(!KEEPING.load(Ordering::Acquire));
        KEEP_EXACT_HERE.with(|k| k.set(None));
        KEEP_FRAME_HERE.with(|f| f.set(None));
    }

    /// Ranges shaders write far apart are kept apart (not the copy between
    /// them); what the GPU wrote goes back once, whichever overlapping
    /// ranges declared it, and nothing else does.
    #[test]
    fn snapshots_cover_the_declared_ranges_and_writes_go_back_once() {
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        copy.update(p, len);
        let bytes = |s: &Shadow| s.before.lock().unwrap().len();
        copy.writing(p + 16, 64, false);
        copy.writing(p + 3 * PAGE, 100, false);
        assert_eq!(bytes(&copy), 164, "two segments");
        copy.writing(p + PAGE + 4, 4, false);
        copy.writing(p + PAGE, 2 * PAGE, false);
        copy.writing(p + PAGE, PAGE, false);
        copy.writing(p + 80, 8, false);
        assert_eq!(bytes(&copy), 72 + 2 * PAGE + 100, "no bytes captured twice");
        // The GPU writes inside two ranges.
        copy.write_host((p + 20) as u64, &[1, 2, 3]);
        copy.write_host((p + PAGE + 5) as u64, &[9]);
        // Only the words the GPU changed go back (`changed_runs`).
        assert_eq!(copy.copy_back(p + 16, 64), 4, "the changed word of the range's part");
        assert_eq!(copy.copy_back(p + PAGE, 2 * PAGE), 4, "the piece's changed word");
        assert_eq!(copy.copy_back(p + PAGE, PAGE), 0, "compared once");
        assert_eq!(copy.copy_back(p + PAGE + 4, 4), 0, "the copied bytes agree");
        assert_eq!(copy.copy_back(p + 3 * PAGE, 100), 0);
        assert_eq!(copy.copy_back(p + 80, 8), 0);
        // SAFETY: our pool.
        let title = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!([title(p + 20), title(p + 21), title(p + 22), title(p + PAGE + 5)], [1, 2, 3, 9]);
        assert_eq!(bytes(&copy), 0, "the snapshot goes with the last range");
        unregister(p, p as u64);
    }

    /// From ScarlettMac 4921b7e6 (`VICTORY_SYNC_EPOCH`): a range is
    /// [`Shadow::synced`] only while [`Shadow::update`] of it would copy
    /// nothing. A page the title wrote, a kernel write under way, and a
    /// range shaders may write each make it due; a refresh or a copy-back
    /// makes it synced again.
    #[test]
    fn a_range_no_page_of_changed_since_it_was_taken_is_synced() {
        let len = 2 * PAGE;
        let p = crate::watch::tests::pool(2);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU here
        };
        // A new copy has every page changed: the first refresh takes them.
        assert!(!copy.synced(p, len), "nothing is taken yet");
        assert_eq!(copy.update(p, len), len, "the first refresh copies it whole");
        assert!(copy.synced(p, len), "taken: refreshing it again copies nothing");
        assert_eq!(copy.update(p, len), 0, "and so it does");
        assert!(copy.synced(p + PAGE, 8), "a range of it too");
        // SAFETY: a byte of our pool; the page's guard takes the write.
        unsafe { (p as *mut u8).add(PAGE + 8).write_volatile(0x5a) };
        assert!(!copy.synced(p, len), "the page the title wrote is due again");
        assert!(!copy.synced(p + PAGE + 100, 1), "so is any range on it");
        assert!(copy.synced(p, PAGE), "the page it did not write is not");
        assert_eq!(copy.update(p, len), PAGE, "its page is copied");
        assert_eq!(copy.read_host(p as u64 + PAGE as u64 + 8, 1)[0] & 0xff, 0x5a);
        assert!(copy.synced(p, len), "taken again: synced again");
        // A write the guards do not see is under way: due while it lasts,
        // and after it.
        let writing = crate::watch::writing(p + 16, 4);
        assert!(!copy.synced(p, 32), "a kernel write is under way");
        drop(writing);
        assert!(!copy.synced(p, 32), "the kernel wrote it");
        assert_eq!(copy.update(p, len), PAGE);
        assert!(copy.synced(p, len));
        // Shaders may write it: never left out while they may.
        copy.writing(p, len, false);
        assert!(!copy.synced(p, len), "a range shaders may write");
        copy.copy_back(p, len);
        assert!(copy.synced(p, len), "the title's again once its shaders are done");
        assert_eq!(copy.update(p, len), 0);
        // Outside the copy, nothing is synced.
        assert!(!copy.synced(p + len, 8));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// Publishing a widened view cannot miss a source update that runs while
    /// its first copy is being made.
    #[test]
    fn widened_publication_serializes_with_source_updates() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);

        let ready = Arc::new(std::sync::Barrier::new(3));
        let resume = Arc::new(std::sync::Barrier::new(2));
        WIDENED_AFTER_REFRESH
            .lock()
            .unwrap()
            .push((p as u64, (ready.clone(), resume.clone())));
        let started = Arc::new(AtomicBool::new(false));
        let making = copy.clone();
        let constructor = std::thread::spawn(move || making.widened(p as u64, len as u64, 1));
        let updating = copy.clone();
        let update_started = started.clone();
        let updater = {
            let ready = ready.clone();
            std::thread::spawn(move || {
                ready.wait();
                update_started.store(true, Ordering::Release);
                let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
                // SAFETY: one 12-byte element of our pool page.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        changed.as_ptr().cast::<u8>(),
                        (p + 12) as *mut u8,
                        12,
                    )
                };
                updating.update(p, len)
            })
        };
        ready.wait();
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Without the source lock the update finishes here; with it, the
        // updater waits until construction publishes and releases the lock.
        std::thread::sleep(std::time::Duration::from_millis(20));
        resume.wait();
        let widened = constructor.join().unwrap().expect("a widened view");
        assert!(updater.join().unwrap() > 0, "the source update runs");
        WIDENED_AFTER_REFRESH
            .lock()
            .unwrap()
            .retain(|(start, _)| *start != p as u64);
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 1006, 2006, 3006,
                1, 1009, 2009, 3009, 1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A widened view follows GPU-written bytes when the computed-memory
    /// copy-back path puts the normal shadow's page into title memory.
    #[test]
    fn widened_views_follow_computed_copy_back_pages() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        let widened = copy.widened(p as u64, len as u64, 1).expect("a widened view");
        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of the mapped shadow, as a GPU write.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), copy.data.add(12), 12)
        };
        assert!(copy.copy_back_page(p) > 0, "the GPU-written page goes back");
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 1006, 2006, 3006,
                1, 1009, 2009, 3009, 1,
            ]
        );
        let same = [0x4444_4444, 0x5555_5555, 0x6666_6666];
        // SAFETY: title memory and its mapped shadow already hold the same
        // GPU-written element, so copy-back takes its zero-write early return.
        unsafe {
            std::ptr::copy_nonoverlapping(same.as_ptr().cast::<u8>(), (p + 24) as *mut u8, 12);
            std::ptr::copy_nonoverlapping(same.as_ptr().cast::<u8>(), copy.data.add(24), 12);
        }
        assert_eq!(copy.copy_back_page(p), 0, "title memory already matches");
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 0x4444_4444,
                0x5555_5555, 0x6666_6666, 1, 1009, 2009, 3009, 1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A widened view follows GPU-written bytes that stay in the normal
    /// shadow for the next submission instead of going back to title memory.
    #[test]
    fn widened_views_follow_kept_gpu_writes() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        let widened = copy.widened(p as u64, len as u64, 1).expect("a widened view");
        copy.writing(p, len, false);
        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of the mapped shadow, as a GPU write.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), copy.data.add(12), 12)
        };
        copy.keep_writes(p, len);
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 1006, 2006, 3006,
                1, 1009, 2009, 3009, 1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A write through a distinct exact shadow patches the touched bytes of
    /// a widened element even when that shadow does not hold all 12 bytes.
    #[test]
    fn widened_views_patch_partial_elements_from_another_shadow() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(48).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 48);
        // SAFETY: the parent shadow's 48 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 48) };

        let (writer_buffer, writer_data) = host.shared_buffer(16).unwrap();
        // SAFETY: a live buffer.
        let writer_gpu = unsafe { writer_buffer.GetGPUVirtualAddress() };
        let writer = Shadow::new(writer_buffer, writer_data, writer_gpu, start + 9, 15);
        let changed: [u8; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // SAFETY: the exact shadow's bytes, standing in for an unaligned UAV write.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), writer_data, 15) };
        let (overlap_buffer, overlap_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let overlap_gpu = unsafe { overlap_buffer.GetGPUVirtualAddress() };
        let overlap = Shadow::new(overlap_buffer, overlap_data, overlap_gpu, start + 10, 10);
        let overlaid: [u8; 10] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110];
        // SAFETY: the second exact shadow's bytes.
        unsafe { std::ptr::copy_nonoverlapping(overlaid.as_ptr(), overlap_data, 10) };

        let widened = parent.widened(start, 48, 1).expect("a widened view");
        let list = host.new_list().unwrap();
        let writes = [
            (writer, start as usize + 9, 15),
            (overlap, start as usize + 10, 10),
        ];
        assert!(crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new())
        .is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(8),
            [0, 0, 0x6665_0100, 1, 0x6a69_6867, 0x6e6d_6c6b, 0x0f0e_0d0c, 1]
        );

    }

    /// Partial patches through different exact shadows compose across
    /// barriers instead of resetting earlier widened-only bytes.
    #[test]
    fn widened_views_compose_patches_across_barriers() {
        use windows::core::Interface;

        if host().is_none() {
            return;
        }
        let host = host().unwrap();
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 12);
        // SAFETY: the parent shadow's 12 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 12) };
        let widened = parent.widened(start, 12, 1).expect("a widened view");

        let (first_buffer, first_data) = host.shared_buffer(8).unwrap();
        // SAFETY: a live buffer.
        let first_gpu = unsafe { first_buffer.GetGPUVirtualAddress() };
        let first = Shadow::new(first_buffer, first_data, first_gpu, start + 2, 4);
        let first_bytes = [1u8, 2, 3, 4];
        // SAFETY: the first exact shadow's four bytes.
        unsafe { std::ptr::copy_nonoverlapping(first_bytes.as_ptr(), first_data, 4) };
        let list = host.new_list().unwrap();
        let writes = [(first.clone(), start as usize + 2, 4)];
        assert!(crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new())
        .is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(widened.read_host(4), [0x0201_0000, 0x0000_0403, 0, 1]);

        let (second_buffer, second_data) = host.shared_buffer(8).unwrap();
        // SAFETY: a live buffer.
        let second_gpu = unsafe { second_buffer.GetGPUVirtualAddress() };
        let second = Shadow::new(second_buffer, second_data, second_gpu, start + 6, 4);
        let second_bytes = [5u8, 6, 7, 8];
        // SAFETY: the second exact shadow's four bytes.
        unsafe { std::ptr::copy_nonoverlapping(second_bytes.as_ptr(), second_data, 4) };
        let list = host.new_list().unwrap();
        let writes = [
            (first, start as usize + 2, 4),
            (second, start as usize + 6, 4),
        ];
        let ready = std::collections::HashSet::from([widened.buffer.as_raw() as usize]);
        assert!(crate::widened::sync(&list, &writes[..1], &writes[1..], &ready).is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(widened.read_host(4), [0x0201_0000, 0x0605_0403, 0x0000_0807, 1]);
    }

    /// A shadow of `len` bytes at title address `start`, on a buffer of its
    /// own (no title memory behind it).
    fn loose_shadow(start: u64, len: u64) -> Arc<Shadow> {
        let (buffer, data) = host().unwrap().shared_buffer(len).unwrap();
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Shadow::new(buffer, data, gpu, start, len)
    }

    /// mac (`VICTORY_WIDENED_IN_PLACE=1`, from VIctory-macOS #520): the
    /// world's lists keep tens of thousands of widened writes and meet
    /// hundreds of barriers a frame. In place, each barrier takes the writes
    /// since the last one into the list's history without copying it, and
    /// the buffers stay with the list from barrier to barrier and from one
    /// use to the next, so a list used again the same way grows none of them.
    #[test]
    fn widened_writes_in_place_keep_their_buffers_across_barriers_and_uses() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        // A widened view (so barriers widen), and a copy UAVs write that it
        // does not overlap (no widening work, only the bookkeeping).
        let parent = loose_shadow(0x1000, 48);
        let _widened = parent.widened(0x1000, 48, 1).expect("a widened view");
        let written = loose_shadow(0x10_0000, 0x1000);
        let list = host.new_list().unwrap();
        const WRITES: usize = 20_000;
        let mut kept = None;
        for round in 0..2 {
            let mut pointers = Vec::new();
            for barrier in 1..=3 {
                for i in 0..WRITES {
                    list.mark_widened_write(&written, 0x10_0000 + (i * 8) % 0x1000, 8);
                }
                list.sync_widened_in_place();
                let (history, at, writes, waiting) = list.widened_state();
                if history.is_empty() {
                    return; // not under Wine, or the widening pass cannot run here
                }
                assert_eq!(history.len(), barrier * WRITES, "every write in the history");
                assert!(!waiting, "nothing left for the next barrier");
                pointers.push((at, writes));
            }
            // The new writes' buffer serves every barrier.
            assert!(pointers.iter().all(|p| p.1 == pointers[0].1), "round {round}");
            if let Some(kept) = kept {
                assert!(pointers.iter().all(|&p| p == kept), "the second use grows nothing");
            }
            kept = Some(pointers[2]);
            list.close();
            list.reset();
        }
    }

    /// mac: in place and copied, barriers after heap-writing draws and a
    /// write leave the same history, in the same order (a heap's ranges once
    /// a barrier, at its last event, VIctory-macOS #469), and the in-place
    /// one leaves nothing for the next barrier.
    #[test]
    fn widened_histories_are_the_same_in_place_and_copied() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        let parent = loose_shadow(0x3000, 48);
        let _widened = parent.widened(0x3000, 48, 1).expect("a widened view");
        let written = loose_shadow(0x20_0000, 0x1000);
        let viewed = Arc::new(crate::bindless::Viewed::default());
        viewed.add_unordered(&written, 0x20_0000, 0x100);
        viewed.add_unordered(&written, 0x20_0800, 0x100);
        let histories: Vec<_> = [false, true]
            .into_iter()
            .map(|in_place| {
                let list = host.new_list().unwrap();
                for _ in 0..2 {
                    list.mark_widened_heap(&viewed);
                    list.mark_widened_write(&written, 0x20_0400, 16);
                    list.mark_widened_heap(&viewed);
                    if in_place {
                        list.sync_widened_in_place();
                    } else {
                        list.sync_widened();
                    }
                }
                let (history, _, _, waiting) = list.widened_state();
                assert!(!in_place || !waiting, "nothing left for the next barrier");
                list.close();
                history
            })
            .collect();
        if histories[0].is_empty() {
            return; // not under Wine
        }
        assert_eq!(histories[0], histories[1]);
        let barrier = [(0x20_0400, 16), (0x20_0000, 0x100), (0x20_0800, 0x100)];
        assert_eq!(histories[0], [barrier, barrier].concat());
    }

    /// An element-aligned shadow that starts after the widened view cannot
    /// back the direct source root SRV; it must use the composed patch path.
    #[test]
    fn widened_views_patch_an_aligned_later_shadow() {
        if host().is_none() {
            return;
        }
        let host = host().unwrap();
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(24).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 24);
        // SAFETY: the parent shadow's 24 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 24) };
        let widened = parent.widened(start, 24, 1).expect("a widened view");

        let (later_buffer, later_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let later_gpu = unsafe { later_buffer.GetGPUVirtualAddress() };
        let later = Shadow::new(later_buffer, later_data, later_gpu, start + 12, 12);
        let changed: [u8; 12] = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
        // SAFETY: the later shadow's one element.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), later_data, 12) };
        let list = host.new_list().unwrap();
        let writes = [(later, start as usize + 12, 12)];
        assert!(crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new())
        .is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(8),
            [0, 0, 0, 1, 0x1817_1615, 0x1c1b_1a19, 0x201f_1e1d, 1]
        );
    }

    /// Pages shaders marked (`copy_back_marks`, `victory_shader::emit`
    /// "Write marks") go back by the bytes the GPU changed. The title writes
    /// a marked page after the copy took it (the guard saves its bytes from
    /// before) and a page nobody marked: the shader's byte and the title's
    /// both stay in the first; the second keeps the title's, and the copy's
    /// byte there (no mark) is not put back. The bits are cleared.
    #[test]
    fn marked_pages_go_back_by_the_bytes_the_gpu_changed() {
        let p = crate::watch::tests::pool(3);
        let len = 3 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(b)) = (find(p as u64, len as u64), bitmap(false)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        assert_eq!(copy.mark_entry(p as u64 + PAGE as u64 + 8), Some((base as u32 + 1, 8)));
        copy.update(p, len);
        copy.writing(p, len, true);
        assert_eq!(copy.before.lock().unwrap().len(), 0, "no snapshot");
        // The shaders write a byte in each page; the title writes pages 1
        // and 2 meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 20) as u64, &[0xbb]);
        copy.write_host((p + 2 * PAGE + 30) as u64, &[0xcc]);
        let title = |at: usize| (p + at) as *mut u8;
        // SAFETY: (title writes and reads below) bytes of our pool.
        unsafe {
            title(PAGE + 40).write_volatile(0x11);
            title(2 * PAGE + 50).write_volatile(0x22);
        }
        // The shaders marked pages 0 and 1. The bitmap is shared: held as a
        // submission holds it, or another test's copy-back (or submission)
        // can take these bits and put the pages back after the reads below.
        let quiet = host().and_then(|h| h.quiet());
        let bits = b.data as *mut u32;
        for n in [base, base + 1] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *bits.add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], false);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { title(at).read_volatile() };
        assert_eq!(read(10), 0xaa, "the shader's byte, page 0");
        assert_eq!((read(PAGE + 20), read(PAGE + 40)), (0xbb, 0x11), "both writers' bytes, page 1");
        assert_eq!((read(2 * PAGE + 30), read(2 * PAGE + 50)), (0, 0x22), "page 2 not marked");
        // SAFETY: dwords of the mapped bitmap.
        let left: u32 = (base / 32..=(base + 1) / 32).map(|w| unsafe { *bits.add(w) }).fold(0, |a, w| a | w);
        assert_eq!(left, 0, "bits cleared");
        drop(quiet);
        assert_eq!(copy.copy_back(p, len), 0, "nothing kept to compare");
        unregister(p, p as u64);
    }

    /// `VICTORY_WC_NO_BACK`: a page shaders marked in a copy of
    /// write-combined title memory does not go back. Title memory keeps its
    /// bytes, the copy keeps the shader's, the bit is cleared, and the page
    /// is counted. The same copy without the switch puts the byte back.
    #[test]
    fn marked_pages_of_a_kept_copy_stay_in_it() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        title_memory_write_combined(p, len);
        register(p, p as u64, len as u64);
        let (Some(copy), Some(b)) = (find(p as u64, len as u64), bitmap(false)) else {
            write_combined_freed(p, len);
            unregister(p, p as u64);
            return; // no host GPU here
        };
        WC_FOR_TESTS.with(|w| w.set(Some(0)));
        assert!(copy.keeps_gpu_writes(), "tracked, write-combined, big enough");
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        copy.update(p, len);
        copy.write_host((p + 10) as u64, &[0xaa]);
        // Held as a submission holds the bitmap (as in the tests above).
        let quiet = host().and_then(|h| h.quiet());
        let bits = b.data as *mut u32;
        // SAFETY: a dword of the mapped bitmap.
        unsafe { *bits.add(base / 32) |= 1 << (base % 32) };
        let counted = WC_MARKED.load(Ordering::Relaxed);
        copy_back_marks(&[], false);
        // SAFETY: a byte of our pool.
        let read = || unsafe { ((p + 10) as *const u8).read_volatile() };
        assert_eq!(read(), 0, "the title's byte stays");
        assert_eq!(copy.read_host((p + 8) as u64, 1)[0], 0x00aa_0000, "the copy keeps the shader's");
        // SAFETY: a dword of the mapped bitmap.
        assert_eq!(unsafe { *bits.add(base / 32) } & 1 << (base % 32), 0, "bit cleared");
        assert!(WC_MARKED.load(Ordering::Relaxed) > counted, "counted");
        // Without the switch the same mark puts the byte back.
        WC_FOR_TESTS.with(|w| w.set(None));
        if !wc_no_back() {
            // SAFETY: as above.
            unsafe { *bits.add(base / 32) |= 1 << (base % 32) };
            copy_back_marks(&[], false);
            assert_eq!(read(), 0xaa, "the shader's byte back");
        }
        drop(quiet);
        write_combined_freed(p, len);
        unregister(p, p as u64);
    }

    #[test]
    fn marked_writeback_copies_adjacent_pages_and_keeps_gaps_and_edges() {
        let Some(host) = host() else {
            return;
        };
        let base = crate::watch::tests::pool(4);
        let start = base + 32;
        let end = base + 4 * PAGE - 32;
        let len = end - start;
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, start as u64, len as u64);
        assert!(copy.marked(), "the title allocation is tracked");
        // SAFETY: a private allocation of four pages, untouched by the GPU.
        unsafe { (base as *mut u8).write_bytes(0x11, 4 * PAGE) };
        copy.update(start, len);
        let changed = [(start, 0xaa), (base + PAGE, 0xbb), (end - 1, 0xcc)];
        for (at, byte) in changed {
            copy.write_host(at as u64, &[byte]);
        }

        let pages = [base, base + PAGE, base + 2 * PAGE, base + 3 * PAGE];
        // One changed word in each of three pages (`changed_runs`).
        assert_eq!(copy.copy_back_marked(&pages), 12);
        // SAFETY: all sampled addresses lie inside our allocation.
        let read = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for (at, byte) in changed {
            assert_eq!(read(at), byte);
        }
        for at in [start - 1, base + 2 * PAGE, end] {
            assert_eq!(read(at), 0x11);
        }
        assert_eq!(copy.copy_back_marked(&pages), 0);
        drop(copy);
        crate::watch::tests::free(base);
    }

    /// `VICTORY_PROTECT_OWN`: the words shaders changed in marked pages go
    /// back through the runtime's own view of the section, all at once. The
    /// title's view shows them, its guards stay with no protection call, the
    /// copy is clean after, and a title write still faults into the guards.
    #[test]
    fn marked_writeback_through_the_runtimes_own_view_keeps_the_guards() {
        use crate::watch::tests::{Narrowed, protect_calls, section_views};
        let Some(host) = host() else {
            return;
        };
        let len = 2 * PAGE;
        let (own, title) = section_views(2);
        crate::watch::title_memory_shown_from(title, len, own);
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, title as u64, len as u64);
        assert!(copy.marked(), "the view is tracked");
        // SAFETY: the title's view of the test's section, not guarded yet.
        unsafe { (title as *mut u8).write_bytes(0x11, len) };
        copy.update(title, len);
        assert!(crate::watch::read_only(title) && crate::watch::read_only(title + PAGE), "taken: guarded");
        copy.write_host((title + 8) as u64, &[0xaa]);
        copy.write_host((title + PAGE + 64) as u64, &[0xbb]);
        let _on = Narrowed::new(&[crate::watch::Narrow::Own]);
        let calls = protect_calls();
        // One changed word in each page (`changed_runs`).
        assert_eq!(copy.copy_back_marked(&[title, title + PAGE]), 8);
        assert_eq!(protect_calls(), calls, "no protection call");
        // SAFETY: bytes of the title's view.
        let read = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!((read(title + 8), read(title + PAGE + 64)), (0xaa, 0xbb), "the shaders' bytes went back");
        assert_eq!((read(title + 7), read(title + 12), read(title + PAGE + 68)), (0x11, 0x11, 0x11));
        assert!(crate::watch::read_only(title) && crate::watch::read_only(title + PAGE), "guards stay");
        assert!(copy.clean(), "the copy holds what title memory holds");
        // SAFETY: a byte of the title's view: the guard faults.
        unsafe { ((title + 100) as *mut u8).write_volatile(5) };
        assert!(!copy.clean(), "a title write after is seen");
        drop(copy);
    }

    /// A page the title writes continuously rests unguarded, changed with
    /// no fault to say why: what shaders wrote in it still goes back, over
    /// both copy-back paths, again and again, and what the title wrote
    /// meanwhile stays.
    #[test]
    fn shaders_writes_in_a_resting_page_go_back_beside_the_titles() {
        let Some(host) = host() else {
            return;
        };
        let _policy = crate::watch::tests::Resting::new(
            std::time::Duration::from_secs(60),
            std::time::Duration::from_secs(60),
        );
        for computed in [false, true] {
            let p = crate::watch::tests::pool(1);
            let (buffer, data) = host.shared_buffer(PAGE as u64).unwrap();
            // SAFETY: a live D3D12 buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let copy = Shadow::new(buffer, data, gpu, p as u64, PAGE as u64);
            // SAFETY: bytes of our pool.
            let write = |at: usize, v: u8| unsafe { ((p + at) as *mut u8).write_volatile(v) };
            // SAFETY: as above.
            let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
            // Written after each of two takes: it rests.
            for k in 0..2 {
                copy.update(p, PAGE);
                write(0, k);
            }
            copy.update(p, PAGE);
            if !computed {
                copy.writing(p, PAGE, true);
            }
            let back = || {
                if computed {
                    copy.copy_back_page(p)
                } else {
                    copy.copy_back_marked(&[p])
                }
            };
            for round in 0..3u8 {
                let (gpu_at, title_at) = (1000 + usize::from(round), 2000 + usize::from(round));
                copy.write_host((p + gpu_at) as u64, &[0xaa]);
                write(title_at, 0x55);
                assert!(back() > 0, "computed {computed}, round {round}: the shaders' byte goes back");
                for r in 0..=usize::from(round) {
                    assert_eq!((read(1000 + r), read(2000 + r)), (0xaa, 0x55), "computed {computed}, round {round}");
                }
            }
            // Nothing written by the shaders: nothing goes back over the title's.
            write(3000, 0x77);
            back();
            assert_eq!(read(3000), 0x77, "computed {computed}");
            drop(copy);
            crate::watch::tests::free(p);
        }
    }

    /// Marks of shaders using title memory stay out of title memory while
    /// their results are held back, and are cleared; the other shaders'
    /// marks of the same submission go back.
    #[test]
    fn marks_of_shaders_using_title_memory_are_held_back() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(others), Some(memory)) = (find(p as u64, len as u64), bitmap(false), bitmap(true)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        copy.update(p, len);
        copy.writing(p, len, true);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        // Page 0 marked by another shader, page 1 by one using title memory.
        // Held as a submission holds the bitmaps (as in the test above).
        let quiet = host().and_then(|h| h.quiet());
        for (b, n) in [(others, base), (memory, base + 1)] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *(b.data as *mut u32).add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], true);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!((read(10), read(PAGE + 10)), (0xaa, 0), "page 1 held back");
        // SAFETY: a dword of the mapped bitmap.
        assert_eq!(unsafe { *(memory.data as *const u32).add((base + 1) / 32) } & 1 << ((base + 1) % 32), 0, "cleared");
        drop(quiet);
        unregister(p, p as u64);
    }

    /// What a frame withheld leaves every host copy of its memory at the
    /// frame's end (run textures9's shape): in frame N a program using title
    /// memory writes a record into the copies and the frame misses, so it
    /// stays out of title memory but in the copies for the GPU; in frame
    /// N+1, which misses nothing, a program reading the record must see
    /// title memory's bytes, not frame N's, in a title buffer's copy and in
    /// an inner buffer's copy of the same pages alike.
    #[test]
    fn what_a_frame_withholds_leaves_the_copies_at_its_end() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        // SAFETY: a byte of our pool.
        unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
        register(p, p as u64, len as u64);
        register(p + 1, p as u64, PAGE as u64);
        let (Some(outer), Some(inner)) = (find(p as u64, len as u64), find(p as u64 + 16, 16)) else {
            unregister(p + 1, p as u64);
            unregister(p, p as u64);
            return; // no host GPU here
        };
        assert!(!Arc::ptr_eq(&outer, &inner));
        let byte = |c: &Shadow| c.read_host(p as u64 + 16, 1)[0] & 0xff;
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
            c.writing(start as usize, n as usize, false);
            c.write_host(p as u64 + 16, &[0x22]);
            c.keep_writes(start as usize, n as usize);
        }
        crate::memory::drop_withheld(p + 16, 4);
        assert_eq!((byte(&outer), byte(&inner)), (0x22, 0x22), "frame N: the GPU's copies keep it");
        crate::memory::log_frame();
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
        }
        assert_eq!((byte(&outer), byte(&inner)), (0x11, 0x11), "frame N+1: title memory's bytes");
        // SAFETY: as above.
        assert_eq!(unsafe { ((p + 16) as *const u8).read_volatile() }, 0x11, "title memory untouched");
        unregister(p + 1, p as u64);
        unregister(p, p as u64);
    }

    /// A partial refresh of an armed page updates its saved bytes too (both
    /// under and beside a pending marked range): copy-back neither puts the
    /// refreshed byte back over a later title write nor drops a shader write
    /// back to the pre-fault value.
    #[test]
    fn partial_refresh_under_marked_range_updates_saved_bytes() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let write = |at: usize, v: u8| {
            // SAFETY: a byte of our pool.
            unsafe { ((p + at) as *mut u8).write_volatile(v) };
        };
        copy.update(p, len);
        // Arms both pages: page 0 is wholly busy; page 1 past +16 is free.
        copy.writing(p, PAGE + 16, true);
        for (at, v) in [(20, 0x55), (24, 0x44), (40, 0x11), (PAGE + 20, 0x55)] {
            write(at, v);
        }
        assert!(copy.update(p + 16, 16) > 0 && copy.update(p + PAGE + 16, 16) > 0);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + 24) as u64, &[0x00]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        write(20, 0x66);
        write(PAGE + 20, 0x77);
        copy.copy_back_marked(&[p]);
        copy.copy_back_marked(&[p + PAGE]);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!(
            [read(10), read(20), read(24), read(40)],
            [0xaa, 0x66, 0x00, 0x11]
        );
        assert_eq!([read(PAGE + 10), read(PAGE + 20)], [0xbb, 0x77]);
        copy.copy_back(p, PAGE + 16);
        unregister(p, p as u64);
    }

    /// Mark bits are handed out in runs and come back joined.
    #[test]
    fn mark_runs_are_reused_and_joined() {
        let mut m = Marks::default();
        assert_eq!((m.take(3), m.take(2)), (Some(0), Some(3)));
        m.give_back(0, 3);
        assert_eq!(m.take(1), Some(0), "first fit");
        m.give_back(3, 2);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&1, &4)], "3-4 joins the free 1-2");
        m.give_back(0, 1);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&0, &5)], "and 0 joins them");
        assert_eq!(m.take(5), Some(0));
        assert_eq!(pages(0x1_fff0, 0x20), 2, "a range across a page boundary");
        assert_eq!(pages(0x2_0000, 0x1_0000), 1);
    }

    const MIB: u64 = 1 << 20;

    fn entry(start: u64, len: u64) -> Entry {
        Entry {
            end: start + len,
            shadow: None,
        }
    }

    /// A 256 MiB parent with `children` 64 KiB buffers placed in its first
    /// part, as a heap's placed buffers.
    fn heap(base: u64, children: u64) -> BTreeMap<(u64, usize), Entry> {
        let mut map = BTreeMap::new();
        map.insert((base, 1), entry(base, 256 * MIB));
        for i in 0..children {
            map.insert((base + i * 0x10000, 100 + i as usize), entry(base + i * 0x10000, 0x10000));
        }
        map
    }

    #[test]
    fn a_parent_is_found_past_many_children() {
        let base = 0x10_0000_0000;
        let map = heap(base, 200);
        let span = 256 * MIB;
        // Past all 200 children (and the 64 entries looked at before).
        let at = base + 200 * 0x10000 + 0x100;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        let first_64 = map.range(..=(at, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= at + 16);
        assert!(first_64.is_none(), "the parent is more than 64 entries back");
        // Near the parent's end.
        let at = base + 256 * MIB - 16;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Inside a child: the child, the innermost.
        let at = base + 150 * 0x10000 + 8;
        assert_eq!(enclosing(&map, span, at, at + 8), Some((base + 150 * 0x10000, 250)));
        // Across two children: only the parent holds it.
        let at = base + 151 * 0x10000 - 8;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Past the parent, and before it.
        let at = base + 256 * MIB;
        assert_eq!(enclosing(&map, span, at, at + 1), None);
        assert_eq!(enclosing(&map, span, base - 16, base + 16), None);
        // Longer than any buffer: none, without looking.
        assert_eq!(enclosing(&map, span, base, base + span + 1), None);
        assert_eq!(enclosing(&map, 0, base, base + 1), None);
    }

    #[test]
    fn registered_buffers_widen_the_search() {
        // High above anything a test maps; resource numbers no live
        // resource has.
        let base = 0x7f00_0000_0000;
        let len = 512 * MIB;
        register(1, base, len);
        for i in 0..100u64 {
            register(2 + i as usize, base + i * 0x1000, 0x1000);
        }
        assert!(MAX_SPAN.load(Ordering::Relaxed) >= len);
        let at = base + len - 64;
        let found = enclosing(&buffers(), MAX_SPAN.load(Ordering::Relaxed), at, at + 64);
        for i in 0..100u64 {
            unregister(2 + i as usize, base + i * 0x1000);
        }
        unregister(1, base);
        assert_eq!(found, Some((base, 1)));
        assert!(buffers().range((base, 0)..=(base + len, usize::MAX)).next().is_none());
    }

    #[test]
    fn loose_windows_are_reused_for_ranges_inside_them() {
        let w = loose_window_bytes();
        let base = 0x20_0000_0000;
        let mut windows = BTreeMap::new();
        windows.insert((base, w), "first");
        // A range across the next two windows got one of its own.
        windows.insert((base + w, 2 * w), "spanning");
        let span = 2 * w;
        let find = |address: u64, len: u64| enclosing_window(&windows, span, address, address + len).copied();
        assert_eq!(find(base, 1), Some("first"));
        assert_eq!(find(base + w - 16, 16), Some("first"));
        // Inside the spanning window, also in its second half.
        assert_eq!(find(base + w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 2 * w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 3 * w - 8, 8), Some("spanning"));
        // Across the first window's end: none holds it whole.
        assert_eq!(find(base + w - 8, 16), None);
        // Past every window, before them, longer than any.
        assert_eq!(find(base + 3 * w, 1), None);
        assert_eq!(find(base - 8, 4), None);
        assert_eq!(find(base, 3 * w), None);
    }

    /// A range in one window, then a range across that window's end, which
    /// gets a window of its own over both (the first inside it): what the
    /// title writes reaches both copies, and what the GPU writes through
    /// the spanning one goes back to title memory and from there into the
    /// first at its next refresh. (Within one submission the two copies are
    /// apart, as any two copies of the same bytes are.)
    #[test]
    fn overlapping_windows_agree_through_title_memory() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let Some(h) = host() else {
            return;
        };
        // Held as a submission holds it (as in the mark tests above): writing
        // and copy_back share the bitmaps and the snapshots with every other
        // test's submission, which would otherwise interleave with them.
        let _quiet = h.quiet();
        let w = loose_window_bytes() as usize;
        // SAFETY: a fresh allocation, released below.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * w, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let b = p.next_multiple_of(w);
        let title = |at: usize| (b + at) as *mut u8;
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(w - 40).write_volatile(0x11) };
        let first = loose((b + w - 64) as u64, (b + w - 32) as u64).expect("a window");
        let spanning = loose((b + w - 16) as u64, (b + w + 16) as u64).expect("a window across the boundary");
        assert!(!Arc::ptr_eq(&first, &spanning));
        assert_eq!((first.start, first.len), (b as u64, w as u64));
        assert_eq!((spanning.start, spanning.len), (b as u64, 2 * w as u64), "the first lies inside it");
        let byte = |s: &Shadow, at: usize| s.read_host(((b + at) & !3) as u64, 1)[0].to_le_bytes()[(b + at) % 4];
        // The title writes: both copies take it at their refresh.
        // SAFETY: a byte of our allocation.
        unsafe { title(w - 40).write_volatile(0x22) };
        first.update(b + w - 64, 64);
        spanning.update(b + w - 64, 64);
        assert_eq!((byte(&first, w - 40), byte(&spanning, w - 40)), (0x22, 0x22));
        // A shader writes through the spanning copy; it goes back to title
        // memory, and the first copy takes it at its next refresh.
        spanning.writing(b + w - 64, 64, false);
        spanning.write_host((b + w - 40) as u64, &[0x33]);
        spanning.copy_back(b + w - 64, 64);
        // SAFETY: a byte of our allocation.
        let back = unsafe { title(w - 40).read_volatile() };
        assert_eq!(back, 0x33, "back in title memory");
        first.update(b + w - 64, 64);
        assert_eq!(byte(&first, w - 40), 0x33, "and in the first copy");
        {
            let mut loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            loose.retain(|&(s, _), _| s != b as u64);
            lookup_changed();
        }
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn loose_memory_must_be_committed() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // The null page and its guard area.
        assert!(loose(0, 16).is_none());
        assert!(loose(0x1000, 0x1010).is_none());
        assert!(loose(LOWEST_MAPPED - 1, LOWEST_MAPPED + 1).is_none());
        // Reserved, not committed.
        // SAFETY: a fresh reservation, released below.
        let p = unsafe { VirtualAlloc(std::ptr::null(), loose_window_bytes() as usize, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(p, 0);
        assert!(loose(p + 64, p + 128).is_none());
        // SAFETY: our reservation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // Too close to the top to round up to a window.
        assert!(loose(u64::MAX - 8, u64::MAX).is_none());
    }

    #[test]
    fn lookup_cache_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(lookup_cache_enabled_value(None));
        assert!(lookup_cache_enabled_value(Some(OsStr::new("1"))));
        assert!(lookup_cache_enabled_value(Some(OsStr::new(""))));
        assert!(!lookup_cache_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn lookup_cache_hits_and_invalidates_on_register_and_unregister() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 0x20000usize;
        // SAFETY: fresh committed range, freed below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let outer_id = 0x7001usize;
        let inner_id = 0x7002usize;
        register(outer_id, base, len as u64);
        let Some(outer) = find(base + 0x1000, 256) else {
            unregister(outer_id, base);
            // SAFETY: our allocation.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
            return;
        };
        let outer_hit = find(base + 0x1000, 256).expect("outer cache hit");
        assert!(Arc::ptr_eq(&outer, &outer_hit));

        // Registering an overlapping inner buffer without a shadow must invalidate
        // the cached outer hit on this thread.
        register(inner_id, base + 0x1000, 0x10000);
        let inner = find(base + 0x1000, 256).expect("inner shadow");
        assert!(!Arc::ptr_eq(&outer, &inner));

        // Unregistering the inner buffer restores the outer shadow.
        unregister(inner_id, base + 0x1000);
        let restored = find(base + 0x1000, 256).expect("restored outer shadow");
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
        // SAFETY: our allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn lookup_cache_invalidates_on_aliased_register_and_unregister() {
        let Some(h) = host() else { return };
        let Some((buffer, data)) = h.shared_buffer(0x10000) else { return };
        // SAFETY: live host buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let base = 0x7000_1000_0000u64;
        let outer_id = 0x7003usize;
        register(outer_id, base, 0x10000);
        let outer = find(base + 0x100, 64).expect("outer shadow");
        assert!(!outer.is_aliased());

        let aliased = Shadow::new_aliased(buffer, data, gpu, base, 0x10000);
        register_aliased(aliased.clone());
        let hit = find(base + 0x100, 64).expect("aliased shadow");
        assert!(hit.is_aliased());
        assert!(Arc::ptr_eq(&aliased, &hit));

        assert!(unregister_aliased(base));
        let restored = find(base + 0x100, 64).expect("restored outer shadow");
        assert!(!restored.is_aliased());
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
    }

    #[test]
    fn lookup_cache_does_not_keep_released_shadow_alive() {
        let base = 0x7000_2000_0000u64;
        let id = 0x7004usize;
        register(id, base, 0x10000);
        let Some(shadow) = find(base + 64, 64) else {
            unregister(id, base);
            return;
        };
        let weak = Arc::downgrade(&shadow);
        drop(shadow);
        unregister(id, base);
        assert_eq!(weak.strong_count(), 0, "TLS cache must not keep released shadow alive");
    }

    #[test]
    fn lookup_cache_concurrent_register_stays_coherent() {
        let base = 0x7000_3000_0000u64;
        let outer_id = 0x7005usize;
        let inner_id = 0x7006usize;
        register(outer_id, base, 0x20000);
        let Some(outer) = find(base + 0x1000, 64) else {
            unregister(outer_id, base);
            return;
        };
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let done = done.clone();
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        let _ = find(base + 0x1000, 64);
                    }
                    find(base + 0x1000, 64)
                })
            })
            .collect();

        for _ in 0..50 {
            register(inner_id, base + 0x1000, 0x10000);
            let _ = find(base + 0x1000, 64);
            unregister(inner_id, base + 0x1000);
        }
        // Leave inner registered as the final state and verify every reader converges to it.
        register(inner_id, base + 0x1000, 0x10000);
        let expected = find(base + 0x1000, 64).expect("final inner shadow");
        assert!(!Arc::ptr_eq(&outer, &expected));
        done.store(true, Ordering::Release);

        for r in readers {
            let seen = r.join().expect("reader thread").expect("final shadow");
            assert!(Arc::ptr_eq(&expected, &seen), "reader must not hold stale TLS entry");
        }
        unregister(inner_id, base + 0x1000);
        unregister(outer_id, base);
    }

    #[test]
    fn parallel_copies_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(parallel_copies_enabled_value(None));
        assert!(parallel_copies_enabled_value(Some(OsStr::new("1"))));
        assert!(!parallel_copies_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn ranges_disjoint_detects_overlap_and_allows_adjacent() {
        assert!(ranges_disjoint(&[(0x1000, 0x1000), (0x2000, 0x1000)]));
        assert!(ranges_disjoint(&[(0x2000, 0x1000), (0x1000, 0x1000)]));
        assert!(!ranges_disjoint(&[(0x1000, 0x1500), (0x2000, 0x1000)]));
    }
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, write_combined_freed};

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(!is_write_combined(base as u64 + 0xff_f000, 0x2000), "past its end");
        assert!(!is_write_combined(base as u64 - 0x1000, 0x2000), "before its start");
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(!is_write_combined(base as u64, 0x1000), "part of it decommitted");
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(!is_write_combined(other as u64, 0x1000), "the allocation released");
    }
}
