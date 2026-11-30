//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (Grand Theft
/// Auto VI's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let asked = protect;
    if !base.is_null() {
        materialize_for(base as usize, size, Touch::TitleCall);
    }
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (Grand Theft Auto VI's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole). Nor is
        // anything under Rosetta, where Wine's watch faults on first writes
        // Rosetta cannot resume (`victory_gpu::fault_tracking`).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 && victory_gpu::fault_tracking() {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let allocate = |parameter: &mut MEM_EXTENDED_PARAMETER| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    let mut at = allocate(&mut parameter);
    // A 32-bit request that found no room below 4 GiB: the guards there
    // make way for it.
    if at.is_null() && constrained && highest < FOUR_GIB {
        at = low_guards::retry(size, || allocate(&mut parameter));
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    if !at.is_null()
        && victory_gpu::alias_buffers()
        && kind & MEM_COMMIT != 0
        && kind & MEM_RESERVE_PLACEHOLDER == 0
        && protect == PAGE_READWRITE
        && (at as usize).is_multiple_of(PAGE)
        && size >= PAGE
        && size.is_multiple_of(PAGE)
    {
        victory_gpu::alias_region(at as usize, size, false);
    }
    // Write-combined (0x400): memory the title's CPU writes and does not
    // read (`victory_gpu::title_memory_write_combined`).
    if !at.is_null() && asked & 0x400 != 0 {
        victory_gpu::title_memory_write_combined(at as usize, size);
    }
    // Renderer port 1: the title reserves its 32-bit heap with kind 0x42000
    // (no 64 KiB page bits, so not `placeholder` above, though the host
    // makes a placeholder of it all the same).
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        physical().low_reservations.push((at as usize, size));
    }
    if !at.is_null() && constrained && placeholder {
        physical().placeholders.push((at as usize, size));
    }
    #[cfg(feature = "diagnostics")]
    if !at.is_null() && constrained && placeholder {
        victory_gpu::reserve_physical_buffer(at as usize, size);
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    at
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (Grand Theft Auto VI's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    materialize_for(address as usize, 1, Touch::TitleCall);
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (Grand Theft Auto VI does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (Grand Theft Auto VI uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            victory_gpu::unalias_region(address as usize);
            let _going = victory_gpu::title_memory_unmapping(address as usize, 0);
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    size: usize,
    /// Optional shared CPU/GPU backing. The file still supplies Wine's
    /// placeholder-view metadata.
    #[cfg(feature = "diagnostics")]
    shared: Option<Arc<victory_gpu::PhysicalHeap>>,
    /// Renderer port 1: the buffer pages every view of this section is
    /// remapped onto ([`port`]).
    ported: OnceLock<victory_gpu::SharedPages>,
    /// `VICTORY_UNIFIED=1`: the buffer pages every view of this section is
    /// remapped onto and published from, created lazily on first map or
    /// whole-section write so untouched sections take no GPU buffer.
    unified: OnceLock<Option<victory_gpu::SharedPages>>,
    /// Our own view of the whole section, mapped the first time a
    /// DirectStorage request writes its pages and kept while the section
    /// lives (0: it could not be mapped). A view per request cost a map
    /// and an unmap, and under Wine each holds the process's one
    /// virtual-memory lock across a wineserver request: every page fault
    /// and protection change on other threads waits for it (#50).
    whole: OnceLock<usize>,
}

/// Physical-page views published zero-copy under `VICTORY_UNIFIED=1`.
static UNIFIED_VIEWS: AtomicUsize = AtomicUsize::new(0);

/// Maximum pages per section when `VICTORY_UNIFIED=1` splits a large
/// `XMemAllocatePhysicalPages` request (default 512 MiB, override with
/// `VICTORY_UNIFIED_CHUNK_MB`). Matches D3D12's 512 MiB raw buffer view cap
/// and lets untouched chunks of multi-gigabyte pools allocate no GPU buffer.
fn unified_chunk_pages() -> usize {
    static PAGES: OnceLock<usize> = OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("VICTORY_UNIFIED_CHUNK_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&mb| mb > 0)
            .unwrap_or(512);
        ((mb << 20) / PAGE).max(1)
    })
}

// SAFETY: a section handle may be used from any thread, and the view is
// plain memory.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Section {
    /// Initializes unified shared backing on this section if none is active
    /// yet and no plain whole-section file view was mapped already.
    fn init_unified(&self) -> Option<&victory_gpu::SharedPages> {
        if self.ported.get().is_some() {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if self.shared.is_some() {
            return None;
        }
        if let Some(existing) = self.unified.get() {
            return existing.as_ref();
        }
        if self.whole.get().is_some() {
            return None;
        }
        self.unified
            .get_or_init(|| {
                let made = victory_gpu::SharedPages::new(self.size);
                if made.is_none() {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            bytes = self.size,
                            "VICTORY_UNIFIED: no shared buffer for physical pages; falling back to copies"
                        );
                    });
                }
                made
            })
            .as_ref()
    }

    /// The shared D3DMetal buffer backing this section under `VICTORY_UNIFIED=1`
    /// (or if explicitly initialized for a test), lazily allocated on first use.
    fn unified_pages(&self) -> Option<&victory_gpu::SharedPages> {
        if let Some(existing) = self.unified.get() {
            return existing.as_ref();
        }
        if !victory_gpu::unified() {
            return None;
        }
        self.init_unified()
    }

    /// The address of our view of the whole section, mapped the first time;
    /// `None` if the host would not map it.
    fn whole(&self) -> Option<usize> {
        #[cfg(feature = "diagnostics")]
        if let Some(shared) = &self.shared {
            return Some(shared.cpu_address());
        }
        if let Some(ported) = self.ported.get() {
            return Some(ported.cpu_address());
        }
        if let Some(unified) = self.unified_pages() {
            return Some(unified.cpu_address());
        }
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let at = *self.whole.get_or_init(|| {
            // SAFETY: our section; the view is ours until the section drops.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.size) }.Value as usize
        });
        (at != 0).then_some(at)
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&at) = self.whole.get()
            && at != 0
        {
            // SAFETY: our view of the section; nothing borrows it any more
            // (views of it hold the section).
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                })
            };
        }
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each slice (section, page index) is mapped: the addresses of
    /// its page in every view showing it (the GPU side's change tracking
    /// follows writes through one view to the others,
    /// `victory_gpu::title_memory_aliased`).
    shown: HashMap<(usize, usize), Vec<usize>>,
    /// The title's reservations below 4 GiB it commits no memory in: base
    /// and bytes (renderer port 1).
    low_reservations: Vec<(usize, usize)>,
    /// Placeholder reservations made by `XMemVirtualAlloc` (`base, bytes`), so
    /// soft views know a range lies in a placeholder without `VirtualQuery`.
    placeholders: Vec<(usize, usize)>,
    /// Exact placeholder holes left by unmapped host views (`base -> bytes`),
    /// so `VICTORY_MAP_RUNS` can coalesce adjacent holes into one placeholder.
    holes: BTreeMap<usize, usize>,
    /// Sections renderer port 1 moved to buffer pages.
    ported: Vec<Ported>,
}

/// A section as big as a 32-bit reservation whose pages are pages of a
/// buffer the GPU reads and writes (renderer port 1).
struct Ported {
    section: Arc<Section>,
    /// The reservation it fills.
    base: usize,
    /// Slices mapped at some time: only the others may change places.
    used: Vec<bool>,
    /// The reservation shows the whole section in order, and the GPU side
    /// uses it in place.
    published: bool,
}

impl Slice {
    /// The key of page `k` of the slices from this one on in `shown`.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.section) as usize, self.index + k)
    }
}

/// Every address of a title view showing a page that title memory at
/// `[at, at + len)` shows, except the page's own address: pushed to `out`
/// as (page address, other address). Tests read `shown` back with it; the
/// GPU side's change tracking (`victory_gpu::watch`) marks writes there too.
#[cfg(test)]
fn aliases(at: usize, len: usize, out: &mut Vec<(usize, usize)>) {
    let physical = physical();
    let end = at.saturating_add(len);
    let first = physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| *base + size > at)
        .map(|(base, _)| *base);
    let starts = first.into_iter().chain(physical.views.range(at.saturating_add(1)..end).map(|(b, _)| *b));
    for base in starts.collect::<Vec<_>>() {
        let (size, slice) = &physical.views[&base];
        let (from, to) = (at.max(base), end.min(base + size));
        for page in (from / PAGE..to.div_ceil(PAGE)).map(|p| p * PAGE) {
            let k = (page - base) / PAGE;
            if let Some(addresses) = physical.shown.get(&slice.key(k)) {
                out.extend(addresses.iter().filter(|&&a| a != page).map(|&a| (page, a)));
            }
        }
    }
}

/// The addresses of title views showing `pages` (page numbers): writes into
/// them through our own views must be reported there.
fn shown_at(pages: &[usize]) -> Vec<usize> {
    let physical = physical();
    pages
        .iter()
        .filter_map(|p| physical.pages.get(p))
        .filter_map(|slice| physical.shown.get(&slice.key(0)))
        .flatten()
        .copied()
        .collect()
}

/// Reports writes into physical pages through our own views at every title
/// view showing them (DirectStorage's page destinations). The bytes landed
/// already, through our view: with `VICTORY_PROTECT_MARK` the title views'
/// guards stay and only their trackers are told.
fn report_written(shown: &[usize]) {
    for &page in shown {
        #[cfg(test)]
        REPORTED.with(|r| r.borrow_mut().push(page));
        victory_gpu::title_memory_written(page, PAGE);
    }
}

#[cfg(test)]
thread_local! {
    /// The title addresses this thread's writes into physical pages reported.
    static REPORTED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

thread_local! {
    /// True while the current thread holds [`PHYSICAL`]; prevents re-entrant
    /// deadlock if a fault fires while holding it.
    static PHYSICAL_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct PhysicalGuard(MutexGuard<'static, Physical>);

impl Deref for PhysicalGuard {
    type Target = Physical;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for PhysicalGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for PhysicalGuard {
    fn drop(&mut self) {
        PHYSICAL_HELD.with(|h| h.set(false));
    }
}

fn physical() -> PhysicalGuard {
    let guard = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    PHYSICAL_HELD.with(|h| h.set(true));
    PhysicalGuard(guard)
}

/// Creates a single pagefile-backed section of `size` bytes.
fn create_section(size: usize) -> Result<Arc<Section>, std::io::Error> {
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): Grand Theft Auto VI asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    #[cfg(feature = "diagnostics")]
    let shared = victory_gpu::physical_heap(size).map(Arc::new);
    #[cfg(feature = "diagnostics")]
    if shared.is_none() && victory_gpu::physical_buffers_enabled() {
        // A file-backed view cannot be mapped into a reserved GPU window.
        // Report an allocation failure before giving the title page numbers.
        // SAFETY: our open section.
        unsafe { CloseHandle(handle) };
        return Err(std::io::Error::other("no physical buffer for a reserved GPU window"));
    }
    Ok(Arc::new(Section {
        handle,
        size,
        #[cfg(feature = "diagnostics")]
        shared,
        ported: OnceLock::new(),
        unified: OnceLock::new(),
        whole: OnceLock::new(),
    }))
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(_size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let mut chunk = if victory_gpu::unified() {
        unified_chunk_pages()
    } else {
        n
    };
    if let Some(per) = section_pages() {
        chunk = chunk.min(per);
    }
    let mut sections: Vec<(Arc<Section>, usize)> = Vec::new();
    let mut left = n;
    while left > 0 {
        let take = left.min(chunk);
        match create_section(take * PAGE) {
            Ok(section) => {
                sections.push((section, take));
                left -= take;
            }
            Err(error) => {
                tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
                // SAFETY: checked non-null.
                unsafe { count.write(0) };
                return 0;
            }
        }
    }
    tracing::debug!(
        n,
        chunks = sections.len(),
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    let mut written = 0;
    for (section, take) in sections {
        for index in 0..take {
            let slice = Slice {
                section: section.clone(),
                index,
            };
            let number = first + written * FRAMES;
            physical.pages.insert(number, slice);
            // SAFETY: the title passes room for `n` page numbers.
            unsafe { pages.add(written).write(number) };
            written += 1;
        }
    }
    1
}

/// `VICTORY_SECTION_MB=<N>` (Vilocity `0f44a17`, after RyanCase94 & CuteBooty
/// `victory-fork` #1089/#1274 and KainanP `VIctory` #3177; off by default):
/// maximum size in MiB of each pagefile-backed section created by
/// `XMemAllocatePhysicalPages` (0 or unset: one section per request, as before).
fn section_pages() -> Option<usize> {
    static PAGES: OnceLock<Option<usize>> = OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("VICTORY_SECTION_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let pages = pages_per_section(mb);
        if let Some(per) = pages {
            ensure_stats_thread();
            tracing::info!(
                mb,
                pages = per,
                "physical page allocations split into bounded sections (VICTORY_SECTION_MB)"
            );
        }
        pages
    })
}

/// `mb` MiB in 64 KiB pages; `None` when 0 (no split).
fn pages_per_section(mb: usize) -> Option<usize> {
    let pages = mb.saturating_mul(MIB / PAGE);
    (pages > 0).then_some(pages)
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: Grand Theft Auto VI keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// How many of `pages` are no allocated page (diagnostics: a DirectStorage
/// destination that could not be written).
pub(crate) fn unknown_pages(pages: &[usize]) -> usize {
    let physical = physical();
    pages.iter().filter(|p| !physical.pages.contains_key(p)).count()
}

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        physical.pages.remove(&unsafe { *pages.add(i) });
    }
    1
}

/// Consecutive slices of one section, committed and writable: through our
/// view of the whole section, or through a view of their own if the host
/// would not map all of it, unmapped when dropped.
struct View {
    at: usize,
    len: usize,
    /// The view this maps for itself, if any.
    own: Option<MEMORY_MAPPED_VIEW_ADDRESS>,
    /// Keeps the section, and with it the whole view, while this lives.
    _section: Arc<Section>,
}

impl View {
    /// `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        let section = slice.section.clone();
        if let Some(whole) = section.whole() {
            let at = whole + offset as usize;
            return commit(at, len).then_some(View {
                at,
                len,
                own: None,
                _section: section,
            });
        }
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let own = unsafe {
            MapViewOfFile(
                section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if own.Value.is_null() {
            return None;
        }
        let view = View {
            at: own.Value as usize,
            len,
            own: Some(own),
            _section: section,
        };
        commit(view.at, len).then_some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(own) = self.own {
            // SAFETY: the view this mapped.
            unsafe { UnmapViewOfFile(own) };
        }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let physical = physical();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = physical.pages.get(page)?;
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// Through each section's whole view ([`View`]), one run of consecutive
/// pages at a time. False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let Some(mut view) = View::map(slice, *n) else {
            return false;
        };
        let k = (n * PAGE - within).min(data.len() - done);
        view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        (within, done) = (0, done + k);
    }
    // Where the pages show once written (see `PageWindow`).
    report_written(&shown_at(pages.get(offset / PAGE..(offset + data.len()).div_ceil(PAGE)).unwrap_or(&[])));
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: View,
    within: usize,
    len: usize,
    /// The pages (page numbers) the bytes reach: the title views showing
    /// them when the window is done are told. Looked up then, not when the
    /// window opens: a decode takes milliseconds, and the title may map a
    /// page at another address meanwhile (its GPU heap); a copy that took
    /// the page there before the bytes landed would never hear of them. An
    /// address that stops showing a page meanwhile was told by the unmap.
    pages: Vec<usize>,
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        report_written(&shown_at(&self.pages));
    }
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        &mut self.view.bytes()[within..within + len]
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    Some(PageWindow {
        view: View::map(slice, *n)?,
        within: offset % PAGE,
        len,
        pages: pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or(&[]).to_vec(),
    })
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    map_pages(address, n, pages, soft_views() & SOFT_POOL != 0)
}

fn map_pages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
    lazy: bool,
) -> *mut c_void {
    let timed = stats_enabled().then(Instant::now);
    let base = address as usize;
    let mut physical = physical();
    if !pages.is_null() {
        // SAFETY: the title passes `n` page numbers.
        let pages = unsafe { std::slice::from_raw_parts(pages, n) };
        if victory_gpu::port_constants() || victory_gpu::unified() {
            port(&mut physical, base, pages);
        }
        if pages.iter().zip((base..).step_by(PAGE)).all(|(page, at)| {
            physical
                .pages
                .get(page)
                .is_some_and(|slice| shows(&physical, at, slice))
        }) {
            if let Some(t) = timed {
                record_map_call(false, n, 0, t.elapsed().as_nanos() as u64);
            }
            return address;
        }
    }
    unmap(&mut physical, base, n * PAGE);
    if pages.is_null() {
        if let Some(t) = timed {
            record_map_call(false, n, 0, t.elapsed().as_nanos() as u64);
        }
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut i = 0;
    let mut runs_count = 0usize;
    while i < n {
        let Some(first) = physical.pages.get(&pages[i]).cloned() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        runs_count += 1;
        if !place(
            &mut physical,
            base + i * PAGE,
            run * PAGE,
            first,
            lazy.then_some(Soft::NotedPool),
        ) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    if let Some(t) = timed {
        record_map_call(false, n, runs_count, t.elapsed().as_nanos() as u64);
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (Grand Theft Auto VI passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`): Grand Theft Auto
/// VI maps pages into a pool view, then has the GPU map them into its tiled
/// heap. False if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    alias_as(to, from, len, alias_runs(), soft_views() & SOFT_COPIES != 0)
}

#[allow(clippy::needless_range_loop)]
fn alias_as(to: u64, from: u64, len: u64, runs_in_one: bool, lazy: bool) -> bool {
    let timed = stats_enabled().then(Instant::now);
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let n_pages = len / PAGE;
    let lazy_who = lazy.then_some(Soft::NotedCopies);
    let mut physical = physical();
    if from != 0
        && (0..len).step_by(PAGE).all(|k| {
            slice_at(&physical, from + k).is_some_and(|slice| shows(&physical, to + k, &slice))
        })
    {
        if let Some(t) = timed {
            record_map_call(true, n_pages, 0, t.elapsed().as_nanos() as u64);
        }
        return true;
    }
    unmap(&mut physical, to, len);
    if from == 0 {
        if let Some(t) = timed {
            record_map_call(true, n_pages, 0, t.elapsed().as_nanos() as u64);
        }
        return true;
    }
    // An overlapping shifted range is mapped page-by-page as it mutates.
    if to < from + len && from < to + len {
        for k in (0..len).step_by(PAGE) {
            let Some(slice) = slice_at(&physical, from + k) else {
                return false;
            };
            if !place(&mut physical, to + k, PAGE, slice, lazy_who) {
                return false;
            }
        }
        if let Some(t) = timed {
            record_map_call(true, n_pages, n_pages, t.elapsed().as_nanos() as u64);
        }
        return true;
    }
    let mut slices = Vec::with_capacity(n_pages);
    let mut found = true;
    for k in (0..len).step_by(PAGE) {
        match slice_at(&physical, from + k) {
            Some(slice) => slices.push(slice),
            None => {
                found = false;
                break;
            }
        }
    }
    let runs = runs_of(&slices);
    if lazy_who.is_some() {
        let mut k = 0;
        for &run in &runs {
            if !place(&mut physical, to + k * PAGE, run * PAGE, slices[k].clone(), lazy_who) {
                return false;
            }
            k += run;
        }
        if let Some(t) = timed {
            record_map_call(true, slices.len(), runs.len(), t.elapsed().as_nanos() as u64);
        }
        return found;
    }
    if runs_in_one {
        let mut k = 0;
        for &run in &runs {
            let base = to + k * PAGE;
            let bytes = run * PAGE;
            let mapped_one = run > 1
                && (one_placeholder(&mut physical, base, bytes)
                    || (k..k + run).all(|p| !physical.holes.contains_key(&(to + p * PAGE))))
                && map_as(&mut physical, base, bytes, slices[k].clone(), true);
            if !mapped_one {
                for page in k..k + run {
                    if !map(&mut physical, to + page * PAGE, PAGE, slices[page].clone()) {
                        return false;
                    }
                }
            }
            k += run;
        }
        if let Some(t) = timed {
            record_map_call(true, slices.len(), runs.len(), t.elapsed().as_nanos() as u64);
        }
        return found;
    }
    for (k, slice) in slices.into_iter().enumerate() {
        if !map(&mut physical, to + k * PAGE, PAGE, slice) {
            return false;
        }
    }
    if let Some(t) = timed {
        record_map_call(true, n_pages, n_pages, t.elapsed().as_nanos() as u64);
    }
    found
}

/// Whether `map_alias` coalesces consecutive section pages into one host view
/// (`VICTORY_MAP_RUNS=1`; off by default).
fn alias_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_MAP_RUNS").is_some_and(|v| v == "1");
        if on {
            ensure_stats_thread();
            tracing::info!("page-mapping copies coalesce contiguous section runs (VICTORY_MAP_RUNS=1)");
        }
        on
    })
}

/// Lengths of contiguous runs of consecutive slices of the same section.
fn runs_of(slices: &[Slice]) -> Vec<usize> {
    let mut runs: Vec<usize> = Vec::new();
    for (k, slice) in slices.iter().enumerate() {
        let continues = k > 0 && {
            let before = &slices[k - 1];
            Arc::ptr_eq(&before.section, &slice.section) && before.index + 1 == slice.index
        };
        match runs.last_mut() {
            Some(run) if continues => *run += 1,
            _ => runs.push(1),
        }
    }
    runs
}

/// Joins contiguous placeholder holes covering `[base, base + len)` into one
/// placeholder when possible.
fn one_placeholder(physical: &mut Physical, base: usize, len: usize) -> bool {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    if physical.holes.get(&base) == Some(&len) {
        return true;
    }
    let mut parts = Vec::new();
    let mut at = base;
    while at < base + len {
        match physical.holes.get(&at) {
            Some(&part) if part > 0 && at + part <= base + len => {
                parts.push(at);
                at += part;
            }
            _ => return false,
        }
    }
    if parts.len() < 2 {
        return false;
    }
    // SAFETY: acts only on placeholders our unmappings left there.
    let joined = counted_syscall(Syscall::Split, || unsafe {
        VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
    }) != 0;
    if joined {
        for part in parts {
            physical.holes.remove(&part);
        }
        physical.holes.insert(base, len);
    }
    joined
}

/// The page a title view shows at `at`, if any.
fn slice_at(physical: &Physical, at: usize) -> Option<Slice> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| Slice {
            index: s.index + (at - base) / PAGE,
            section: s.section.clone(),
        })
}

/// Whether a title view shows `slice` at `at` already. Mapping it there
/// again would change nothing, and would cost an unmap and a map, which
/// under Wine each hold the process's one virtual-memory lock across a
/// wineserver request: every page fault and protection change on other
/// threads waits for them (#50).
fn shows(physical: &Physical, at: usize, slice: &Slice) -> bool {
    slice_at(physical, at).is_some_and(|s| s.key(0) == slice.key(0))
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    map_as(physical, base, len, slice, false)
}

fn map_as(physical: &mut Physical, base: usize, len: usize, slice: Slice, quiet: bool) -> bool {
    #[cfg(test)]
    tests::MAPS.with(|m| m.set(m.get() + 1));
    let own = physical.holes.get(&base) == Some(&len);
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted_syscall(Syscall::Map, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own {
        map_view()
    } else {
        MEMORY_MAPPED_VIEW_ADDRESS {
            Value: std::ptr::null_mut(),
        }
    };
    if view.Value as usize != base {
        // SAFETY: splits the placeholder around the range (failing harmlessly
        // when the range is the whole placeholder).
        counted_syscall(Syscall::Split, || unsafe {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        });
        view = map_view();
    }
    if view.Value as usize != base {
        if !quiet {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "mapping physical pages failed (not a placeholder?)"
            );
        }
        return false;
    }
    physical.holes.remove(&base);
    let mapped = commit(base, len);
    #[cfg(feature = "diagnostics")]
    let mapped = mapped
        && slice.section.shared.as_ref().is_none_or(|shared| {
            // SAFETY: this live view is ours. The slice will hold the
            // backing heap until the view is unmapped.
            let aliased = unsafe { shared.alias_view(base, slice.index * PAGE, len) };
            if !aliased {
                tracing::warn!(
                    address = format_args!("{base:#x}"),
                    len,
                    "sharing the mapped XMem view with the host heap failed"
                );
            }
            aliased
        });
    let mapped = mapped
        && slice.section.ported.get().is_none_or(|ported| {
            // SAFETY: this live view is ours. The slice holds the section,
            // and with it the buffer, until the view is unmapped.
            let aliased = unsafe { ported.alias_view(base, slice.index * PAGE, len) };
            if !aliased {
                tracing::warn!(
                    address = format_args!("{base:#x}"),
                    len,
                    "renderer port 1: remapping a view onto the buffer failed"
                );
            }
            aliased
        });
    let mapped = mapped
        && slice.section.unified_pages().is_none_or(|unified| {
            // SAFETY: this live view is ours. The slice holds the section,
            // and with it the buffer, until the view is unmapped.
            let aliased = unsafe { unified.alias_view(base, slice.index * PAGE, len) };
            if !aliased {
                tracing::warn!(
                    address = format_args!("{base:#x}"),
                    len,
                    "VICTORY_UNIFIED: remapping a view onto the shared buffer failed"
                );
            }
            aliased
        });
    if !mapped {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // Our own view of the section shows the same pages: copy-back writes
    // into them go there, past the guards (`VICTORY_PROTECT_OWN`). The view
    // lives while the section does, which this view holds.
    if victory_gpu::own_views_asked()
        && let Some(own) = slice.section.whole()
    {
        victory_gpu::title_memory_shown_from(base, len, own + slice.index * PAGE);
    }
    for k in 0..len / PAGE {
        let shown = physical.shown.entry(slice.key(k)).or_default();
        // Pages shown elsewhere already: guarded here too if they are there.
        victory_gpu::title_memory_aliased(base + k * PAGE, shown);
        shown.push(base + k * PAGE);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(shared) = &slice.section.shared {
        victory_gpu::update_physical_buffer(base, len, Some((shared, slice.index * PAGE)));
    }
    let section = slice.section.clone();
    let offset = slice.index * PAGE;
    physical.views.insert(base, (len, slice));
    if section.ported.get().is_some() {
        publish(physical, base, len, &section);
    } else if let Some(unified) = section.unified.get().and_then(Option::as_ref) {
        if unified.publish_view(base, offset, len) {
            let count = UNIFIED_VIEWS.fetch_add(1, Ordering::Relaxed) + 1;
            if count == 1 || (count.is_power_of_two() && count >= 1024) {
                tracing::info!(
                    views = count,
                    base = format_args!("{base:#x}"),
                    len,
                    "VICTORY_UNIFIED: physical-page views published zero-copy"
                );
            }
        } else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    base = format_args!("{base:#x}"),
                    offset,
                    len,
                    "VICTORY_UNIFIED: publishing a view failed"
                );
            });
        }
    }
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        victory_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            system_commit().as_ref(),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

/// Reports to `crashes.log` that the host allocator refused `len_bytes` of
/// APU heap memory. There is no Windows error code to give: `std::alloc`
/// allocates with `HeapAlloc`, which does not set one when it fails.
pub(crate) fn report_allocator_refusal(len_bytes: usize) {
    victory_loader::log_crash(&allocator_refusal_message(
        len_bytes,
        system_commit().as_ref(),
    ));
}

/// The system commit, if Windows reports it.
fn system_commit() -> Option<PERFORMANCE_INFORMATION> {
    let mut info = PERFORMANCE_INFORMATION {
        cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
        ..Default::default()
    };
    // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
    (unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0).then_some(info)
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    refusal_message(
        format_args!(
            "Windows commit limit reached while committing {len} bytes of {what}: {error}"
        ),
        info,
    )
}

fn allocator_refusal_message(len_bytes: usize, info: Option<&PERFORMANCE_INFORMATION>) -> String {
    refusal_message(
        format_args!("the host allocator refused {len_bytes} bytes of APU heap memory"),
        info,
    )
}

/// What the host refused, then the system commit and what the user can do.
fn refusal_message(
    refusal: std::fmt::Arguments<'_>,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!("VIctory: {refusal}.\n");
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        for k in 0..size / PAGE {
            let key = slice.key(k);
            if let Some(addresses) = physical.shown.get_mut(&key) {
                addresses.retain(|&a| a != at + k * PAGE);
                if addresses.is_empty() {
                    physical.shown.remove(&key);
                }
            }
        }
        if slice.section.ported.get().is_some() {
            unpublish(physical, at, size);
        } else if slice.section.unified.get().is_some_and(Option::is_some) {
            victory_gpu::unalias_region(at);
        }
        let going = victory_gpu::title_memory_unmapping(at, size);
        if unlazy(at) {
            drop(going);
            count_soft(Soft::Gone, 1);
            if at < base {
                map_lazy(physical, at, base - at, slice.clone(), None);
            }
            if at + size > end {
                let index = slice.index + (end - at) / PAGE;
                map_lazy(physical, end, at + size - end, Slice { index, ..slice }, None);
            }
            continue;
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted_syscall(Syscall::Unmap, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        drop(going);
        if gone != 0 && at >= base && at + size <= end {
            physical.holes.insert(at, size);
        }
        #[cfg(feature = "diagnostics")]
        victory_gpu::update_physical_buffer(at, size, None);
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

// Soft views (`VICTORY_SOFT_VIEWS`) and page-mapping timing stats.

const SOFT_POOL: u8 = 1;
const SOFT_COPIES: u8 = 2;

/// Which physical-page mappings stay in our books alone without a host
/// `MapViewOfFile3` mapping until the title's CPU touches them
/// (`VICTORY_SOFT_VIEWS`, off by default): `copies` (`map_alias` / tiled-heap
/// copies), `pool` (`XMemMapPhysicalPages`), or `1`/`all` (both).
fn soft_views() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        let which = match std::env::var("VICTORY_SOFT_VIEWS").as_deref().map(str::trim) {
            Ok("1") | Ok("all") => SOFT_POOL | SOFT_COPIES,
            Ok("pool") => SOFT_POOL,
            Ok("copies") => SOFT_COPIES,
            _ => 0,
        };
        if which != 0 {
            use_soft_views();
            ensure_stats_thread();
            tracing::info!(
                pool = which & SOFT_POOL != 0,
                copies = which & SOFT_COPIES != 0,
                "title views kept in books alone until CPU touch (VICTORY_SOFT_VIEWS)"
            );
        }
        which
    })
}

fn use_soft_views() {
    victory_gpu::use_soft_views(victory_gpu::SoftViews {
        materialize: |at, len| materialize_for(at, len, Touch::Asked),
        fault: |at, code| materialize_for(at, 1, Touch::Fault(code)),
        read: soft_read,
        write: soft_write,
        runs: soft_runs,
    });
}

/// Views kept in our books alone (no host `MapViewOfFile3` mapping yet):
/// `base -> (len, first slice)`. Written only under `PHYSICAL`, read without
/// it so GPU reads/guards never block behind mapping calls.
static LAZY: LazyLock<RwLock<BTreeMap<usize, (usize, Slice)>>> = LazyLock::new(Default::default);
static LAZY_N: AtomicUsize = AtomicUsize::new(0);
/// Per-256 MiB bucket count of soft views across the low 1 TiB (`2^40`), so
/// reads/guards in plain heaps skip `LAZY`'s lock with one atomic load.
static LAZY_AT: [AtomicU32; 1 << 12] = [const { AtomicU32::new(0) }; 1 << 12];
const LAZY_PIECE: u32 = 28;

fn lazy_at(base: usize, len: usize, there: bool) {
    for piece in base >> LAZY_PIECE..=(base + len.max(1) - 1) >> LAZY_PIECE {
        match LAZY_AT.get(piece) {
            Some(n) if there => n.fetch_add(1, Ordering::AcqRel),
            Some(n) => n.fetch_sub(1, Ordering::AcqRel),
            None => break,
        };
    }
}

fn maybe_lazy(at: usize, len: usize) -> bool {
    if LAZY_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let (first, last) = (
        at >> LAZY_PIECE,
        at.saturating_add(len.max(1) - 1) >> LAZY_PIECE,
    );
    last - first >= 16
        || last >= LAZY_AT.len()
        || LAZY_AT[first..=last]
            .iter()
            .any(|n| n.load(Ordering::Acquire) != 0)
}

#[derive(Clone, Copy)]
enum Soft {
    Noted = 0,
    Gone = 1,
    Real = 2,
    NotedPool = 3,
    NotedCopies = 4,
    FaultTitle = 5,
    FaultOther = 6,
    Asked = 7,
    TitleCall = 8,
    Reads = 9,
    ReadBytes = 10,
    Writes = 11,
    WriteBytes = 12,
}

const SOFT_FIELDS: usize = 13;
static SOFT_N: [AtomicU64; SOFT_FIELDS] = [const { AtomicU64::new(0) }; SOFT_FIELDS];

fn count_soft(what: Soft, n: u64) {
    SOFT_N[what as usize].fetch_add(n, Ordering::Relaxed);
}

#[derive(Clone, Copy)]
enum Syscall {
    Map = 0,
    Unmap = 1,
    Split = 2,
}

/// `[calls, ns]` for `MapViewOfFile3`, `UnmapViewOfFile2`, `VirtualFree(split/coalesce)`,
/// plus `[calls, pages, runs, ns]` for `XMemMapPhysicalPages` and `map_alias`.
static SYSCALL_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static CALL_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn stats_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PAGE_MAP_STATS").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_SOFT_VIEWS").is_some_and(|v| !v.is_empty() && v != "0")
            || std::env::var_os("VICTORY_MAP_RUNS").is_some_and(|v| v == "1")
            || std::env::var("VICTORY_SECTION_MB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .is_some_and(|mb| mb > 0);
        if on {
            ensure_stats_thread();
        }
        on
    })
}

fn ensure_stats_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-pagemap".into())
            .spawn(|| {
                let mut prev_sys = [0u64; 6];
                let mut prev_call = [0u64; 8];
                let mut prev_soft = [0u64; SOFT_FIELDS];
                let mut prev_guards = [0u64; 2];
                loop {
                    std::thread::sleep(Duration::from_secs(10));
                    let cur_sys: [u64; 6] =
                        std::array::from_fn(|i| SYSCALL_STATS[i].load(Ordering::Relaxed));
                    let cur_call: [u64; 8] =
                        std::array::from_fn(|i| CALL_STATS[i].load(Ordering::Relaxed));
                    let cur_soft: [u64; SOFT_FIELDS] =
                        std::array::from_fn(|i| SOFT_N[i].load(Ordering::Relaxed));
                    let cur_guards = victory_gpu::soft_view_guards();
                    let ds: [u64; 6] = std::array::from_fn(|i| cur_sys[i].wrapping_sub(prev_sys[i]));
                    let dc: [u64; 8] = std::array::from_fn(|i| cur_call[i].wrapping_sub(prev_call[i]));
                    let df: [u64; SOFT_FIELDS] =
                        std::array::from_fn(|i| cur_soft[i].wrapping_sub(prev_soft[i]));
                    let dg = [
                        cur_guards[0].wrapping_sub(prev_guards[0]),
                        cur_guards[1].wrapping_sub(prev_guards[1]),
                    ];
                    prev_sys = cur_sys;
                    prev_call = cur_call;
                    prev_soft = cur_soft;
                    prev_guards = cur_guards;
                    let live = LAZY_N.load(Ordering::Relaxed);
                    if ds.iter().all(|&x| x == 0)
                        && dc.iter().all(|&x| x == 0)
                        && df.iter().all(|&x| x == 0)
                        && live == 0
                    {
                        continue;
                    }
                    let ms = |ns: u64| ns as f64 / 1e6;
                    let us = |ns: u64, n: u64| if n == 0 { 0.0 } else { ns as f64 / (n as f64 * 1e3) };
                    tracing::info!(
                        "pagemap 10s: pool {} calls ({} pages, {} runs) {:.1} ms | \
                         alias {} calls ({} pages, {} runs) {:.1} ms | \
                         syscalls: map {} ({:.1} ms, {:.1} us) unmap {} ({:.1} ms, {:.1} us) split {} ({:.1} ms) | \
                         soft: noted {} (pool {} copies {}) gone {} real {} (fault_title {} fault_other {} asked {} title_call {}) \
                         reads {} ({} MB) writes {} ({} MB) soft_guards {}/{} live {}",
                        dc[0], dc[1], dc[2], ms(dc[3]),
                        dc[4], dc[5], dc[6], ms(dc[7]),
                        ds[0], ms(ds[1]), us(ds[1], ds[0]),
                        ds[2], ms(ds[3]), us(ds[3], ds[2]),
                        ds[4], ms(ds[5]),
                        df[Soft::Noted as usize],
                        df[Soft::NotedPool as usize],
                        df[Soft::NotedCopies as usize],
                        df[Soft::Gone as usize],
                        df[Soft::Real as usize],
                        df[Soft::FaultTitle as usize],
                        df[Soft::FaultOther as usize],
                        df[Soft::Asked as usize],
                        df[Soft::TitleCall as usize],
                        df[Soft::Reads as usize],
                        df[Soft::ReadBytes as usize] >> 20,
                        df[Soft::Writes as usize],
                        df[Soft::WriteBytes as usize] >> 20,
                        dg[0],
                        dg[1],
                        live,
                    );
                }
            });
    });
}

fn counted_syscall<R>(which: Syscall, f: impl FnOnce() -> R) -> R {
    if !stats_enabled() {
        return f();
    }
    let started = Instant::now();
    let r = f();
    let idx = (which as usize) * 2;
    SYSCALL_STATS[idx].fetch_add(1, Ordering::Relaxed);
    SYSCALL_STATS[idx + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

fn record_map_call(is_alias: bool, pages: usize, runs: usize, ns: u64) {
    let base = if is_alias { 4 } else { 0 };
    CALL_STATS[base].fetch_add(1, Ordering::Relaxed);
    CALL_STATS[base + 1].fetch_add(pages as u64, Ordering::Relaxed);
    CALL_STATS[base + 2].fetch_add(runs as u64, Ordering::Relaxed);
    CALL_STATS[base + 3].fetch_add(ns, Ordering::Relaxed);
}

fn unlazy(at: usize) -> bool {
    if LAZY_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let gone = LAZY.write().unwrap_or_else(|e| e.into_inner()).remove(&at);
    if let Some((size, _)) = &gone {
        lazy_at(at, *size, false);
        LAZY_N.fetch_sub(1, Ordering::AcqRel);
    }
    gone.is_some()
}

fn in_placeholder(physical: &Physical, base: usize, len: usize) -> bool {
    let Some(end) = base.checked_add(len) else {
        return false;
    };
    physical
        .placeholders
        .iter()
        .any(|&(at, size)| at <= base && end <= at.saturating_add(size))
}

fn one_placeholder_there(base: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(base as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_RESERVE
        && (info.BaseAddress as usize) <= base
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= base.saturating_add(len)
}

/// Records `[base, base + len)` as a soft view in our books alone, with zero
/// host `MapViewOfFile3` / `VirtualFree` calls; falls back to `map` if the
/// section has no persistent whole-section mapping or uses `mach_vm_remap`.
fn map_lazy(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: Slice,
    who: Option<Soft>,
) -> bool {
    #[cfg(feature = "diagnostics")]
    if slice.section.shared.is_some() {
        return map(physical, base, len, slice);
    }
    if slice.section.ported.get().is_some()
        || slice.section.unified.get().is_some_and(Option::is_some)
        || slice.section.whole().is_none()
        || !(in_placeholder(physical, base, len) || one_placeholder_there(base, len))
    {
        return map(physical, base, len, slice);
    }
    // Insert into `LAZY` BEFORE notifying `victory_gpu`: any concurrent guard
    // taking the newly remapped/aliased page must see it as soft immediately.
    lazy_at(base, len, true);
    match LAZY
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(base, (len, slice.clone()))
    {
        Some((before, _)) => lazy_at(base, before, false),
        None => {
            LAZY_N.fetch_add(1, Ordering::AcqRel);
        }
    }
    victory_gpu::title_memory_remapped(base, len);
    // The section's whole view shows a soft view's pages too (it is what
    // `soft_read`/`soft_write` use): copy-back writes into them go there with
    // `VICTORY_PROTECT_OWN`, as for a real view (`map_as`), instead of
    // materializing it or going page by page. Checked above: `whole()` is
    // there, and the slices in our books hold the section.
    if victory_gpu::own_views_asked()
        && let Some(own) = slice.section.whole()
    {
        victory_gpu::title_memory_shown_from(base, len, own + slice.index * PAGE);
    }
    for k in 0..len / PAGE {
        let shown = physical.shown.entry(slice.key(k)).or_default();
        victory_gpu::title_memory_aliased(base + k * PAGE, shown);
        shown.push(base + k * PAGE);
    }
    physical.views.insert(base, (len, slice));
    if let Some(who) = who {
        count_soft(Soft::Noted, 1);
        count_soft(who, 1);
    }
    true
}

fn place(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: Slice,
    lazy: Option<Soft>,
) -> bool {
    match lazy {
        Some(who) => map_lazy(physical, base, len, slice, Some(who)),
        None => map(physical, base, len, slice),
    }
}

fn soft_read(at: usize, to: *mut u8, len: usize) -> (bool, usize) {
    if len == 0 || !maybe_lazy(at, len) {
        return (false, len);
    }
    let found = {
        let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
        match lazy
            .range(..=at)
            .next_back()
            .filter(|(base, view)| at < **base + view.0)
        {
            Some((&base, (size, slice))) => Ok((base, *size, slice.clone())),
            None => Err(lazy
                .range(at..)
                .next()
                .map_or(len, |(&next, _)| (next - at).min(len))),
        }
    };
    let (base, size, slice) = match found {
        Ok(view) => view,
        Err(n) => return (false, n),
    };
    let n = (base + size - at).min(len);
    let Some(whole) = slice.section.whole() else {
        materialize_for(at, n, Touch::Asked);
        return (false, n);
    };
    let src = whole + slice.index * PAGE + (at - base);
    // SAFETY: `slice.section.whole()` is a live RW mapping covering the whole
    // section and `slice` holds an `Arc<Section>` for the duration of the copy.
    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, to, n) };
    count_soft(Soft::Reads, 1);
    count_soft(Soft::ReadBytes, n as u64);
    (true, n)
}

fn soft_write(at: usize, from: *const u8, len: usize) -> (bool, usize) {
    if len == 0 || !maybe_lazy(at, len) {
        return (false, len);
    }
    let found = {
        let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
        match lazy
            .range(..=at)
            .next_back()
            .filter(|(base, view)| at < **base + view.0)
        {
            Some((&base, (size, slice))) => Ok((base, *size, slice.clone())),
            None => Err(lazy
                .range(at..)
                .next()
                .map_or(len, |(&next, _)| (next - at).min(len))),
        }
    };
    let (base, size, slice) = match found {
        Ok(view) => view,
        Err(n) => return (false, n),
    };
    let n = (base + size - at).min(len);
    let Some(whole) = slice.section.whole() else {
        materialize_for(at, n, Touch::Asked);
        return (false, n);
    };
    let dst = whole + slice.index * PAGE + (at - base);
    // SAFETY: `slice.section.whole()` is a live RW mapping covering the whole
    // section and `slice` holds an `Arc<Section>` for the duration of the copy.
    unsafe { std::ptr::copy_nonoverlapping(from, dst as *mut u8, n) };
    count_soft(Soft::Writes, 1);
    count_soft(Soft::WriteBytes, n as u64);
    (true, n)
}

fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    if len == 0 || !maybe_lazy(at, len) {
        return runs;
    }
    let end = at.saturating_add(len);
    let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
    let first = lazy
        .range(..=at)
        .next_back()
        .filter(|(base, view)| **base + view.0 > at)
        .map(|(&base, view)| (base, view.0));
    let rest = lazy
        .range(at.saturating_add(1)..end.max(at.saturating_add(1)))
        .map(|(&base, view)| (base, view.0));
    for (base, size) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), (base + size).min(end));
        match runs.last_mut() {
            Some((start, bytes)) if *start + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

#[derive(Clone, Copy)]
enum Touch {
    Fault(usize),
    Asked,
    TitleCall,
}

fn title_code(code: usize) -> bool {
    static SIZE: AtomicUsize = AtomicUsize::new(0);
    let Some(base) = crate::runtime::main_image() else {
        return false;
    };
    let mut size = SIZE.load(Ordering::Relaxed);
    if size == 0 {
        // SAFETY: a mapped PE image; read `e_lfanew` and `SizeOfImage`.
        size = unsafe {
            let pe = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
            ((pe + 0x50) as *const u32).read_unaligned() as usize
        };
        SIZE.store(size, Ordering::Relaxed);
    }
    (base..base + size).contains(&code)
}

/// Maps a single real host view over a placeholder at `[base, base + len)`,
/// handling unsplit placeholders and previously split adjacent placeholder holes.
fn map_real_view(physical: &mut Physical, base: usize, len: usize, slice: &Slice) -> bool {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted_syscall(Syscall::Map, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = map_view();
    if view.Value as usize != base {
        // SAFETY: `base..base + len` is our placeholder; this only splits it.
        counted_syscall(Syscall::Split, || unsafe {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        });
        view = map_view();
    }
    if view.Value as usize != base && len > PAGE {
        // SAFETY: as above; this only joins the placeholders in the range.
        counted_syscall(Syscall::Split, || unsafe {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            )
        });
        view = map_view();
    }
    if view.Value as usize != base {
        return false;
    }
    if !commit(base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    let stale_holes: Vec<usize> = physical
        .holes
        .range(base..base + len)
        .map(|(&h, _)| h)
        .collect();
    for h in stale_holes {
        physical.holes.remove(&h);
    }
    true
}

/// Materializes every soft view overlapping `[at, at + len)` into a real host
/// `MapViewOfFile3` mapping so CPU reads/writes or Windows calls succeed.
fn materialize_for(at: usize, len: usize, touch: Touch) -> bool {
    if !maybe_lazy(at, len.max(1)) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    let overlapping = |lazy: &BTreeMap<usize, (usize, Slice)>| -> Vec<usize> {
        lazy.range(..end)
            .rev()
            .take_while(|&(&base, view)| base + view.0 > at)
            .map(|(&base, _)| base)
            .collect()
    };
    {
        let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
        if lazy.is_empty() || overlapping(&lazy).is_empty() {
            return false;
        }
    }
    if PHYSICAL_HELD.with(|h| h.get()) {
        return false;
    }
    let mut physical = physical();
    let bases = overlapping(&LAZY.read().unwrap_or_else(|e| e.into_inner()));
    let mut all = !bases.is_empty();
    for base in bases {
        let Some((size, slice)) = physical.views.get(&base).cloned() else {
            unlazy(base);
            all = false;
            continue;
        };
        let mut made = map_real_view(&mut physical, base, size, &slice);
        if !made && size > PAGE {
            // Fall back to per-page real views if the placeholder range was
            // partially fragmented by an earlier real view.
            physical.views.remove(&base);
            made = true;
            for k in 0..size / PAGE {
                let page_base = base + k * PAGE;
                let page_slice = Slice {
                    section: slice.section.clone(),
                    index: slice.index + k,
                };
                if map_real_view(&mut physical, page_base, PAGE, &page_slice) {
                    physical.views.insert(page_base, (PAGE, page_slice));
                } else {
                    made = false;
                }
            }
        }
        unlazy(base);
        victory_gpu::title_memory_made_real(base, size);
        count_soft(Soft::Real, 1);
        match touch {
            Touch::Fault(code) => {
                let title = title_code(code);
                count_soft(if title { Soft::FaultTitle } else { Soft::FaultOther }, 1);
            }
            Touch::Asked => count_soft(Soft::Asked, 1),
            Touch::TitleCall => count_soft(Soft::TitleCall, 1),
        }
        all &= made;
    }
    drop(physical);
    all
}

/// Renderer port 1 (`VICTORY_PORT_CONSTANTS=1`, after
/// avatarmanz/VIctory-7900XTX `86dc109`, `4b82f6c`, `9c23e8d`), before
/// `pages` are mapped at `base`.
///
/// Grand Theft Auto VI reserves 185 MB of graphics memory below 4 GiB (its
/// ring of constants lies in it, and skinning passes write there), takes all
/// its physical pages in one call and maps them in five pieces. Such a
/// section is moved to the pages of a buffer the GPU reads, before anything
/// shows or writes it, so that its views can be remapped there ([`map`])
/// and, once the reservation shows all of it in order, used in place
/// ([`publish`]): no write tracking, upload, compare or copy-back.
fn port(physical: &mut Physical, base: usize, pages: &[usize]) {
    let Some((first, bytes)) = physical
        .low_reservations
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let Some(section) = pages
        .first()
        .and_then(|p| physical.pages.get(p))
        .map(|s| s.section.clone())
    else {
        return;
    };
    if section.size != bytes
        || !pages.iter().all(|p| {
            physical
                .pages
                .get(p)
                .is_some_and(|s| Arc::ptr_eq(&s.section, &section))
        })
    {
        return;
    }
    let i = match physical
        .ported
        .iter()
        .position(|p| Arc::ptr_eq(&p.section, &section))
    {
        Some(i) => i,
        None => {
            // Only a section nothing shows or has written: its contents
            // stay behind.
            if section.whole.get().is_some()
                || section.unified.get().is_some()
                || physical
                    .views
                    .values()
                    .any(|(_, s)| Arc::ptr_eq(&s.section, &section))
            {
                return;
            }
            #[cfg(feature = "diagnostics")]
            if section.shared.is_some() {
                return;
            }
            let Some(shared) = victory_gpu::SharedPages::new(bytes) else {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        bytes,
                        "renderer port 1: no buffer to remap the title's 32-bit heap onto"
                    )
                });
                return;
            };
            if section.ported.set(shared).is_err() {
                return;
            }
            physical.ported.push(Ported {
                section: section.clone(),
                base: first,
                used: vec![false; bytes / PAGE],
                published: false,
            });
            physical.ported.len() - 1
        }
    };
    if physical.ported[i].base == first {
        arrange(physical, i, (base - first) / PAGE, pages);
    }
}

/// Gives the page numbers `pages`, about to be mapped from page `at` of the
/// reservation, the slices of the section at those places, so that the
/// reservation becomes one stretch of it. The title maps its pieces in
/// another order than their addresses. Only slices never mapped change
/// places: they all read as zeros, so which slice a number names cannot be
/// told.
fn arrange(physical: &mut Physical, i: usize, at: usize, pages: &[usize]) {
    let section = physical.ported[i].section.clone();
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = physical
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    for (k, number) in pages.iter().enumerate() {
        let want = at + k;
        let Some(have) = physical.pages.get(number).map(|s| s.index) else {
            continue;
        };
        let used = &physical.ported[i].used;
        if have == want || used[have] || used[want] {
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = physical.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
        }
        if let Some(slice) = physical.pages.get_mut(number) {
            slice.index = want;
        }
        owner.insert(want, *number);
    }
}

/// After a view of the ported `section` was mapped at `[base, base + len)`:
/// notes its slices used, and hands the reservation to the GPU side once it
/// shows the whole section in order.
fn publish(physical: &mut Physical, base: usize, len: usize, section: &Arc<Section>) {
    let Some(i) = physical
        .ported
        .iter()
        .position(|p| Arc::ptr_eq(&p.section, section))
    else {
        return;
    };
    if let Some((_, slice)) = physical.views.get(&base) {
        let from = slice.index;
        for used in physical.ported[i].used.iter_mut().skip(from).take(len / PAGE) {
            *used = true;
        }
    }
    let (first, bytes) = (physical.ported[i].base, section.size);
    if physical.ported[i].published {
        return;
    }
    let in_order: usize = physical
        .views
        .range(first..first + bytes)
        .filter(|(at, (size, s))| {
            Arc::ptr_eq(&s.section, section)
                && s.index * PAGE == **at - first
                && **at + size <= first + bytes
        })
        .map(|(_, (size, _))| size)
        .sum();
    if in_order != bytes {
        return;
    }
    if section.ported.get().is_some_and(|shared| shared.publish(first)) {
        physical.ported[i].published = true;
        tracing::info!(
            base = format_args!("{first:#x}"),
            bytes,
            "renderer port 1: the title's 32-bit graphics heap used in place"
        );
    }
}

/// A view at `[at, at + len)` is about to go: a published reservation it
/// lies in is no longer what the GPU side holds.
fn unpublish(physical: &mut Physical, at: usize, len: usize) {
    for p in &mut physical.ported {
        if p.published && at < p.base + p.section.size && at + len > p.base {
            victory_gpu::unalias_region(p.base);
            p.published = false;
            tracing::info!(
                base = format_args!("{:#x}", p.base),
                at = format_args!("{at:#x}"),
                "renderer port 1: the title unmapped part of its 32-bit heap; copies from here on"
            );
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`: the GPU side's guards let go of the memory
/// first, and keep it unguarded until it is gone
/// (`victory_gpu::title_memory_unmapping`). Once free, the address may be
/// other memory's at once, which a guard noted of the old memory would
/// leave unwatched.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    materialize_for(address as usize, size, Touch::TitleCall);
    // Splitting and joining placeholders changes nothing they show.
    let going = (kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0).then(|| {
        // A release takes the whole allocation; its size argument is 0.
        let len = if kind & MEM_RELEASE != 0 { 0 } else { size };
        if kind & MEM_RELEASE != 0 {
            let mut p = physical();
            let base = address as usize;
            if let Some(pos) = p.placeholders.iter().position(|&(at, _)| at == base) {
                let (at, plen) = p.placeholders.swap_remove(pos);
                let stale: Vec<usize> = p.holes.range(at..at.saturating_add(plen)).map(|(&h, _)| h).collect();
                for h in stale {
                    p.holes.remove(&h);
                }
            }
        }
        victory_gpu::title_memory_unmapping(address as usize, len)
    });
    // SAFETY: the title's own arguments.
    let freed = unsafe { VirtualFree(address, size, kind) };
    drop(going);
    freed
}

extern "system" fn title_virtual_query(
    address: *const c_void,
    out: *mut MEMORY_BASIC_INFORMATION,
    size: usize,
) -> usize {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    materialize_for(address as usize, 1, Touch::TitleCall);
    // SAFETY: the title's own arguments.
    unsafe { VirtualQuery(address, out, size) }
}

extern "system" fn title_virtual_protect(
    address: *const c_void,
    size: usize,
    protect: u32,
    old: *mut u32,
) -> BOOL {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    materialize_for(address as usize, size, Touch::TitleCall);
    // SAFETY: the title's own arguments.
    unsafe { VirtualProtect(address, size, protect, old) }
}

/// [`title_virtual_free`] for the title's imports of `VirtualFree`, which
/// the rest of the system's DLLs serve as they are. When `VICTORY_SOFT_VIEWS`
/// is enabled, also intercepts `VirtualQuery` and `VirtualProtect` so title
/// queries/protects materialize soft views first.
pub(crate) fn virtual_free_module() -> HleModule {
    let soft = std::env::var_os("VICTORY_SOFT_VIEWS").is_some_and(|v| !v.is_empty() && v != "0");
    let mut exports = vec![crate::HleExport {
        name: "VirtualFree",
        address: title_virtual_free as *const () as usize,
    }];
    if soft {
        exports.push(crate::HleExport {
            name: "VirtualQuery",
            address: title_virtual_query as *const () as usize,
        });
        exports.push(crate::HleExport {
            name: "VirtualProtect",
            address: title_virtual_protect as *const () as usize,
        });
    }
    HleModule {
        name: "xmem-virtual-free",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports,
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's imports of `VirtualFree`, however it names their DLL,
    /// reach [`title_virtual_free`], which frees as the system does and
    /// passes placeholder splits through.
    #[test]
    fn the_titles_virtual_free_is_ours() {
        for dll in [
            "kernel32.dll",
            "KERNELBASE.dll",
            "api-ms-win-core-memory-l1-1-0.dll",
        ] {
            assert_eq!(
                crate::registry::lookup(dll, "VirtualFree"),
                Some(title_virtual_free as *const () as usize),
                "{dll}"
            );
        }
        // SAFETY: a fresh reservation of ours, freed through the export.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!p.is_null());
        assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
        assert_eq!(title_virtual_free(p, 0, MEM_RELEASE), 0, "freed already");
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        // Not under Rosetta (`victory_gpu::fault_tracking`).
        assert_eq!(watched == 0, victory_gpu::fault_tracking());
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    thread_local! {
        /// Views this thread mapped for the title (`map`).
        pub(super) static MAPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn mapping_what_shows_already_maps_nothing() {
        if soft_views() != 0 || alias_runs() {
            return;
        }
        let pages = allocate(2);
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                2 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let maps = || MAPS.with(std::cell::Cell::get);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let before = maps();
        // The same pages at the same address: nothing to do.
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let scattered = [a, a.wrapping_byte_add(PAGE)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(scattered.as_ptr(), 2, pages.as_ptr()),
            1
        );
        assert_eq!(maps(), before);
        // The GPU's page-mapping copy, made twice: the second maps nothing.
        assert!(map_alias(b as u64, a as u64, 2 * PAGE as u64));
        assert_eq!(maps(), before + 2);
        assert!(map_alias(b as u64, a as u64, 2 * PAGE as u64));
        assert!(map_alias(
            b.wrapping_byte_add(PAGE) as u64,
            a.wrapping_byte_add(PAGE) as u64,
            PAGE as u64
        ));
        assert_eq!(maps(), before + 2);
        // Another page, or one page of the range changed, maps again.
        assert!(map_alias(
            b as u64,
            a.wrapping_byte_add(PAGE) as u64,
            PAGE as u64
        ));
        assert_eq!(maps(), before + 3);
        // SAFETY: both mapped read-write, showing the second page.
        unsafe {
            a.wrapping_byte_add(PAGE).cast::<u8>().write(6);
            assert_eq!(b.cast::<u8>().read(), 6);
        }
        // Pages swapped at `a`: both differ, so both map again.
        let swapped = [pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(a, 2, swapped.as_ptr()), a);
        assert_eq!(maps(), before + 5);
        // SAFETY: mapped read-write; `a` shows the second page now.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 6);
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn allocator_refusal_report_names_apu_heap_and_system_commit() {
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = allocator_refusal_message(4 * MIB, Some(&info));
        assert!(report.contains("host allocator refused 4194304 bytes of APU heap memory"));
        assert!(report.contains("System commit: 2 MiB of 3 MiB in use"));
        assert!(report.contains("Windows paging file size"));
        let fallback = allocator_refusal_message(4 * MIB, None);
        assert!(fallback.contains("4194304 bytes of APU heap memory"));
        assert!(!fallback.contains("System commit:"));
    }

    /// Renderer port 1: a heap taken in one call and mapped in pieces out of
    /// address order ends up one stretch of its section, on the buffer's
    /// pages, and is the GPU's until part of it is unmapped.
    #[test]
    fn the_32_bit_heap_is_ported_in_address_order() {
        if !victory_gpu::alias_buffers() {
            return;
        }
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_NOACCESS,
        );
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        let pages = allocate(4);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        let map = |address: *mut c_void, pages: &[usize]| {
            port(&mut physical(), address as usize, pages);
            XMemMapPhysicalPages(address, pages.len(), pages.as_ptr())
        };
        // The last two pages' place first, from the array's start.
        assert_eq!(map(at(2), &pages[..2]), at(2));
        assert!(
            physical().pages[&pages[0]].section.ported.get().is_some(),
            "a host that aliases buffers ports the heap"
        );
        let published = || {
            physical()
                .ported
                .iter()
                .any(|p| p.base == base as usize && p.published)
        };
        assert!(!published(), "half of it is not mapped yet");
        assert_eq!(map(base, &pages[2..]), base);
        assert!(published());
        let index = |number: usize| physical().pages[&number].section.clone();
        let indices: Vec<usize> = pages.iter().map(|p| physical().pages[p].index).collect();
        assert_eq!(indices, [2, 3, 0, 1]);
        // Title views, our own view of the section and the buffer are the
        // same pages.
        let whole = index(pages[0]).whole().expect("the buffer's view");
        for page in 0..4 {
            // SAFETY: mapped read-write; four pages in the buffer.
            unsafe {
                at(page).cast::<u32>().write_volatile(page as u32 + 7);
                assert_eq!(((whole + page * PAGE) as *const u32).read_volatile(), page as u32 + 7);
            }
        }
        // Mapped already: nothing changes places any more.
        port(&mut physical(), base as usize, &pages[..2]);
        assert_eq!(physical().pages[&pages[0]].index, 2);
        assert_eq!(
            XMemMapPhysicalPages(at(1), 1, std::ptr::null()),
            at(1),
            "unmaps one page"
        );
        assert!(!published(), "part of it is gone");
        // SAFETY: the views left of the cut one are still mapped.
        unsafe {
            assert_eq!(at(0).cast::<u32>().read_volatile(), 7);
            assert_eq!(at(3).cast::<u32>().read_volatile(), 10);
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// `VICTORY_UNIFIED`: physical-page views remap onto one [`SharedPages`]
    /// buffer, publish zero-copy to `victory_gpu`, stay coherent across
    /// aliased views and DirectStorage `write_physical`/`page_window` writes,
    /// and re-publish cleanly when a middle-page unmap splits a view.
    #[test]
    fn unified_physical_pages_remap_publish_alias_and_split() {
        if !victory_gpu::alias_buffers() {
            return;
        }
        let pages = allocate(3);
        let section = physical().pages[&pages[0]].section.clone();
        if section.init_unified().is_none() {
            assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
            return;
        }
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);

        // Map all 3 pages at `a` and alias page 2 at `b`.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages[2..].as_ptr()), b);

        // `whole()` uses the unified buffer's CPU view; CPU writes and
        // DirectStorage page writes are visible at both views immediately.
        let whole = section.whole().expect("unified whole view");
        // SAFETY: mapped read-write across 3 pages.
        unsafe {
            at(a, 0).cast::<u32>().write_volatile(0x1111_2222);
            at(a, 2).cast::<u32>().write_volatile(0x3333_4444);
            assert_eq!(b.cast::<u32>().read_volatile(), 0x3333_4444);
            assert_eq!(((whole + 2 * PAGE) as *const u32).read_volatile(), 0x3333_4444);
        }
        assert!(write_physical(&pages[2..], 16, &[0xaa, 0xbb, 0xcc, 0xdd]));
        // SAFETY: mapped read-write.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(b.cast::<u8>().add(16), 4), [0xaa, 0xbb, 0xcc, 0xdd]);
            assert_eq!(
                std::slice::from_raw_parts(at(a, 2).cast::<u8>().add(16), 4),
                [0xaa, 0xbb, 0xcc, 0xdd]
            );
        }
        let mut win = page_window(&pages[..1], 32, 4).expect("unified page_window");
        win.bytes().copy_from_slice(&[1, 2, 3, 4]);
        drop(win);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { std::slice::from_raw_parts(a.cast::<u8>().add(32), 4) }, [1, 2, 3, 4]);

        // Unmapping the middle page splits `a` into two published views and
        // preserves both ends' data.
        assert_eq!(XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()), at(a, 1));
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // SAFETY: both remaining sub-views are still mapped onto `shared`.
        unsafe {
            assert_eq!(a.cast::<u32>().read_volatile(), 0x1111_2222);
            assert_eq!(at(a, 2).cast::<u32>().read_volatile(), 0x3333_4444);
            assert_eq!(b.cast::<u32>().read_volatile(), 0x3333_4444);
        }
        // Unmap everything cleanly.
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        #[cfg(feature = "diagnostics")]
        if std::env::var("VICTORY_PHYSICAL_TILES").as_deref() == Ok("1") {
            let physical = physical();
            assert!(
                physical.pages[&pages[0]].section.shared.is_some(),
                "the test must use shared physical pages"
            );
        }
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Each mapping knows the other (the GPU side's change tracking).
        let others = |p: *mut c_void| {
            let mut out = Vec::new();
            aliases(p as usize, PAGE, &mut out);
            out.into_iter().map(|(_, a)| a).collect::<Vec<_>>()
        };
        assert_eq!(others(at(a, 2)), [at(b, 1) as usize]);
        assert_eq!(others(at(b, 1)), [at(a, 2) as usize]);
        assert!(others(a).is_empty());
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        let mut both = others(at(a, 2));
        both.sort_unstable();
        assert_eq!(both, [b as usize, at(b, 1) as usize]);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(others(at(a, 2)), [at(b, 1) as usize], "unmapped views are forgotten");
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through our view of its section.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// A page mapped at a second address while a window writes it is
    /// reported there too when the window is done (the title maps streamed
    /// pages into its GPU heap while their reads decode); an address that
    /// stopped showing it meanwhile is not.
    #[test]
    fn page_windows_report_where_the_pages_show_when_done() {
        let pages = allocate(1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        REPORTED.with(|r| r.borrow_mut().clear());
        let mut window = page_window(&pages, 0, 16).expect("one run");
        // Mapped at `b`, unmapped from `a`, while the bytes are written.
        assert_eq!(XMemMapPhysicalPages(b, 1, pages.as_ptr()), b);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        window.bytes().fill(3);
        drop(window);
        assert_eq!(REPORTED.with(|r| r.borrow().clone()), [b as usize]);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 3);
        // `write_physical` the same way.
        REPORTED.with(|r| r.borrow_mut().clear());
        assert!(write_physical(&pages, 0, &[4]));
        assert_eq!(REPORTED.with(|r| r.borrow().clone()), [b as usize]);
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn page_writes_share_one_view_of_their_section() {
        let a = allocate(3);
        let slice = |p| physical().pages.get(&p).cloned().expect("known page");
        let section = Arc::downgrade(&slice(a[0]).section);
        // Every request on the section goes through the same view, each
        // page at its place in it, with no view of its own to map and unmap.
        let (first, third) = (
            View::map(&slice(a[0]), 1).expect("mapped"),
            View::map(&slice(a[2]), 1).expect("mapped"),
        );
        assert_eq!(third.at - first.at, 2 * PAGE);
        assert!(first.own.is_none() && third.own.is_none());
        let at = first.at;
        drop((first, third));
        assert_eq!(View::map(&slice(a[1]), 2).expect("mapped").at, at + PAGE);
        assert!(write_physical(&a, 2 * PAGE + 3, &[4, 5]));
        assert_eq!(page_bytes(a[2])[3..5], [4, 5]);
        // The view lives as long as the section: until its pages are freed.
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert!(section.upgrade().is_none());
    }

    #[test]
    fn section_mb_splits_allocation_and_spans_writes() {
        assert_eq!(pages_per_section(2), Some(32));
        assert_eq!(pages_per_section(0), None);
        // Simulate a 2 MiB section split directly via `create_section` +
        // `write_physical`/`page_window` across a section boundary.
        let mut p1 = vec![0usize; 32];
        let mut p2 = vec![0usize; 6];
        let (mut n1, mut n2) = (32, 6);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n1, p1.as_mut_ptr()), 1);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n2, p2.as_mut_ptr()), 1);
        let mut all = p1;
        all.extend_from_slice(&p2);
        let data: Vec<u8> = (0..3 * PAGE).map(|i| (i % 251) as u8).collect();
        assert!(page_window(&all, 30 * PAGE + 7, 3 * PAGE).is_none());
        assert!(write_physical(&all, 30 * PAGE + 7, &data));
        let mut read = Vec::new();
        for &p in &all[30..34] {
            read.extend_from_slice(&page_bytes(p));
        }
        assert_eq!(&read[7..7 + 3 * PAGE], &data[..]);
        assert_eq!(XMemFreePhysicalPages(all.len(), all.as_ptr()), 1);
    }

    fn test_placeholder(pages: usize) -> *mut c_void {
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            pages * PAGE,
            PAGES_64K | MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null());
        p
    }

    #[test]
    fn map_runs_coalesces_consecutive_alias_pages() {
        let mut pages = vec![0usize; 4];
        let mut n = 4;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = test_placeholder(4);
        let b = test_placeholder(4);
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        // SAFETY: mapped 4 pages at `a`.
        unsafe {
            for k in 0..4 {
                a.cast::<u8>().add(k * PAGE).write((0x10 + k) as u8);
            }
        }
        MAPS.with(|m| m.set(0));
        assert!(alias_as(b as u64, a as u64, (4 * PAGE) as u64, true, false));
        // Coalesced into 1 view instead of 4 per-page views.
        assert_eq!(MAPS.with(|m| m.get()), 1);
        // SAFETY: mapped 4 pages at `b`.
        unsafe {
            for k in 0..4 {
                assert_eq!(b.cast::<u8>().add(k * PAGE).read(), (0x10 + k) as u8);
            }
        }
        // Unmap and re-map over the coalesced hole: still 1 view.
        assert!(alias_as(b as u64, 0, (4 * PAGE) as u64, true, false));
        MAPS.with(|m| m.set(0));
        assert!(alias_as(b as u64, a as u64, (4 * PAGE) as u64, true, false));
        assert_eq!(MAPS.with(|m| m.get()), 1);
        assert!(alias_as(b as u64, 0, (4 * PAGE) as u64, true, false));
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        assert_ne!(title_virtual_free(a, 0, MEM_RELEASE), 0);
        assert_ne!(title_virtual_free(b, 0, MEM_RELEASE), 0);
    }

    #[test]
    fn soft_views_read_write_unmap_and_materialize_on_fault() {
        use_soft_views();
        let mut pages = vec![0usize; 4];
        let mut n = 4;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let pool = test_placeholder(4);
        let heap = test_placeholder(4);
        assert_eq!(XMemMapPhysicalPages(pool, 4, pages.as_ptr()), pool);
        // SAFETY: 4 mapped pages at `pool`.
        unsafe {
            for k in 0..4 {
                pool.cast::<u8>().add(k * PAGE + 12).write((0x40 + k) as u8);
            }
        }
        // Map into `heap` as a soft copy: 0 host MapViewOfFile3 calls!
        MAPS.with(|m| m.set(0));
        assert!(alias_as(heap as u64, pool as u64, (3 * PAGE) as u64, false, true));
        assert_eq!(MAPS.with(|m| m.get()), 0);
        assert_eq!(soft_runs(heap as usize, 4 * PAGE), vec![(heap as usize, 3 * PAGE)]);
        assert!(soft_runs(heap as usize + 3 * PAGE, PAGE).is_empty());

        // `soft_read` reads straight from the section's persistent view.
        let mut buf = [0u8; 4];
        assert_eq!(soft_read(heap as usize + PAGE + 12, buf.as_mut_ptr(), 1), (true, 1));
        assert_eq!(buf[0], 0x41);

        // `soft_write` writes straight into the section's persistent view, visible in `pool`.
        let pat = [0xde, 0xad, 0xbe, 0xef];
        assert_eq!(soft_write(heap as usize + 2 * PAGE + 16, pat.as_ptr(), 4), (true, 4));
        // SAFETY: `pool` is mapped and shares the backing pages.
        let seen = unsafe { std::slice::from_raw_parts(pool.cast::<u8>().add(2 * PAGE + 16), 4) };
        assert_eq!(seen, &pat);

        // Partial unmap of the middle page splits the soft view without touching host mappings.
        assert!(alias_as((heap as usize + PAGE) as u64, 0, PAGE as u64, false, true));
        assert_eq!(
            soft_runs(heap as usize, 4 * PAGE),
            vec![(heap as usize, PAGE), (heap as usize + 2 * PAGE, PAGE)]
        );

        // A real CPU read to the soft view faults into VEH, materializes page 0, and returns 0x40!
        // SAFETY: VEH materializes the soft view on fault.
        let v = unsafe { heap.cast::<u8>().add(12).read_volatile() };
        assert_eq!(v, 0x40);
        assert_eq!(soft_runs(heap as usize, 4 * PAGE), vec![(heap as usize + 2 * PAGE, PAGE)]);

        // `XMemVirtualQuery` materializes page 2 as committed RW memory.
        // SAFETY: page 2 of the heap's four.
        let info = query(unsafe { heap.cast::<u8>().add(2 * PAGE) }.cast());
        assert_eq!(info.host.State, MEM_COMMIT);
        assert!(soft_runs(heap as usize, 4 * PAGE).is_empty());

        // Cleanup.
        assert!(alias_as(heap as u64, 0, (4 * PAGE) as u64, false, true));
        assert_eq!(XMemMapPhysicalPages(pool, 4, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        assert_ne!(title_virtual_free(pool, 0, MEM_RELEASE), 0);
        assert_ne!(title_virtual_free(heap, 0, MEM_RELEASE), 0);
    }
}

/// The space below 4 GiB, which the title's 32-bit memory (`XMemVirtualAlloc`
/// with the 32-bit address flag) has to fit in.
const FOUR_GIB: usize = 1 << 32;

/// Guards over the space below 4 GiB. Windows places allocations bottom up,
/// so the host's own memory (the driver's, heaps, the shader and pipeline
/// caches read at startup) filled it first: with a large pipeline cache only
/// 22 MB was left, in pieces, when Grand Theft Auto VI asked for a 185 MB
/// 32-bit placeholder at startup, the request was refused
/// (`ERROR_NOT_ENOUGH_MEMORY`) and the title stopped at an assertion. The
/// debug layer's memory did the same. So the free space below 4 GiB is
/// reserved at startup, past [`low_guards::SLACK`] left for the host, and a
/// 32-bit request that finds no room releases guards and tries again.
pub mod low_guards {
    use std::sync::Mutex;

    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    use super::FOUR_GIB;

    /// Free space left to the host below 4 GiB (the lowest free space).
    pub(crate) const SLACK: usize = 256 << 20;
    /// The allocation granularity of Windows.
    const GRANULE: usize = 64 << 10;

    /// The guards, `(base, bytes)`.
    static GUARDS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn guards() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        GUARDS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The free runs in `[from, to)`, granule-aligned.
    fn free_runs(from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut at = from.max(GRANULE);
        while at < to {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let base = m.BaseAddress as usize;
            let end = (base + m.RegionSize).min(to);
            if m.State == MEM_FREE {
                let (start, end) = (
                    base.max(from).next_multiple_of(GRANULE),
                    end & !(GRANULE - 1),
                );
                if end > start {
                    runs.push((start, end - start));
                }
            }
            at = base + m.RegionSize;
        }
        runs
    }

    /// Reserves `[base, base + bytes)` as a guard; false if something took it.
    fn guard(base: usize, bytes: usize) -> bool {
        // SAFETY: a reservation of free address space; nothing refers to it.
        let at = unsafe { VirtualAlloc(base as *const _, bytes, MEM_RESERVE, PAGE_NOACCESS) };
        at as usize == base
    }

    /// Reserves the free space below 4 GiB but the lowest [`SLACK`]. Call
    /// once, before the host allocates much (the GPU device, the caches).
    pub fn install() {
        let mut guards = guards();
        let mut slack = SLACK;
        for (mut base, mut bytes) in free_runs(0, FOUR_GIB) {
            let left = slack.min(bytes);
            (base, bytes, slack) = (base + left, bytes - left, slack - left);
            if bytes > 0 && guard(base, bytes) {
                guards.push((base, bytes));
            }
        }
        let total: usize = guards.iter().map(|g| g.1).sum();
        tracing::info!(
            guards = guards.len(),
            mb = total >> 20,
            "space below 4 GiB kept for the title"
        );
    }

    /// Try the smallest fitting guards first, then try smaller guards in
    /// descending size order. A replacement guard cannot be retried here.
    pub(crate) fn retry(
        bytes: usize,
        mut allocate: impl FnMut() -> *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};

        // Preserve the allocation error across address queries and reservations.
        // SAFETY: reads this thread's last-error value.
        let mut error = unsafe { GetLastError() };
        let mut guards = guards();
        let mut candidates = guards.clone();
        candidates.sort_unstable_by_key(|&(_, size)| {
            let fits = size >= bytes;
            (!fits, if fits { size } else { usize::MAX - size })
        });
        for (base, size) in candidates {
            // SAFETY: our own reservation, with no allocations inside it.
            if unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) } == 0 {
                continue;
            }
            guards.retain(|&(b, _)| b != base);
            let at = allocate();
            // SAFETY: reads this thread's last-error value.
            error = unsafe { GetLastError() };
            for (start, len) in free_runs(base, base + size) {
                if guard(start, len) {
                    guards.push((start, len));
                }
            }
            if !at.is_null() {
                return at;
            }
        }
        // SAFETY: sets this thread's last-error value.
        unsafe { SetLastError(error) };
        std::ptr::null_mut()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        static TEST: Mutex<()> = Mutex::new(());

        #[test]
        fn a_refused_retry_leaves_the_guards_in_place() {
            let _one = TEST.lock().unwrap();
            // SAFETY: a fresh reservation, released at once.
            let hole =
                unsafe { VirtualAlloc(std::ptr::null(), 4 * GRANULE, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!hole.is_null());
            let first = hole as usize;
            // SAFETY: ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
            assert!(guard(first, 4 * GRANULE));
            guards().push((first, 4 * GRANULE));
            let mut attempts = 0;
            let result = retry(4 * GRANULE, || {
                attempts += 1;
                std::ptr::null_mut()
            });
            assert!(result.is_null());
            assert_eq!(attempts, 1);
            assert!(guards().contains(&(first, 4 * GRANULE)));
            guards().retain(|&(base, _)| base != first);
            // SAFETY: the guard the retry put back, ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
        }

        /// A released guard is guarded again around what took part of it.
        #[test]
        fn a_released_guard_is_guarded_again_around_what_took_it() {
            let _one = TEST.lock().unwrap();
            // A known hole of four granules: reserved, then freed.
            // SAFETY: a fresh reservation, released at once.
            let hole =
                unsafe { VirtualAlloc(std::ptr::null(), 4 * GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
                    as usize;
            assert_ne!(hole, 0);
            // SAFETY: ours.
            unsafe { VirtualFree(hole as *mut _, 0, MEM_RELEASE) };
            assert!(guard(hole, 4 * GRANULE));
            guards().push((hole, 4 * GRANULE));
            let taken = retry(GRANULE, || {
                // SAFETY: a reservation of the first granule at a known address.
                unsafe { VirtualAlloc(hole as *const _, GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
            }) as usize;
            assert_eq!(taken, hole);
            assert!(guards().contains(&(hole + GRANULE, 3 * GRANULE)));
            guards().retain(|&(b, _)| b != hole + GRANULE);
            // SAFETY: ours.
            unsafe {
                VirtualFree(taken as *mut _, 0, MEM_RELEASE);
                VirtualFree((hole + GRANULE) as *mut _, 0, MEM_RELEASE);
            }
        }
    }
}
