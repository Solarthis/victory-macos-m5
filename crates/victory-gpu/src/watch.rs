//! Which title memory changed since a host copy took it (decision 0007,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! The guard lock is shared: a write fault and a copy taking pages hold it
//! for reading and lock only the stripes of the pages they change
//! ([`Stripe`]), so faults wait only for whoever changes pages near theirs
//! (Wine serializes `VirtualProtect` itself; with one lock the faults waited
//! 60-75 ms a world frame for the copies' calls). What changes trackers,
//! mappings or ranges of any size holds it alone.
//!
//! A page faulting again and again rests ([`Policy`]): a buffer copy taking
//! it within the rest leaves it open and keeps it changed, so it is copied
//! at every take, and the first take after the rest guards it again.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.
//!
//! Under Rosetta (Wine on macOS) memory is tracked only when asked for, with
//! the stores Rosetta cannot resume rewritten at load time: see
//! [`fault_tracking`].
//!
//! What this costs is system calls: Wine runs `VirtualProtect`,
//! `VirtualQuery` and `GetWriteWatch` one at a time under its one
//! virtual-memory lock, 100-160 us each in a world frame, and a page of the
//! runtime's page mappings is a view of its own, so a call covers one page.
//! The `VICTORY_PROTECT_*` switches ([`Narrow`]) make fewer of them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

/// Whether title writes may fault into a tracker: the guards here and the
/// write watch of the runtime's pools (`victory_hle`'s `XMemVirtualAlloc`,
/// which Wine emulates with page protection). Every store that hits a
/// tracked page must be resumed after the fault. Rosetta cannot resume
/// some: it prints `unexpectedly need to EmulateForward on a synchronous
/// exception` and the process hangs (VIctory-macOS issue #1). On macOS 27
/// those are AVX masked stores that start in writable memory and end in a
/// protected page, and `vcvtps2ph` stores anywhere in one; the loader
/// rewrites both as plain stores whenever tracking runs under Rosetta
/// ([`stores_need_patching`]). Earlier Rosetta also stops on a plain 32-byte
/// `vmovups` across pages (macOS 26.6, #1), and #144 hung on an M1 with
/// both switches on, so under Rosetta tracking stays off unless
/// `VICTORY_FAULT_TRACKING=1` asks for it. Without tracking, copies take
/// their memory whole every time, as they do for memory that is not the
/// runtime's (tens of GB per world frame, #50). `0` turns tracking off
/// anywhere. Tests keep it on: their stores do not cross pages.
pub fn fault_tracking() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        decide(
            std::env::var("VICTORY_FAULT_TRACKING").ok().as_deref(),
            cfg!(test) || !rosetta(),
        )
    });
    *ON
}

/// Whether tracking runs under Rosetta, so the stores Rosetta cannot resume
/// after a fault must be rewritten at load time (`victory_loader::masked`).
pub fn stores_need_patching() -> bool {
    fault_tracking() && rosetta()
}

/// `fault_tracking` from the variable's value and the default.
fn decide(var: Option<&str>, default: bool) -> bool {
    match var {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

/// Whether x86-64 code here runs under Rosetta: Wine on macOS, whose
/// x86-64 Wine only runs that way on the Apple silicon Macs D3DMetal needs.
pub fn rosetta() -> bool {
    use std::ffi::{CStr, c_char};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type HostVersion = unsafe extern "C" fn(*mut *const c_char, *mut *const c_char);
    // SAFETY: ntdll is always loaded and both names end with a NUL. Wine's
    // `wine_get_host_version` (cdecl, two out pointers) sets them to static
    // strings: the host's `uname` system name and release.
    unsafe {
        let Some(f) = GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_host_version".as_ptr().cast(),
        ) else {
            return false;
        };
        let f: HostVersion = std::mem::transmute(f);
        let (mut sysname, mut release) = (std::ptr::null(), std::ptr::null());
        f(&mut sysname, &mut release);
        !sysname.is_null() && CStr::from_ptr(sysname) == c"Darwin"
    }
}

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// Whether a host buffer copy's take guards the changed pages its range
/// holds only in part, and keeps which bytes of them the copy holds
/// (`VICTORY_MEM_SUBPAGE`: `1`, or `abK` from draw-cost A/B stage K; off by
/// default). After ScarlettPort's sub-page refreshes (`memopt.rs` of its
/// 0.4.5 engine, `a07a66d`), which mend the same rule in a write-watch
/// design.
///
/// Without it such a page is copied in part and stays changed: every
/// refresh of a small range (a constant buffer, a root view cut to what its
/// program reads, the ends of a view) copies its bytes again, written or
/// not, until a refresh takes the whole page. With it the page is guarded
/// like a whole one and the copy keeps the byte ranges it took ([`Part`]);
/// a later take copies only what they do not hold, and the first write
/// makes the page changed again, which drops them. The evidence is the
/// whole page's: exact.
///
/// The price is a guard: a page the title writes every frame then faults
/// once a frame where it was only copied in part before. Pages armed for
/// shaders' writes, with bytes saved or resting, are left as they were.
/// While it is off (an `abK` stage below K), a take drops the parts it
/// meets: their pages count as changed again, as without the switch, so
/// one A/B stage does not lend its parts to the next.
pub(crate) fn subpage() -> bool {
    #[cfg(test)]
    {
        // A test thread's own setting, or the whole suite's.
        tests::SUBPAGE.with(std::cell::Cell::get)
            || std::env::var_os("VICTORY_MEM_SUBPAGE").is_some_and(|v| v == "1")
    }
    #[cfg(not(test))]
    {
        static ON: LazyLock<crate::drawcost::Experiment> = LazyLock::new(|| {
            crate::drawcost::Experiment::parse(std::env::var("VICTORY_MEM_SUBPAGE").ok().as_deref(), false)
        });
        ON.on()
    }
}

/// Pages held in part ([`Part`]) in every tracker: none, and a take does
/// not look for any.
static PARTS: AtomicU64 = AtomicU64::new(0);

/// Most byte ranges kept for one page: past it the page counts as changed
/// again (copied in part until a take holds it whole, as without parts).
const MOST_PARTS: usize = 64;

/// What a host buffer copy holds of a page it took only in part
/// ([`subpage`]), while the page is not changed: byte ranges, as offsets in
/// the page, sorted, apart and not touching; and whether nothing was mapped
/// there (its other bytes read as zeros, nothing to copy).
#[derive(Debug, Default)]
struct Part {
    held: Vec<(u32, u32)>,
    zero: bool,
}

impl Part {
    /// The pieces of `[lo, hi)` (offsets in the page) it does not hold, in
    /// order; then it holds `[lo, hi)` too.
    fn gaps(&mut self, lo: u32, hi: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut at = lo;
        for &(a, e) in &self.held {
            if e <= at {
                continue;
            }
            if a >= hi {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = e;
            if at >= hi {
                break;
            }
        }
        if at < hi {
            out.push((at, hi));
        }
        self.add(lo, hi);
        out
    }

    /// Holds `[lo, hi)` too (ranges that overlap or touch it join it).
    fn add(&mut self, lo: u32, hi: u32) {
        if lo >= hi {
            return;
        }
        let i = self.held.partition_point(|&(_, e)| e < lo);
        let j = self.held.partition_point(|&(a, _)| a <= hi);
        let (mut a, mut e) = (lo, hi);
        if i < j {
            a = a.min(self.held[i].0);
            e = e.max(self.held[j - 1].1);
        }
        self.held.splice(i..j, [(a, e)]);
    }

    /// Whether it holds all of `[lo, hi)`.
    fn covers(&self, lo: u32, hi: u32) -> bool {
        let i = self.held.partition_point(|&(_, e)| e <= lo);
        self.held.get(i).is_some_and(|&(a, e)| a <= lo && e >= hi)
    }
}

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty),
/// whether it is a host buffer copy's (the only trackers [`retake`] marks),
/// and whether its hot pages may rest open instead of re-guarding on every take.
struct Changed(Mutex<BTreeSet<usize>>, Mutex<Saved>, Option<u32>, bool, bool);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| DIRTY[bit as usize / 64].load(Ordering::Acquire) & 1 << (bit % 64) == 0)
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS.lock().unwrap_or_else(|e| e.into_inner()).0.push(bit);
        }
        let parts = self.1.get_mut().unwrap_or_else(|e| e.into_inner()).parts.len();
        if parts > 0 {
            PARTS.fetch_sub(parts as u64, Ordering::Relaxed);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages), with what the copy took of the page since
/// laid over them ([`Tracked::refreshed`]).
#[derive(Default)]
struct Saved {
    /// The armed pages as runs `[first, last)`, sorted, apart and not
    /// touching (runs armed that meet merge): a root view declares its
    /// copy from its address to the end, the world's 174 MB heap many
    /// times a submission, and a set entry per page cost 30 microseconds a
    /// declaration; descriptor tables arm many sub-ranges end to end, and
    /// the write handler checks a page under the guards' lock.
    armed: Vec<(usize, usize)>,
    /// Pages of those runs that are not armed any more.
    unarmed: BTreeSet<usize>,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
    /// Pages a buffer copy took while they rest ([`Policy`]): they stay
    /// changed with no write to say so, so their `bytes` are what the copy
    /// holds ([`Tracked::refreshed`]), armed or not, and copy-back tells the
    /// shaders' writes from them.
    rested: BTreeSet<usize>,
    /// Pages not changed that the copy holds only in part ([`subpage`]),
    /// and what it holds of each. Meaningful only while the page is not
    /// changed: a take finding it changed drops its part.
    parts: BTreeMap<usize, Part>,
}

impl Saved {
    /// Whether page `page` may be held in part ([`subpage`]): nothing armed,
    /// saved or resting there, which copy-back reads as the copy's bytes
    /// from before (a part holds only some of them).
    fn may_hold_part(&self, page: usize) -> bool {
        !self.armed(page) && !self.bytes.contains_key(&page) && !self.rested.contains(&page)
    }

    /// Drops what it held in part of `page`, if anything.
    fn drop_part(&mut self, page: usize) -> bool {
        let dropped = self.parts.remove(&page).is_some();
        if dropped {
            PARTS.fetch_sub(1, Ordering::Relaxed);
        }
        dropped
    }

    /// Whether page `page` is armed.
    fn armed(&self, page: usize) -> bool {
        // The first run ending after `page` is the only one that can hold it.
        let i = self.armed.partition_point(|&(_, last)| last <= page);
        self.armed.get(i).is_some_and(|&(first, _)| first <= page) && !self.unarmed.contains(&page)
    }

    /// Arms pages `[first, last)`.
    fn arm(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if !self.unarmed.is_empty() {
            let pages: Vec<usize> = self.unarmed.range(first..last).copied().collect();
            for page in pages {
                self.unarmed.remove(&page);
            }
        }
        // Runs `[lo, hi)` overlap or touch the new one: it replaces them.
        let lo = self.armed.partition_point(|&(_, b)| b < first);
        let hi = self.armed.partition_point(|&(a, _)| a <= last);
        if lo + 1 == hi && self.armed[lo].0 <= first && last <= self.armed[lo].1 {
            return;
        }
        let run = if lo < hi {
            (self.armed[lo].0.min(first), self.armed[hi - 1].1.max(last))
        } else {
            (first, last)
        };
        self.armed.splice(lo..hi, [run]);
    }
}

impl Changed {
    /// Page `page` was taken: what it saved of it is stale, and the copy
    /// holds all of it (no part).
    fn taken(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.bytes.remove(&page);
        saved.rested.remove(&page);
        saved.drop_part(page);
    }

    /// Whether it holds a page in part ([`Part`]).
    fn has_parts(&self) -> bool {
        PARTS.load(Ordering::Relaxed) != 0 && !self.1.lock().unwrap_or_else(|e| e.into_inner()).parts.is_empty()
    }

    /// Pages `pages`, which a take would have guarded, stay open to rest.
    fn rest(&self, pages: &[usize]) {
        if !pages.is_empty() {
            self.1.lock().unwrap_or_else(|e| e.into_inner()).rested.extend(pages);
        }
    }

    /// Page `page` shows other memory now: what a rest kept of it is of the
    /// memory before.
    fn remapped(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.rested.remove(&page) {
            saved.bytes.remove(&page);
        }
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it. Not for a page held in part
    /// ([`Part`]): the copy's other bytes are not the title's, so these are
    /// not the copy's from before, and copy-back keeps the title's bytes
    /// there (as before parts, when such a page stayed changed).
    fn save(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed(page) || saved.bytes.contains_key(&page) || saved.parts.contains_key(&page) {
            return;
        }
        let mut bytes = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
    /// Made without the guard lock ([`track_copy_within`] with `defer`):
    /// set until its pages' holders name it ([`register_pending`]).
    pending: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// Trackers made without the guard lock, with their pages and the flag
/// they clear once registered ([`register_pending`]).
type Pending = (Vec<usize>, Arc<Changed>, Arc<std::sync::atomic::AtomicBool>);

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

/// Whether [`PENDING`] holds any (set and cleared under its lock).
static PENDING_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Wakes the registrar thread ([`start_registrar`]).
static PENDING_WAKE: std::sync::Condvar = std::sync::Condvar::new();

/// Registers every tracker made without the lock: their pages' holders
/// name them from now on. The caller holds the guard lock alone (every
/// [`guards`] does this first, so a holder alone never sees a tracker
/// half-made). Until then such a tracker holds all its pages as changed:
/// a write it misses meanwhile is copied at its first take, which waits for
/// this ([`Tracked::ensure_registered`]).
fn register_pending(g: &mut Held) {
    if !PENDING_ANY.load(Ordering::Acquire) {
        return;
    }
    let pending = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        PENDING_ANY.store(false, Ordering::Release);
        std::mem::take(&mut *p)
    };
    crate::drawcost::add(crate::drawcost::K::ExactRegistered, pending.len() as u64);
    for (pages, changed, flag) in pending {
        for page in pages {
            g.holders.entry(page).or_default().push(changed.clone());
        }
        flag.store(false, Ordering::Release);
    }
}

/// The registrar: a thread that takes the guard lock alone whenever
/// trackers wait to be registered and registers all of them at once, so
/// that the threads making exact copies never wait for the lock (each such
/// wait was ~0.2-0.7 ms in the deep robbery scene, behind faults and
/// refreshes holding the lock shared).
fn start_registrar() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory guard registrar".into()).spawn(|| {
            loop {
                {
                    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    while p.is_empty() {
                        p = PENDING_WAKE.wait(p).unwrap_or_else(|e| e.into_inner());
                    }
                }
                let _taking = crate::drawcost::span(crate::drawcost::K::ExactRegistrarTicks);
                crate::drawcost::add(crate::drawcost::K::ExactRegistrarRounds, 1);
                drop(guards());
            }
        });
        if let Err(error) = spawned {
            tracing::warn!(%error, "no guard registrar thread: trackers made without the lock wait for their first take");
        }
    });
}

/// What changes only with the guard lock held alone.
struct Guards {
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// [`Narrow::Own`]: runs of pages `first -> (last, address)` the
    /// runtime also shows in a view of its own, from `address` on (xmem: the
    /// section's whole view), as it told when it mapped them
    /// ([`title_memory_shown_from`]); until they are remapped.
    own: BTreeMap<usize, (usize, usize)>,
}

static GUARDS: RwLock<Guards> = RwLock::new(Guards {
    holders: BTreeMap::new(),
    busy: Vec::new(),
    alias_of: BTreeMap::new(),
    own: BTreeMap::new(),
});

/// What a fault and a take change of single pages: locked per stripe, by
/// whoever shares the guard lock.
struct Stripe {
    /// Blocks (pages) we made read-only.
    protected: BTreeSet<usize>,
    /// Pages written lately by a fault ([`Policy`]).
    faulted: BTreeMap<usize, Faulted>,
    /// [`Narrow::Known`]: pages found to be the runtime's memory with
    /// something mapped, and the page their region was known to end before
    /// ([`RuntimeRegions::region`]): not asked about again while trackers
    /// hold them and nothing remaps them. Only that answer is kept: a page
    /// with nothing mapped is asked about at each take, as before.
    known: BTreeMap<usize, usize>,
}

/// Stripes, one per bit of [`Held::mask`].
const STRIPES: usize = 64;
/// Consecutive pages a stripe holds in a row.
const STRIPE_PAGES: usize = 16;
/// Pages a take guards before it lets go of the guard lock for the faults
/// and mappings waiting.
const BATCH: usize = 64;

static STRIPE: [Mutex<Stripe>; STRIPES] = [const {
    Mutex::new(Stripe { protected: BTreeSet::new(), faulted: BTreeMap::new(), known: BTreeMap::new() })
}; STRIPES];

fn stripe_of(page: usize) -> usize {
    page / STRIPE_PAGES % STRIPES
}

/// Ways to make fewer protection calls, each switched by a variable: off
/// unless set, `1` on, `abK` on from draw-cost A/B stage K
/// (`crate::drawcost::Experiment`). Measured in opus-protect.md.
#[derive(Clone, Copy)]
pub(crate) enum Narrow {
    /// `VICTORY_PROTECT_KNOWN`: a page found to be the runtime's mapped
    /// memory is not asked about again while trackers hold it and nothing
    /// remaps it ([`Stripe::known`]): guarding it again is one call
    /// (`VirtualProtect`), not three (and `GetWriteWatch`, `VirtualQuery`).
    Known,
    /// `VICTORY_PROTECT_MARK`: a write that reached a page through another
    /// mapping (DirectStorage through the section's own view, shaders into
    /// buffers the title's pages share) marks the page's trackers and
    /// leaves its guard ([`title_memory_written`]): nothing is about to
    /// write through the guarded address, so opening it only cost a call,
    /// and guarding it again at the next take another.
    Mark,
    /// `VICTORY_PROTECT_OWN`: copy-back writes into title pages go through
    /// the runtime's own view of them ([`write_own`]), past their guards:
    /// no call to open a page, none to guard it again, and the guard lock
    /// shared, not alone, for all of a copy's runs at once.
    Own,
    /// `VICTORY_PROTECT_REST`: pages written in consecutive presented
    /// frames rest for `VICTORY_PROTECT_REST_FRAMES` frames (8 unless
    /// given) instead of the time policy's milliseconds ([`Policy`]): at a
    /// few frames a second a page the title writes every frame never
    /// faulted twice within 100 ms, so it was guarded, faulted and opened
    /// again every frame.
    // Read only outside tests (`policy`); tests set the policy directly.
    #[cfg_attr(test, allow(dead_code))]
    Rest,
}

/// The switches' variables, in [`Narrow`] order.
#[cfg_attr(test, allow(dead_code))]
const NARROW: [&str; 4] =
    ["VICTORY_PROTECT_KNOWN", "VICTORY_PROTECT_MARK", "VICTORY_PROTECT_OWN", "VICTORY_PROTECT_REST"];

/// The switches, read once.
#[cfg(not(test))]
fn switches() -> &'static [crate::drawcost::Experiment; 4] {
    static SWITCHES: LazyLock<[crate::drawcost::Experiment; 4]> = LazyLock::new(|| {
        NARROW.map(|name| crate::drawcost::Experiment::parse(std::env::var(name).ok().as_deref(), false))
    });
    &SWITCHES
}

/// Whether `which` is on now. Tests switch them per thread.
#[inline]
pub(crate) fn narrow(which: Narrow) -> bool {
    #[cfg(test)]
    {
        tests::NARROWED.with(|n| n.get() >> which as u32 & 1 != 0)
    }
    #[cfg(not(test))]
    {
        switches()[which as usize].on()
    }
}

/// Whether `which` is asked for at all, now or from a later stage: what it
/// keeps must be kept up to date meanwhile.
pub(crate) fn narrow_asked(which: Narrow) -> bool {
    #[cfg(test)]
    {
        let _ = which;
        true
    }
    #[cfg(not(test))]
    {
        !matches!(switches()[which as usize], crate::drawcost::Experiment::Off)
    }
}

/// Whether the runtime is to say where its own views show the title's
/// pages ([`title_memory_shown_from`]): `VICTORY_PROTECT_OWN` is asked for
/// and memory is tracked.
pub fn own_views_asked() -> bool {
    fault_tracking() && narrow_asked(Narrow::Own)
}

/// The presented frame now (the frame policy's clock). Tests set their own.
fn frame_now() -> u64 {
    #[cfg(test)]
    {
        tests::FRAME.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        crate::queue::presented()
    }
}

/// The last write fault of a page: when, in which presented frame, whether
/// it came soon after the one before ([`Policy`]), and with the frame
/// policy, the frame its rest lasts until (0: none).
#[derive(Clone, Copy)]
struct Faulted {
    at: Instant,
    frame: u64,
    again: bool,
    until: u64,
}

impl Faulted {
    /// Whether the record still says something at `now`, in `frame`.
    fn recent(&self, now: Instant, frame: u64, policy: Policy) -> bool {
        if policy.frames > 0 {
            self.frame + 1 >= frame || self.until + 1 >= frame
        } else {
            now.saturating_duration_since(self.at) <= policy.window
        }
    }
}

/// When a written page rests: one whose write faults twice within `window`
/// is not guarded again by a buffer copy until `rest` has passed since the
/// last, so a page the title writes continuously faults once a rest, not
/// once a take. With `frames` ([`Narrow::Rest`]), by presented frames
/// instead: one whose write faults in two frames in a row, or in the frame
/// after a rest of its ended, rests for `frames` frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Policy {
    rest: Duration,
    window: Duration,
    frames: u64,
}

const NO_REST: Policy = Policy { rest: Duration::ZERO, window: Duration::ZERO, frames: 0 };

impl Policy {
    /// From `VICTORY_GUARD_REST` and `VICTORY_GUARD_REST_WINDOW`, both in
    /// milliseconds (20 and 100 unless given; a rest of `0`: none).
    fn parse(rest: Option<&str>, window: Option<&str>) -> Policy {
        let ms = |v: Option<&str>, default: u64| Duration::from_millis(v.and_then(|v| v.trim().parse().ok()).unwrap_or(default));
        let rest = ms(rest, 20);
        if rest.is_zero() {
            return NO_REST;
        }
        Policy { rest, window: ms(window, 100), frames: 0 }
    }

    /// The frames of a rest by frames, from `VICTORY_PROTECT_REST_FRAMES`
    /// (8 unless given; 0 is 8 too: the switch is what turns it off).
    fn frames(var: Option<&str>) -> u64 {
        var.and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(8)
    }

    /// Whether nothing rests.
    fn none(&self) -> bool {
        self.frames == 0 && self.rest.is_zero()
    }
}

/// The policy in force. Tests have none unless the asking thread sets one:
/// the others expect a page taken to be guarded.
fn policy() -> Policy {
    #[cfg(test)]
    {
        tests::POLICY.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static POLICY: LazyLock<Policy> = LazyLock::new(|| {
            let var = |name| std::env::var(name).ok();
            Policy::parse(var("VICTORY_GUARD_REST").as_deref(), var("VICTORY_GUARD_REST_WINDOW").as_deref())
        });
        static FRAMES: LazyLock<u64> =
            LazyLock::new(|| Policy::frames(std::env::var("VICTORY_PROTECT_REST_FRAMES").ok().as_deref()));
        if narrow(Narrow::Rest) {
            Policy { frames: *FRAMES, ..*POLICY }
        } else {
            *POLICY
        }
    }
}

impl Stripe {
    /// A write fault opened `page`, at `now` in presented frame `frame`.
    fn fault(&mut self, page: usize, now: Instant, frame: u64, policy: Policy) {
        if policy.none() {
            return;
        }
        let last = self.faulted.get(&page).copied();
        let (again, until) = if policy.frames > 0 {
            // Written in this frame or the last, or right after a rest: hot.
            let again = last.is_some_and(|f| f.frame + 1 >= frame || f.until != 0 && f.until + 1 >= frame);
            (again, if again { frame + policy.frames } else { 0 })
        } else {
            (last.is_some_and(|f| now.saturating_duration_since(f.at) <= policy.window), 0)
        };
        // Pages written once go when the window has passed them.
        if self.faulted.len() >= 1024 {
            self.faulted.retain(|_, f| f.recent(now, frame, policy));
            if self.faulted.len() >= 1024 {
                self.faulted.clear();
            }
        }
        self.faulted.insert(page, Faulted { at: now, frame, again, until });
    }

    /// Whether `page` is to be left open at `now`, in presented frame `frame`.
    fn rests(&self, page: usize, now: Instant, frame: u64, policy: Policy) -> bool {
        if policy.none() {
            return false;
        }
        self.faulted.get(&page).is_some_and(|f| {
            f.again
                && if policy.frames > 0 {
                    frame < f.until
                } else {
                    now.saturating_duration_since(f.at) < policy.rest
                }
        })
    }
}

/// Tracked pages written this frame and the frame before (diagnostics).
#[cfg(feature = "diagnostics")]
static WRITTEN: Mutex<(BTreeSet<usize>, BTreeSet<usize>)> = Mutex::new((BTreeSet::new(), BTreeSet::new()));

thread_local! {
    /// Whether this thread holds the guard lock. A guarded block it faults
    /// on then is one the lock's own work touched (#50: an allocation made
    /// under the lock landed in a guarded block of the host heap, which
    /// title XMem blocks share), and taking the lock again would hang it.
    static HOLDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Blocks opened by faults taken under the guard lock, for its next holder
/// to mark changed (0: free slot). Fixed: the handler must not allocate.
static OPENED_UNDER_LOCK: [std::sync::atomic::AtomicUsize; 64] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

/// Whether any block waits in them: the next holder of the lock scans
/// [`OPENED_UNDER_LOCK`] only when one was opened, not on every take. Only
/// touched while the lock is held, so a clear scan leaves no block behind.
static OPENED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A fault on the block `page` by the thread holding the guard lock: write
/// access back now, marked changed by the lock's next holder.
// shortcut: assumes a read-only block this thread writes while
// holding the lock is one of ours; with all 64 slots taken the block stays
// open without being marked (counted); a bigger table if that shows up.
fn open_under_lock(page: usize) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block of this process; fails harmlessly if it is gone.
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    if OPENED_UNDER_LOCK.iter().any(|s| s.compare_exchange(0, page, AcqRel, Relaxed).is_ok()) {
        OPENED.store(true, Release);
    } else {
        static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LOST.fetch_add(1, Relaxed);
    }
}

/// The guard lock, held while this lives: alone ([`guards`]) or shared
/// ([`shared`]), with the stripes locked so far. With diagnostics, timed for
/// the line that took it ([`held_times`]).
struct Held {
    stripes: [Option<MutexGuard<'static, Stripe>>; STRIPES],
    guard: Option<Lock>,
    /// Shared: the stripes locked ([`Held::lock_pages`]).
    mask: u64,
    #[cfg(feature = "diagnostics")]
    since: Instant,
    #[cfg(feature = "diagnostics")]
    line: u32,
}

enum Lock {
    Alone(RwLockWriteGuard<'static, Guards>),
    Shared(RwLockReadGuard<'static, Guards>),
}

/// The guard lock, alone.
#[track_caller]
fn guards() -> Held {
    use std::sync::atomic::Ordering::AcqRel;
    let guard = GUARDS.write().unwrap_or_else(|e| e.into_inner());
    let mut held = Held::new(Lock::Alone(guard), std::panic::Location::caller());
    register_pending(&mut held);
    if OPENED.swap(false, AcqRel) {
        for slot in &OPENED_UNDER_LOCK {
            let page = slot.swap(0, AcqRel);
            if page != 0 {
                changed(&mut held, page, page + 1, false);
            }
        }
    }
    held
}

/// The guard lock, shared with other faults and takes. Never taken while
/// this thread holds it either way.
#[track_caller]
fn shared() -> Held {
    // Blocks opened under the lock are marked first, which takes it alone.
    if OPENED.load(Ordering::Acquire) {
        drop(guards());
    }
    let guard = GUARDS.read().unwrap_or_else(|e| e.into_inner());
    Held::new(Lock::Shared(guard), std::panic::Location::caller())
}

impl Held {
    fn new(guard: Lock, _line: &'static std::panic::Location<'static>) -> Held {
        HOLDING.with(|h| h.set(true));
        Held {
            stripes: [const { None }; STRIPES],
            guard: Some(guard),
            mask: 0,
            #[cfg(feature = "diagnostics")]
            since: Instant::now(),
            #[cfg(feature = "diagnostics")]
            line: _line.line(),
        }
    }

    /// Locks the stripes of `pages`, in order, so that no two holders wait
    /// for each other. Once, before a shared holder touches any.
    #[allow(clippy::needless_range_loop)]
    fn lock_pages(&mut self, pages: impl IntoIterator<Item = usize>) {
        debug_assert_eq!(self.mask, 0, "all of a holder's stripes at once");
        self.mask = pages.into_iter().fold(0, |m, p| m | 1u64 << stripe_of(p));
        for i in 0..STRIPES {
            if self.mask >> i & 1 != 0 {
                self.stripes[i] = Some(STRIPE[i].lock().unwrap_or_else(|e| e.into_inner()));
            }
        }
    }

    /// Stripe `i`. A holder alone locks it when first asked (nobody else
    /// holds one then); a shared one has it from [`Held::lock_pages`].
    fn stripe(&mut self, i: usize) -> &mut Stripe {
        assert!(
            matches!(self.guard, Some(Lock::Alone(_))) || self.mask >> i & 1 != 0,
            "a shared holder locks its stripes first"
        );
        self.stripes[i].get_or_insert_with(|| STRIPE[i].lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn at(&mut self, page: usize) -> &mut Stripe {
        self.stripe(stripe_of(page))
    }

    fn protected(&mut self, page: usize) -> bool {
        self.at(page).protected.contains(&page)
    }

    /// Pages `[first, last)` are other memory now, or nobody's: how they
    /// were written says nothing any more.
    fn forget_faults(&mut self, first: usize, last: usize) {
        let (a, b) = (first / STRIPE_PAGES, last.saturating_sub(1) / STRIPE_PAGES);
        let all = last > first && b - a >= STRIPES;
        for chunk in if all { 0..=STRIPES - 1 } else { a..=b } {
            let stripe = self.stripe(chunk % STRIPES);
            if stripe.faulted.is_empty() {
                continue;
            }
            let gone: Vec<usize> = stripe.faulted.range(first..last.max(first)).map(|(&p, _)| p).collect();
            for page in gone {
                stripe.faulted.remove(&page);
            }
        }
    }

    /// Pages `[first, last)` are other memory now, or no tracker's: what
    /// was found of their region ([`Stripe::known`]) says nothing any more.
    fn forget_known(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let (a, b) = (first / STRIPE_PAGES, (last - 1) / STRIPE_PAGES);
        let all = b - a >= STRIPES;
        for chunk in if all { 0..=STRIPES - 1 } else { a..=b } {
            let stripe = self.stripe(chunk % STRIPES);
            if stripe.known.is_empty() {
                continue;
            }
            let gone: Vec<usize> = stripe.known.range(first..last).map(|(&p, _)| p).collect();
            for page in gone {
                stripe.known.remove(&page);
            }
        }
    }

    /// The guarded pages of `[first, last)`, in order.
    fn protected_in(&mut self, first: usize, last: usize) -> Vec<usize> {
        let mut out = Vec::new();
        if first >= last {
            return out;
        }
        let (a, b) = (first / STRIPE_PAGES, (last - 1) / STRIPE_PAGES);
        if b - a >= STRIPES {
            for i in 0..STRIPES {
                out.extend(self.stripe(i).protected.range(first..last));
            }
            out.sort_unstable();
        } else {
            for chunk in a..=b {
                let from = (chunk * STRIPE_PAGES).max(first);
                let to = ((chunk + 1) * STRIPE_PAGES).min(last);
                out.extend(self.at(from).protected.range(from..to));
            }
        }
        out
    }
}

impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        match self.guard.as_ref().expect("held until dropped") {
            Lock::Alone(g) => g,
            Lock::Shared(g) => g,
        }
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        match self.guard.as_mut().expect("held until dropped") {
            Lock::Alone(g) => g,
            Lock::Shared(_) => unreachable!("changed only with the guard lock held alone"),
        }
    }
}

/// Per line taking the guard lock: the line, microseconds held in all (shared
/// holds overlap), the longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

impl Drop for Held {
    fn drop(&mut self) {
        self.stripes = [const { None }; STRIPES];
        drop(self.guard.take());
        HOLDING.with(|h| h.set(false));
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let us = self.since.elapsed().as_micros() as u64;
            let line = u64::from(self.line);
            if let Some(slot) = HELD
                .iter()
                .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
            {
                slot[1].fetch_add(us, Relaxed);
                slot[2].fetch_max(us, Relaxed);
            }
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| (s[0].load(Relaxed), s[1].swap(0, Relaxed) as f64 / 1e3, s[2].swap(0, Relaxed) as f64 / 1e3))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// (page, other page) for the pages (page numbers) showing the same memory
/// as `pages` elsewhere.
fn aliases(g: &Guards, pages: &[usize]) -> Vec<(usize, usize)> {
    pages
        .iter()
        .flat_map(|&p| g.alias_of.get(&p).into_iter().flatten().map(move |&a| (p, a)))
        .collect()
}

/// Guards the other mappings of taken pages, returning those that still
/// have an unguarded mapping (cannot be taken yet). With `rest`, other
/// mappings that rest stay open, and `rest` lists the pages left for them.
fn guard_aliases(g: &mut Held, pairs: &[(usize, usize)], rest: Option<&mut Vec<usize>>) -> BTreeSet<usize> {
    if pairs.is_empty() {
        return BTreeSet::new();
    }
    let others: Vec<usize> = pairs.iter().map(|&(_, a)| a).collect();
    let mut resting = Vec::new();
    let guarded: BTreeSet<usize> =
        protect_noting_as(g, &others, rest.is_some().then_some(&mut resting), &mut Vec::new(), true)
            .into_iter()
            .collect();
    if let Some(rest) = rest {
        rest.extend(pairs.iter().filter(|(_, a)| resting.contains(a)).map(|&(p, _)| p));
    }
    pairs
        .iter()
        .filter(|(_, a)| !guarded.contains(a))
        .map(|&(p, _)| p)
        .collect()
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, false, false)
}

/// [`track`] for a descriptor heap: not marked by [`retake`], but hot pages
/// may rest open so `sync_heaps` avoids `VirtualProtect` ping-ponging and
/// relies on its fast page-diff scan instead.
pub(crate) fn track_resting(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, false, true)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it, and its hot pages may rest open.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, true, true)
}

fn track_as(start: usize, len: usize, views: bool, copy: bool, can_rest: bool) -> Option<Tracked> {
    if len == 0 || !fault_tracking() {
        return None;
    }
    let end = start + len;
    // Timed only while an exact copy is made (`exactcost`).
    let asking = crate::drawcost::exact::span(crate::drawcost::K::ExactPagesTicks);
    let pages = runtime_pages(start, end, views);
    drop(asking);
    track_pages(start, end, pages, copy, can_rest)
}

/// [`track_copy`] of `[start, start + len)` inside the range `parent`
/// tracks (the copy it is cut from), on `parent`'s pages there: no question
/// to the kernel about whose memory it is ([`runtime_pages`]: a
/// `GetWriteWatch`, or a walk of the regions, each under the runtime's lock
/// on its memory that faults and protection changes take too: ~0.23 ms an
/// exact copy in the deep robbery scene, 77 ms a frame). A page `parent`
/// leaves out is left out here (copied whole at each use), which is all the
/// query could add. Outside `parent`'s range, as [`track_copy`].
///
/// With `defer`, the tracker is made without the guard lock: the registrar
/// (or the next holder of the lock alone, or its own first take) registers
/// it ([`register_pending`]).
pub(crate) fn track_copy_within(parent: &Tracked, start: usize, len: usize, defer: bool) -> Option<Tracked> {
    let end = start.saturating_add(len);
    if len == 0 || start < parent.start || end > parent.end {
        return track_copy(start, len, true);
    }
    if !fault_tracking() {
        return None;
    }
    let pages: Vec<usize> = (start / PAGE..end.div_ceil(PAGE))
        .filter(|&p| {
            let (a, b) = ((p * PAGE).max(start), (p.saturating_add(1).saturating_mul(PAGE)).min(end));
            !parent.untracked.iter().any(|&(ua, ub)| ua < b && a < ub)
        })
        .collect();
    if defer {
        return track_pages_deferred(start, end, pages);
    }
    track_pages(start, end, pages, true, true)
}

/// [`track_pages`] of a copy (`copy` and `can_rest`) without the guard lock:
/// queued for [`register_pending`].
fn track_pages_deferred(start: usize, end: usize, pages: Vec<usize>) -> Option<Tracked> {
    if pages.is_empty() {
        return None;
    }
    install();
    let untracked = untracked_runs(start, end, &pages);
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(Mutex::new(pages.iter().copied().collect()), Mutex::default(), bit, true, true));
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
    {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        p.push((pages, changed.clone(), flag.clone()));
        PENDING_ANY.store(true, Ordering::Release);
    }
    start_registrar();
    PENDING_WAKE.notify_one();
    crate::drawcost::add(crate::drawcost::K::ExactDeferred, 1);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
        pending: Some(flag),
    })
}

/// The byte runs of `[start, end)` off `pages` (the tracked pages, in order).
fn untracked_runs(start: usize, end: usize, pages: &[usize]) -> Vec<(usize, usize)> {
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    untracked
}

/// A tracker of `[start, end)` on `pages` (the runtime's, in order).
fn track_pages(start: usize, end: usize, pages: Vec<usize>, copy: bool, can_rest: bool) -> Option<Tracked> {
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let untracked = untracked_runs(start, end, &pages);
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(Mutex::new(pages.iter().copied().collect()), Mutex::default(), bit, copy, can_rest));
    let waiting = crate::drawcost::exact::span(crate::drawcost::K::ExactGuardsTicks);
    let mut g = guards();
    drop(waiting);
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    drop(g);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
        pending: None,
    })
}

/// Whether the page holding `at` is in a write-watched pool (one lookup).
fn write_watched(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let page = at & !(4096 - 1);
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, page as *const _, 4096, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
fn runtime_pages(start: usize, end: usize, views: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let watched = |at: usize, len: usize| {
        let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: room for one answer; no reset, so nothing changes.
        unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    if watched(start & !(4096 - 1), end - (start & !(4096 - 1))) {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut at = start & !(4096 - 1);
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).max(at + 1).min(end);
        let ours = watched(at, next - at)
            || views && info.Type != MEM_IMAGE && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(at / PAGE..next.div_ceil(PAGE));
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there.
    fn drop(&mut self) {
        let mut g = guards();
        let mut free = Vec::new();
        for page in self.start / PAGE..self.end.div_ceil(PAGE) {
            if let Some(holders) = g.holders.get_mut(&page) {
                holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                if holders.is_empty() {
                    g.holders.remove(&page);
                    free.push(page);
                }
            }
        }
        for page in free {
            g.forget_faults(page, page + 1);
            g.forget_known(page, page + 1);
            let watched_elsewhere = g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
            if !watched_elsewhere {
                open(&mut g, page);
            }
        }
    }
}

/// Gives write access back to page `page` if we guarded it.
fn open(g: &mut Held, page: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !g.at(page).protected.remove(&page) {
        return false;
    }
    if soft_page(page) {
        return true;
    }
    let mut old = 0;
    // SAFETY: a block we made read-only (failing harmlessly if it is gone).
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::OpenPages, 1);
        crate::copystat::add(crate::copystat::C::OpenCalls, 1);
    }
    true
}

/// [`open`] of the guarded pages `[first, last)`, all of them guarded.
fn open_run(g: &mut Held, first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if last - first == 1 {
        open(g, first);
        return;
    }
    if soft().is_some() && !soft_runs(first * PAGE, (last - first) * PAGE).is_empty() {
        for page in first..last {
            open(g, page);
        }
        return;
    }
    let mut old = 0;
    // SAFETY: blocks we made read-only.
    if unsafe { VirtualProtect((first * PAGE) as *const _, (last - first) * PAGE, PAGE_READWRITE, &mut old) } == 0 {
        for page in first..last {
            open(g, page);
        }
        return;
    }
    for page in first..last {
        g.at(page).protected.remove(&page);
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::OpenPages, (last - first) as u64);
        crate::copystat::add(crate::copystat::C::OpenCalls, 1);
    }
}

impl Tracked {
    /// A tracker made without the guard lock is registered before anything
    /// takes or guards its pages: from then on a write there must mark it.
    /// Usually the registrar did it already; else this waits for the lock.
    fn ensure_registered(&self) {
        if let Some(flag) = &self.pending
            && flag.load(Ordering::Acquire)
        {
            let _waiting = crate::drawcost::span(crate::drawcost::K::ExactRegisterAtTakeTicks);
            crate::drawcost::add(crate::drawcost::K::ExactRegisteredAtTake, 1);
            // `guards` registers every pending tracker; this one was queued
            // before it was handed out.
            while flag.load(Ordering::Acquire) {
                drop(guards());
            }
        }
    }

    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed
    /// (with [`subpage`], a buffer copy's is guarded and held in part, and
    /// a later take copies only the bytes of it not held yet).
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// Requeues the tracked pages returned by `take` when their copy could
    /// not be staged. Writes since the take stay in the set too.
    pub(crate) fn retry(&self, taken: &[(usize, usize)]) {
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in taken {
            changed.extend(from / PAGE..to.div_ceil(PAGE));
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        self.ensure_registered();
        // Runs of pages held in part that this take finds not changed: the
        // bytes of the range they do not hold yet (`subpage`).
        let mut gaps: Vec<(usize, usize, bool)> = Vec::new();
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            if PARTS.load(Ordering::Relaxed) != 0 {
                self.held_gaps(&mut changed, from, to, &mut gaps);
            }
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        if pages.is_empty() && gaps.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let within = |p: usize| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to;
        let whole: Vec<usize> = pages.iter().copied().filter(|&p| within(p)).collect();
        let mut unmapped = Vec::new();
        for batch in whole.chunks(BATCH) {
            self.guard_taken(batch, &mut unmapped);
        }
        // Pages the range holds in part: a buffer copy's are guarded too,
        // and held in part (`subpage`).
        if self.changed.3 && whole.len() < pages.len() && subpage() {
            let part: Vec<usize> = pages.iter().copied().filter(|&p| !within(p)).collect();
            for batch in part.chunks(BATCH) {
                self.guard_pages(batch, &mut unmapped, Some((from, to)));
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let part: usize = pages
                .iter()
                .filter(|&&p| !within(p))
                .map(|&p| ((p + 1) * PAGE).min(to) - (p * PAGE).max(from))
                .sum();
            crate::copystat::add(crate::copystat::C::PartBytes, part as u64);
        }
        let mut runs: Vec<(usize, usize, bool)> = pages
            .into_iter()
            .map(|p| ((p * PAGE).max(from), ((p + 1) * PAGE).min(to), unmapped.contains(&p)))
            .collect();
        if !gaps.is_empty() {
            runs.extend(gaps);
            runs.sort_unstable();
        }
        let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
        for (a, b, z) in runs {
            let runs = if z { &mut zero } else { &mut copy };
            match runs.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => runs.push((a, b)),
            }
        }
        (copy, zero)
    }

    /// [`Tracked::take_split`] of pages held in part ([`Part`]) in
    /// `[from, to)`, under the tracker's lock (`changed`): one changed since
    /// loses its part (written: none of it is current, and the take copies
    /// it as any changed page); of one not changed, what the range has that
    /// the part does not is added to `out` (address runs, and whether they
    /// read as zeros) and held from now on. A part holding all of its page
    /// goes: the page is held whole. With [`subpage`] off, every part met
    /// goes and its page counts as changed (the take copies it in part, as
    /// without the switch).
    fn held_gaps(&self, changed: &mut BTreeSet<usize>, from: usize, to: usize, out: &mut Vec<(usize, usize, bool)>) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.parts.is_empty() {
            return;
        }
        let keep = subpage();
        let (mut stale, mut whole) = (Vec::new(), Vec::new());
        #[cfg(feature = "diagnostics")]
        let (mut held, mut gap) = (0usize, 0usize);
        for (&page, part) in saved.parts.range_mut(from / PAGE..to.div_ceil(PAGE)) {
            // Off, or as many ranges as a part keeps: changed again (copied
            // in part by this take, and held in part anew if asked).
            if !keep || part.held.len() >= MOST_PARTS {
                changed.insert(page);
            }
            if changed.contains(&page) {
                stale.push(page);
                continue;
            }
            let base = page * PAGE;
            let (lo, hi) = (from.max(base) - base, to.min(base + PAGE) - base);
            for (a, e) in part.gaps(lo as u32, hi as u32) {
                out.push((base + a as usize, base + e as usize, part.zero));
                #[cfg(feature = "diagnostics")]
                {
                    gap += (e - a) as usize;
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                held += hi - lo;
            }
            let (first, last) = (self.start.max(base) - base, self.end.min(base + PAGE) - base);
            if part.covers(first as u32, last as u32) {
                whole.push(page);
            }
        }
        for &page in stale.iter().chain(&whole) {
            saved.drop_part(page);
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::SubpageHeldBytes, (held - gap) as u64);
            add(C::SubpageGapBytes, gap as u64);
            add(C::SubpageStale, stale.len() as u64);
        }
        if changed.is_empty() && saved.parts.is_empty() {
            set_dirty(self.changed.2, false);
        }
    }

    /// Guards `pages` and every address showing them, and takes those that
    /// are guarded now (or have nothing mapped: listed in `unmapped` too).
    /// A write in between marks them changed again; the copy, made after,
    /// has it. A buffer copy leaves resting pages open and changed.
    fn guard_taken(&self, pages: &[usize], unmapped: &mut Vec<usize>) {
        self.guard_pages(pages, unmapped, None);
    }

    /// [`Tracked::guard_taken`]; with `part`, of pages that `[from, to)` holds
    /// only in part ([`subpage`]): those that may be held so are guarded and
    /// held in part from now on (what the range has of them), the others are
    /// left changed and open, as without parts.
    fn guard_pages(&self, pages: &[usize], unmapped: &mut Vec<usize>, part: Option<(usize, usize)>) {
        if pages.is_empty() {
            return;
        }
        // Pages armed, saved or resting are left as they were (copy-back
        // reads their saved bytes as the copy's from before).
        let held: Vec<usize>;
        let pages = match part {
            None => pages,
            Some(_) => {
                let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
                held = pages.iter().copied().filter(|&p| saved.may_hold_part(p)).collect();
                &held[..]
            }
        };
        if pages.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let waited = Timed(Instant::now(), crate::copystat::C::GuardWaitUs);
        let mut g = shared();
        let others = aliases(&g, pages);
        g.lock_pages(pages.iter().copied().chain(others.iter().map(|&(_, a)| a)));
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        drop(waited);
        #[cfg(feature = "diagnostics")]
        let asked = Timed(Instant::now(), crate::copystat::C::AliasUs);
        let can_rest = self.changed.4;
        let mut resting = Vec::new();
        let unguarded = guard_aliases(&mut g, &others, can_rest.then_some(&mut resting));
        #[cfg(feature = "diagnostics")]
        drop(asked);
        let pages: Vec<usize> = pages.iter().copied().filter(|p| !unguarded.contains(p)).collect();
        let taken = protect_noting(&mut g, &pages, can_rest.then_some(&mut resting), unmapped);
        let mut parts = false;
        match part {
            None => {
                for page in taken {
                    changed.remove(&page);
                    self.changed.taken(page);
                }
            }
            Some((from, to)) => {
                let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
                #[cfg(feature = "diagnostics")]
                let mut kept = 0u64;
                for page in taken {
                    // Armed meanwhile: stays changed (guarded, which costs
                    // a fault at most).
                    if !saved.may_hold_part(page) {
                        continue;
                    }
                    let base = page * PAGE;
                    let (lo, hi) = (from.max(self.start).max(base) - base, to.min(self.end).min(base + PAGE) - base);
                    let zero = unmapped.contains(&page);
                    let fresh = saved.parts.insert(page, Part { held: vec![(lo as u32, hi as u32)], zero }).is_none();
                    if fresh {
                        PARTS.fetch_add(1, Ordering::Relaxed);
                    }
                    changed.remove(&page);
                    #[cfg(feature = "diagnostics")]
                    {
                        kept += 1;
                    }
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::SubpageTaken, kept);
                parts = !saved.parts.is_empty();
            }
        }
        resting.sort_unstable();
        resting.dedup();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardRested, resting.len() as u64);
        self.changed.rest(&resting);
        let parts = parts || (part.is_none() && self.changed.has_parts());
        set_dirty(self.changed.2, !changed.is_empty() || parts);
    }

    /// Whether the copy holds page `page` (a page number) only in part
    /// ([`subpage`]): then what it holds is not all of the page, and a
    /// copy-back must not read the page's title bytes as the copy's from
    /// before. The part goes and the page counts as changed again, as such
    /// a page did before parts were kept (copied in part, never taken): a
    /// copy-back keeps the title's bytes there, and the next take copies
    /// what it asks for.
    pub(crate) fn release_part(&self, page: usize) -> bool {
        if PARTS.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        if !self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).drop_part(page) {
            return false;
        }
        changed.insert(page);
        set_dirty(self.changed.2, true);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::SubpageReleased, 1);
        true
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(crate) fn taken(&self, pages: &[usize]) {
        self.ensure_registered();
        for batch in pages.chunks(BATCH) {
            self.guard_taken(batch, &mut Vec::new());
        }
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// From ScarlettMac 4921b7e6: whether no page of `[from, to)` is in the
    /// changed set, so that [`Tracked::take`] of the range would find
    /// nothing (`VICTORY_SYNC_EPOCH`, `crate::shadow::Shadow::synced`). A
    /// page leaves the set only as a take guards it (or finds nothing
    /// mapped) or [`Tracked::taken`] guards it after a copy-back, and comes
    /// back at a fault, a [`writing`] (at its start and its end), a remap, a
    /// shader write to aliased memory ([`notify_written`]), a mark
    /// ([`title_memory_written`]) or a [`retake`]; a resting page
    /// ([`Policy`]) never leaves it. One look at the set under its lock, as
    /// `take` looks; a write racing the answer is found by the next asking,
    /// as one racing a take.
    ///
    /// Pages held in part ([`subpage`], [`Part`]) are not in the set, but a
    /// take copies the bytes of the range a part does not hold
    /// ([`Tracked::held_gaps`]), and every part it meets with the switch off
    /// or full: the range is unchanged only where its parts hold all of it.
    pub(crate) fn unchanged(&self, from: usize, to: usize) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to || self.clean() {
            return true;
        }
        // The lock order of `take_split`: the changed set, then what it saved.
        let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        if changed.range(from / PAGE..to.div_ceil(PAGE)).next().is_some() {
            return false;
        }
        if PARTS.load(Ordering::Relaxed) == 0 {
            return true;
        }
        let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        let keep = subpage();
        saved.parts.range(from / PAGE..to.div_ceil(PAGE)).all(|(&page, part)| {
            let base = page * PAGE;
            let (lo, hi) = (from.max(base) - base, to.min(base + PAGE) - base);
            keep && part.held.len() < MOST_PARTS && part.covers(lo as u32, hi as u32)
        })
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    pub(crate) fn arm(&self, from: usize, to: usize) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from < to {
            self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).arm(from / PAGE, to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    pub(crate) fn unarm(&self, page: usize) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.armed(page) {
            saved.unarmed.insert(page);
        }
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    pub(crate) fn disarm(&self) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.armed.clear();
        saved.unarmed.clear();
        let Saved { bytes, rested, .. } = &mut *saved;
        bytes.retain(|page, _| rested.contains(page));
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed), with what
    /// the copy took of it since: the copy's bytes before the submission.
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page)
    }

    /// [`Tracked::saved`] of a page taken while it rests only: its change
    /// says nothing of a title write, and these are the copy's bytes.
    pub(crate) fn rest_saved(&self, page: usize) -> Option<Box<[u8]>> {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.rested.contains(&page) {
            return None;
        }
        saved.bytes.remove(&page)
    }

    /// The copy took `bytes` at title address `from`: any saved bytes of pages
    /// it covers take them too, so marked copy-back neither takes a partial
    /// refresh for the GPU's nor drops a shader write back to the pre-fault
    /// byte. A resting page with none saved starts from them, if they are all
    /// the tracker holds of it.
    pub(crate) fn refreshed(&self, from: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.bytes.is_empty() && saved.rested.is_empty() {
            return;
        }
        let to = from + bytes.len();
        for page in from / PAGE..to.div_ceil(PAGE) {
            let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
            let part = &bytes[a - from..b - from];
            let into = a - page * PAGE..b - page * PAGE;
            if let Some(before) = saved.bytes.get_mut(&page) {
                before[into].copy_from_slice(part);
            } else if saved.rested.contains(&page)
                && a == self.start.max(page * PAGE)
                && b == self.end.min((page + 1) * PAGE)
            {
                let mut before = vec![0u8; PAGE].into_boxed_slice();
                before[into].copy_from_slice(part);
                saved.bytes.insert(page, before);
            }
        }
    }
}

/// [`protect_noting_as`] for direct (non-alias) tracker pages, also listing in
/// `unmapped_pages` the pages taken because nothing is mapped there. With
/// `rest`, pages resting after a write ([`Policy`]) stay open, not returned,
/// and are listed there.
fn protect_noting(
    g: &mut Held,
    pages: &[usize],
    rest: Option<&mut Vec<usize>>,
    unmapped_pages: &mut Vec<usize>,
) -> Vec<usize> {
    protect_noting_as(g, pages, rest, unmapped_pages, false)
}

fn protect_noting_as(
    g: &mut Held,
    pages: &[usize],
    rest: Option<&mut Vec<usize>>,
    unmapped_pages: &mut Vec<usize>,
    is_alias: bool,
) -> Vec<usize> {
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        #[cfg(feature = "diagnostics")]
        counted(1, (to - from) as u64);
        #[cfg(test)]
        tests::PROTECTS.with(|n| n.set(n.get() + 1));
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        unsafe { VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0 }
    };
    let unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut taken = Vec::with_capacity(pages.len());
    let busy = |g: &Guards, page: usize| g.busy.iter().any(|&(a, b)| (a..b).contains(&page));
    let mut pages: Vec<usize> = pages.iter().copied().filter(|&p| !busy(g, p)).collect();
    if let Some(rest) = rest {
        let policy = policy();
        if !policy.none() {
            let (now, frame) = (Instant::now(), frame_now());
            pages.retain(|&p| {
                let stripe = g.at(p);
                let rests = !stripe.protected.contains(&p) && stripe.rests(p, now, frame, policy);
                if rests {
                    rest.push(p);
                }
                !rests
            });
        }
    }
    // Only the runtime's GPU memory is guarded. A tracked range can start
    // in free or reserved memory and run on into the host's own pages: in
    // #50 that guarded the process heap's header, and a thread holding the
    // heap lock then faulted while another held `Guards` and allocated,
    // a deadlock. Pages left out stay changed, so they are copied whole.
    // Pages guarded already passed this check when they were guarded.
    // With each page, where its region is known to end: `VirtualProtect`
    // takes one view at a time under Wine, so a run that crossed two views
    // (the runtime's page mappings make one per page) failed and was then
    // guarded page by page, one call more than needed.
    // A page whose region has nothing mapped is taken as it is: guarding it
    // only failed, a call for its run and another for the page.
    // With `VICTORY_PROTECT_KNOWN`, what was found of a page's region is
    // kept ([`Stripe::known`]) and its next guard asks nothing.
    let known = narrow(Narrow::Known);
    let mut allowed = RuntimeRegions::default();
    let mut ends = Vec::with_capacity(pages.len());
    let has_soft = soft().is_some();
    pages.retain(|&p| {
        if g.protected(p) {
            ends.push(usize::MAX);
            return true;
        }
        // Views kept in the runtime's books alone (`VICTORY_SOFT_VIEWS`) are
        // guarded in our books without any `VirtualQuery` or `VirtualProtect`
        // call: the host holds a `PAGE_NOACCESS` placeholder there, and any
        // title access faults into `on_write` and materializes the view
        // (`title_memory_made_real`), which opens it and its aliases. Asked
        // before what `VICTORY_PROTECT_KNOWN` kept: a soft page never gets a
        // verdict of its own, and must never reach `VirtualProtect`.
        if has_soft && soft_page(p) {
            g.at(p).protected.insert(p);
            taken.push(p);
            SOFT_GUARDS[usize::from(is_alias)].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if known && let Some(&end) = g.at(p).known.get(&p) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::ProtectKnown, 1);
            ends.push(end);
            return true;
        }
        match allowed.region(p) {
            Some((end, true)) => {
                if known {
                    g.at(p).known.insert(p, end);
                }
                ends.push(end);
                true
            }
            Some((_, false)) => {
                taken.push(p);
                unmapped_pages.push(p);
                false
            }
            None => false,
        }
    });
    let mut i = 0;
    while i < pages.len() {
        if g.protected(pages[i]) {
            taken.push(pages[i]);
            i += 1;
            continue;
        }
        // A run of consecutive pages not guarded yet, in one region.
        let first = i;
        while i + 1 < pages.len()
            && pages[i + 1] == pages[i] + 1
            && pages[i + 1] < ends[first]
            && !g.protected(pages[i + 1])
        {
            i += 1;
        }
        let run = &pages[first..=i];
        i += 1;
        if set(run[0], run[run.len() - 1] + 1) {
            for &page in run {
                g.at(page).protected.insert(page);
            }
            taken.extend(run);
            continue;
        }
        for &page in run {
            if set(page, page + 1) {
                g.at(page).protected.insert(page);
                taken.push(page);
                continue;
            }
            // What was kept of its region was wrong: asked again next time.
            g.at(page).known.remove(&page);
            if unmapped(page) {
                taken.push(page);
                unmapped_pages.push(page);
            }
        }
    }
    taken
}

/// Which pages are the runtime's GPU memory ([`runtime_memory`]), asked
/// once per memory region: a region shares its state, type and write watch.
#[derive(Default)]
struct RuntimeRegions {
    /// The last region asked about: its pages, whether it is runtime
    /// memory and whether it is committed.
    last: Option<(usize, usize, bool, bool)>,
}

impl RuntimeRegions {
    /// If `page` is the runtime's GPU memory, the page its region is known
    /// to end before (`usize::MAX` for a pool, whose end is not asked) and
    /// whether something may be mapped there (pools are not asked).
    fn region(&mut self, page: usize) -> Option<(usize, bool)> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        if let Some((a, b, yes, mapped)) = self.last
            && (a..b).contains(&page)
        {
            return yes.then_some((b, mapped));
        }
        // A pool's write watch answers with one lookup. `VirtualQuery` walks
        // Wine's page table to the region's end, under the guard lock that
        // every fault waits for.
        let asked = || {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::ProtectQueries, 1);
            #[cfg(test)]
            tests::QUERIES.with(|n| n.set(n.get() + 1));
        };
        asked();
        if write_watched(page * PAGE) {
            return Some((usize::MAX, true));
        }
        asked();
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return None;
        }
        // Not watched: what `runtime_memory` asks of views, from this query.
        let yes = !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        let (base, size) = (info.BaseAddress as usize, info.RegionSize);
        // In our pages, rounded inward so the region never claims a page it
        // only shares.
        let (a, b) = (base.div_ceil(PAGE).min(page), ((base + size) / PAGE).max(page + 1));
        let mapped = info.State == MEM_COMMIT;
        self.last = Some((a, b, yes, mapped));
        yes.then_some((b, mapped))
    }
}

/// Pages `[first, last)` changed, and so the pages showing the same memory
/// elsewhere: gives write access back where we guarded them and marks them
/// in every tracker holding them. True if one of `[first, last)` was
/// guarded.
fn changed(g: &mut Held, first: usize, last: usize, save: bool) -> bool {
    let guarded = g.protected_in(first, last);
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    // Every page's bytes are saved before any is opened: once a page is
    // open, a write by another thread lands without a fault, and a save
    // after it would keep that write as the page's old bytes.
    mark_changed(g, first, last, save);
    // The pages showing the same memory are marked, not opened: nothing
    // writes through them now, and opening them only made the next take
    // guard them again, one Wine call each (two thirds of all protection
    // changes in #50's world).
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
    open_guarded(g, &guarded);
    !guarded.is_empty()
}

/// Gives write access back to `guarded`, pages we guarded, in order.
fn open_guarded(g: &mut Held, guarded: &[usize]) {
    // In runs: one protection change for consecutive pages (a run across
    // two views fails, and goes page by page).
    let mut i = 0;
    while i < guarded.len() {
        let mut j = i + 1;
        while j < guarded.len() && guarded[j] == guarded[j - 1] + 1 {
            j += 1;
        }
        open_run(g, guarded[i], guarded[j - 1] + 1);
        i = j;
    }
}

/// Marks pages `[first, last)` changed in every tracker holding them,
/// leaving their protection as it is. With `save`, before the write lands:
/// trackers armed for a page they had taken keep its bytes.
fn mark_changed(g: &Guards, first: usize, last: usize, save: bool) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                set.insert(page)
            };
            if first_write && save {
                c.save(page);
            }
        }
        #[cfg(feature = "diagnostics")]
        WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).0.insert(page);
    }
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    let mut sets = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    let written = std::mem::take(&mut sets.0);
    let again = written.intersection(&sets.1).count();
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    sets.1 = written;
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        // An unmapping with tracking off: nothing was noted.
        if self.first == self.last {
            return;
        }
        let mut g = guards();
        if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
            g.busy.swap_remove(i);
        }
        changed(&mut g, self.first, self.last, false);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
#[track_caller]
pub fn writing(at: usize, len: usize) -> Writing {
    materialize(at, len);
    crate::write_log::record(at, len);
    open_for_writing(at, len)
}

/// As [`writing`], before the writes of the runs (offsets from `base`, in
/// order) of one piece: the pages from the first run to the last open once
/// for all of them, and only the runs are logged as written. A guard per run
/// took the guard lock alone twice for every few changed words (copying back
/// 8 MB of marked pages took 724 ms of a world frame under Rosetta).
#[track_caller]
pub(crate) fn writing_runs(base: usize, runs: &[(usize, usize)]) -> Option<Writing> {
    let (&(first, _), &(_, last)) = (runs.first()?, runs.last()?);
    for &(from, to) in runs {
        crate::write_log::record(base + from, to - from);
    }
    Some(open_for_writing(base + first, last - first))
}

fn open_for_writing(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    g.busy.push((first, last));
    changed(&mut g, first, last, true);
    Writing { first, last }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    remapped(&mut guards(), first, last);
}

/// Title memory `[at, at + len)` that the runtime keeps mapped and will hand
/// out again as new (list upload memory, `crate::list`,
/// `VICTORY_UPLOAD_POOL`): as [`title_memory_remapped`], what it showed is
/// gone, and `clear` then runs under the guard lock held alone.
///
/// A block that is freed loses its guards with its pages. One that stays
/// mapped keeps the read-only blocks a copy's take left behind, and the next
/// owner's first store would fault on a page nobody tracks any more: so the
/// guards are opened here (as for a remapping), and nothing can guard the
/// pages again before `clear` has written them, since a take needs the lock.
pub(crate) fn title_memory_recycled(at: usize, len: usize, clear: impl FnOnce()) {
    crate::texback::remapped(at, len);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    remapped(&mut g, first, last);
    clear();
}

/// Before title memory `[at, at + len)` is unmapped or freed (`len` 0: the
/// whole allocation at `at`, as `VirtualFree` with `MEM_RELEASE` frees):
/// as [`title_memory_remapped`], and its pages stay unguarded until the
/// result is dropped, after the memory went.
///
/// A page guarded while it goes stays in the guard set after it went.
/// Memory allocated at that address later (the title's pools are freed
/// and allocated again; nothing tells the guards of an allocation) then
/// counts as guarded already and is never made read-only: its writes go
/// unseen, and copies of it keep stale bytes. So the runtime calls this
/// around its unmappings and the title's frees, and a tracker taking the
/// pages meanwhile leaves them changed, as during a kernel write.
pub fn title_memory_unmapping(at: usize, len: usize) -> Writing {
    crate::shadow::write_combined_freed(at, len);
    if !fault_tracking() || at == 0 {
        return Writing { first: 0, last: 0 };
    }
    let len = if len == 0 { allocation_len(at) } else { len };
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    g.busy.push((first, last));
    remapped(&mut g, first, last);
    Writing { first, last }
}

/// The bytes of the allocation that starts at `at`: its regions while they
/// share that allocation base (guarded and open pages are regions of their
/// own). 0 if nothing is allocated there.
fn allocation_len(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut len = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((at + len) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.AllocationBase as usize != at || info.RegionSize == 0 {
            return len;
        }
        len += info.RegionSize;
    }
}

/// [`title_memory_remapped`] of pages `[first, last)`, under the guard lock.
fn remapped(g: &mut Held, first: usize, last: usize) {
    // What it showed is gone already: nothing to keep.
    changed(g, first, last, false);
    g.forget_faults(first, last);
    // Its region and its pages in the runtime's own views may be others'.
    g.forget_known(first, last);
    forget_own(g, first, last);
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            c.remapped(page);
        }
    }
    // What it showed is not what it shows now: its links go, both ways.
    let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
    for page in stale {
        for other in g.alias_of.remove(&page).unwrap_or_default() {
            if let Some(links) = g.alias_of.get_mut(&other) {
                links.retain(|&p| p != page);
                if links.is_empty() {
                    g.alias_of.remove(&other);
                }
            }
        }
    }
}

/// Reports GPU shader writes into aliased title memory `[at, at + len)` so
/// any other trackers over those pages (such as textures' staging) know they
/// changed and re-upload on next use. Fast-paths out when no tracker or alias
/// covers the range.
pub(crate) fn notify_written(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // The shaders wrote the pages, not a store at the guarded addresses:
    // marking is enough, under the lock shared.
    if narrow(Narrow::Mark) {
        let g = shared();
        if g.holders.range(first..last).next().is_some() || g.alias_of.range(first..last).next().is_some() {
            mark_written(&g, first, last, false);
        }
        return;
    }
    let mut g = guards();
    if g.holders.range(first..last).next().is_none()
        && g.alias_of.range(first..last).next().is_none()
    {
        return;
    }
    changed(&mut g, first, last, false);
}

/// Title memory `[at, at + len)` was written through another mapping of its
/// pages (DirectStorage through the runtime's own view of a section): every
/// tracker holding them, or the pages showing the same memory elsewhere,
/// takes them again. With `VICTORY_PROTECT_MARK` ([`Narrow::Mark`]) that is
/// all, under the guard lock shared: their guards stay, as no write through
/// the guarded addresses is under way. Otherwise as [`writing`] dropped at
/// once, which also opened them, but without materializing soft views
/// (`VICTORY_SOFT_VIEWS`): the bytes are in the section already, and a soft
/// page's guard is only in our books.
#[track_caller]
pub fn title_memory_written(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    crate::write_log::record(at, len);
    if !narrow(Narrow::Mark) || !fault_tracking() {
        drop(open_for_writing(at, len));
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    mark_written(&shared(), first, last, true);
}

/// Pages `[first, last)` and the pages showing the same memory elsewhere
/// are marked changed in every tracker holding them (saving bytes as
/// [`mark_changed`] does); their protection is left as it is.
fn mark_written(g: &Guards, first: usize, last: usize, save: bool) {
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark_changed(g, first, last, save);
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MarkOnly, (last - first) as u64);
}

/// The runtime shows title memory `[at, at + len)` in a view of its own
/// too, from `own` on (xmem: the section's whole view, which lives as long
/// as any title view of the section does): our writes into those pages may
/// go there, past their guards ([`write_own`]), until the addresses are
/// remapped or unmapped ([`title_memory_remapped`],
/// [`title_memory_unmapping`]). Whole 64 KiB pages; anything else is
/// ignored.
pub fn title_memory_shown_from(at: usize, len: usize, own: usize) {
    if len == 0 || at == 0 || own == 0 || !at.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) || !own.is_multiple_of(PAGE)
    {
        return;
    }
    let Some(end) = at.checked_add(len) else {
        return;
    };
    let (first, last) = (at / PAGE, end / PAGE);
    let mut g = guards();
    forget_own(&mut g, first, last);
    g.own.insert(first, (last, own));
}

/// Forgets the runtime's own views of pages `[first, last)`: every run that
/// reaches into them goes whole (what is left of it outside is told again
/// when the runtime maps it again, or written as before).
fn forget_own(g: &mut Held, first: usize, last: usize) {
    if g.own.is_empty() || first >= last {
        return;
    }
    let before = g.own.range(..first).next_back().filter(|e| e.1.0 > first).map(|e| *e.0);
    let inside: Vec<usize> = before.into_iter().chain(g.own.range(first..last).map(|(&a, _)| a)).collect();
    for start in inside {
        g.own.remove(&start);
    }
}

/// Where the runtime's own view shows page `page` (a page number), if it
/// said ([`title_memory_shown_from`]).
fn own_address(g: &Guards, page: usize) -> Option<usize> {
    let (&start, &(end, own)) = g.own.range(..=page).next_back()?;
    (page < end).then(|| own + (page - start) * PAGE)
}

/// With `VICTORY_PROTECT_OWN` ([`Narrow::Own`]): writes the byte runs
/// `[from, to)` (title addresses, in order) into title memory through the
/// runtime's own view of their pages, reading each byte from `src(at)`.
/// The guards stay: every tracker holding the pages (or another mapping of
/// them) is marked before the bytes land, with their bytes from before
/// saved for copy-back, and again after, for a take that copied the page in
/// between. All of it under the guard lock, shared: the views cannot be
/// unmapped meanwhile. False, with nothing written, where the switch is
/// off or a page has no such view: the caller writes as before.
#[track_caller]
pub(crate) fn write_own(runs: &[(usize, usize)], src: impl Fn(usize) -> *const u8) -> bool {
    if runs.is_empty() || !narrow(Narrow::Own) || !fault_tracking() {
        return false;
    }
    // In order and apart, as copy-back makes them (each piece below finds
    // its page among those collected in that order).
    if runs.iter().any(|&(from, to)| from > to) || runs.windows(2).any(|w| w[1].0 < w[0].1) {
        return false;
    }
    let g = shared();
    if g.own.is_empty() {
        return false;
    }
    // Each page the runs reach, once, with its own address.
    let mut pages: Vec<(usize, usize)> = Vec::new();
    for &(from, to) in runs {
        if from >= to {
            continue;
        }
        for page in from / PAGE..to.div_ceil(PAGE) {
            if pages.last().is_some_and(|&(p, _)| p >= page) {
                continue;
            }
            let Some(own) = own_address(&g, page) else {
                return false;
            };
            pages.push((page, own));
        }
    }
    let mark = |save: bool| {
        let mut i = 0;
        while i < pages.len() {
            let mut j = i + 1;
            while j < pages.len() && pages[j].0 == pages[j - 1].0 + 1 {
                j += 1;
            }
            mark_written(&g, pages[i].0, pages[j - 1].0 + 1, save);
            i = j;
        }
    };
    mark(true);
    let mut bytes = 0;
    let mut at_page = 0;
    for &(from, to) in runs {
        crate::write_log::record(from, to.saturating_sub(from));
        let mut at = from;
        while at < to {
            let page = at / PAGE;
            while pages[at_page].0 < page {
                at_page += 1;
            }
            let n = to.min((page + 1) * PAGE) - at;
            // SAFETY: the runtime's own committed read-write view of the
            // page, kept mapped while the guard lock is held (unmapping
            // takes it alone first); the source is the caller's.
            unsafe { std::ptr::copy_nonoverlapping(src(at), (pages[at_page].1 + at % PAGE) as *mut u8, n) };
            at += n;
            bytes += n;
        }
    }
    mark(false);
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::OwnWrites, runs.len() as u64);
        crate::copystat::add(crate::copystat::C::OwnBytes, bytes as u64);
        crate::copystat::transfer(crate::copystat::Path::CopyBack, bytes);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = bytes;
    true
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let g = guards();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark_copies(&g, first, last);
    for page in others {
        mark_copies(&g, page, page + 1);
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark_copies(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.insert(page);
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    let mut g = guards();
    let page = at / PAGE;
    for &other in others {
        for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
            let links = g.alias_of.entry(x).or_default();
            if !links.contains(&y) {
                links.push(y);
            }
        }
    }
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if others.iter().any(|&o| g.protected(o / PAGE))
        && protect_noting_as(&mut g, &[page], None, &mut Vec::new(), true).is_empty()
    {
        changed(&mut g, page, page + 1, false);
    }
}

/// Hooks supplied by the runtime (`xmem`, `VICTORY_SOFT_VIEWS`) for physical
/// page views kept in its books alone without a host `MapViewOfFile3` mapping
/// until the title's CPU touches them.
pub struct SoftViews {
    /// `(address, bytes)`: materializes any soft views overlapping the range
    /// into real host mappings; returns true if any existed and succeeded.
    pub materialize: fn(usize, usize) -> bool,
    /// `(address, code_address)`: materializes the soft view covering a
    /// faulting access; returns true if the access should be retried.
    pub fault: fn(usize, usize) -> bool,
    /// `(address, dst, bytes)`: if `address` is in a soft view, copies up to
    /// `bytes` (clamped to the view's end) from its backing section into `dst`
    /// and returns `(true, copied)`; otherwise returns `(false, distance_to_next)`.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, src, bytes)`: symmetric write into the backing section of a
    /// soft view; returns `(true, written)` or `(false, distance_to_next)`.
    pub write: fn(usize, *const u8, usize) -> (bool, usize),
    /// `(address, bytes)`: contiguous soft-view sub-ranges overlapping the
    /// requested range, as `(start, len)` pairs.
    pub runs: fn(usize, usize) -> Vec<(usize, usize)>,
}

static SOFT_VIEWS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// Installs the runtime's soft-view hooks and ensures the vectored fault
/// handler is registered so CPU touches to soft views materialize on demand.
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_VIEWS.set(hooks);
    install();
}

pub(crate) fn soft() -> Option<&'static SoftViews> {
    SOFT_VIEWS.get()
}

pub(crate) fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    match soft() {
        Some(soft) if len != 0 => (soft.runs)(at, len),
        _ => Vec::new(),
    }
}

fn soft_page(page: usize) -> bool {
    let at = page * PAGE;
    soft().is_some_and(|s| (s.runs)(at, PAGE) == [(at, PAGE)])
}

pub(crate) fn materialize(at: usize, len: usize) -> bool {
    soft().is_some_and(|s| (s.materialize)(at, len.max(1)))
}

/// Soft-view pages guarded in our books without `VirtualProtect`:
/// `[0]` direct tracker pages, `[1]` alias pages.
static SOFT_GUARDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn soft_view_guards() -> [u64; 2] {
    [
        SOFT_GUARDS[0].load(Ordering::Relaxed),
        SOFT_GUARDS[1].load(Ordering::Relaxed),
    ]
}

/// Called after the runtime materializes a soft view at `[at, at + len)` into
/// a real read-write host view: clears any soft-guard marks for it and marks
/// all trackers covering it or its aliases as changed.
pub fn title_memory_made_real(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    let others: Vec<usize> = g
        .alias_of
        .range(first..last)
        .flat_map(|(_, o)| o.iter().copied())
        .collect();
    mark_changed(&g, first, last, false);
    for page in others {
        mark_changed(&g, page, page + 1, false);
    }
    for page in first..last {
        g.at(page).protected.remove(&page);
    }
}

/// Whether a page of `[at, at + len)` is shown elsewhere too, as the
/// runtime told when it mapped it (tracked or not): a write here changes
/// the bytes there. Asked at submission, by a batch of refreshes that
/// keeps what a copy into title memory cannot have changed; it takes the
/// guard lock, shared, for one lookup and allocates nothing under it.
pub(crate) fn aliased(at: usize, len: usize) -> bool {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    shared().alias_of.range(first..last).next().is_some()
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        // Soft views (`VICTORY_SOFT_VIEWS`) sit on a `PAGE_NOACCESS` host
        // placeholder; any CPU read or write faults here, materializes the
        // host view on demand, and resumes the instruction.
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && !HOLDING.with(|h| h.get())
            && let Some(soft) = soft()
            && (soft.fault)(r.ExceptionInformation[1], r.ExceptionAddress as usize)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        if HOLDING.with(|h| h.get()) {
            if read_only(at) {
                open_under_lock(at / PAGE);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at / PAGE;
        let mut g = shared();
        g.lock_pages([page]);
        if changed(&mut g, page, page + 1, true) {
            let policy = policy();
            g.at(page).fault(page, Instant::now(), frame_now(), policy);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed memory that is read-only, as our guards make
/// it.
pub(crate) fn read_only(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READONLY
}

/// Whether `at` is committed read-write memory now.
pub(crate) fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_fault_under_the_guard_lock_does_not_hang() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        install();
        // SAFETY: a fresh block of our own.
        let block = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!block.is_null());
        let mut old = 0;
        // SAFETY: as above.
        assert_ne!(unsafe { VirtualProtect(block.cast(), PAGE, PAGE_READONLY, &mut old) }, 0);
        {
            let _g = guards();
            // SAFETY: inside the block; the handler gives write access back.
            unsafe { block.add(100).write_volatile(7) };
        }
        // SAFETY: as above.
        assert_eq!(unsafe { block.add(100).read_volatile() }, 7);
        assert!(writable(block as usize));
        drop(guards());
        assert!(OPENED_UNDER_LOCK.iter().all(|s| s.load(std::sync::atomic::Ordering::Relaxed) != block as usize / PAGE));
        // SAFETY: allocated above.
        assert_ne!(unsafe { VirtualFree(block.cast(), 0, MEM_RELEASE) }, 0);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn fault_tracking_follows_the_variable() {
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("yes"), false));
        // Tests keep tracking on, under Rosetta too.
        assert!(fault_tracking() || std::env::var("VICTORY_FAULT_TRACKING").as_deref() == Ok("0"));
    }

    #[test]
    fn tracking_is_opt_in_under_rosetta() {
        // The variable decides when it is set; otherwise tracking is on
        // except under Rosetta (`fault_tracking`'s default is `!rosetta()`).
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("2"), false));
        // Stores are patched exactly when tracking runs under Rosetta.
        assert_eq!(stores_need_patching(), fault_tracking() && rosetta());
    }

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity).
    pub(crate) fn pool(pages: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        p
    }

    /// Frees a test's allocation at `p`, unless the guards still guard or
    /// hold a page of it: then it stays allocated, as the other tests'
    /// pools do.
    ///
    /// A copy that a batch, a page table or a widened view still holds
    /// keeps its tracker after the test drops its own handle. Freed under
    /// it, the pages stayed in `protected`, and a test running at the same
    /// time that was given the same address got them unguarded:
    /// [`protect`] skips a page it has guarded already, so the new
    /// allocation stayed writable and its writes went unseen (#31: a guard
    /// test failed in 7 of 150 full runs on an M5 Pro, whichever drew the
    /// address; 2 of 300 with this). The title's own memory does not go
    /// this way: the runtime tells the guards when it unmaps it
    /// ([`title_memory_remapped`]).
    pub(crate) fn free(p: usize) {
        if still_watched(p) {
            return;
        }
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Whether the guards guard or hold a page of the allocation at `p`.
    fn still_watched(p: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // The allocation's length: its regions, while they start from `p`
        // (guarded and open pages are regions of their own).
        let mut len = 0;
        loop {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery((p + len) as *const _, &mut info, size_of_val(&info)) };
            if n == 0 || info.AllocationBase as usize != p || info.RegionSize == 0 {
                break;
            }
            len += info.RegionSize;
        }
        let (first, last) = (p / PAGE, (p + len).div_ceil(PAGE));
        let mut g = guards();
        !g.protected_in(first, last).is_empty() || g.holders.range(first..last).next().is_some()
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    /// A tracked range that starts in reserved memory and runs into plain
    /// committed memory (the host's, as the process heap was in #50) never
    /// makes that memory read-only; it is left out of the tracker instead
    /// (copied whole at each use, so the tracker is never clean).
    #[test]
    fn plain_committed_memory_is_never_guarded() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        // SAFETY: plain reservation and commit of our own memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // The last two blocks committed as plain private memory.
        // SAFETY: inside our reservation.
        assert!(!unsafe { VirtualAlloc((base + 2 * PAGE) as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let t = track(base, 4 * PAGE, true).expect("reserved memory counts as runtime memory");
        let _ = t.take(base, base + 4 * PAGE);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery((base + 2 * PAGE) as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(info.Protect, PAGE_READWRITE, "still writable");
        assert!(!t.changed(base / PAGE + 2) && !t.changed(base / PAGE + 3), "not tracked");
        assert_eq!(t.untracked(base, base + 4 * PAGE), [(base + 2 * PAGE, base + 4 * PAGE)], "copied whole");
        assert!(!t.clean(), "never clean");
        // SAFETY: writable, so no fault.
        unsafe { ((base + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        // This test tracks a mostly free address range. In the parallel suite,
        // other tests can map their views in its holes even after both of our
        // allocations succeed. Keep those views out of this address space.
        const CHILD: &str = "VICTORY_TEST_FOREIGN_WINDOW_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "watch::tests::a_range_over_foreign_memory_guards_only_the_runtimes";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run foreign-window test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "foreign-window child {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc((base + offset) as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b), "{taken:x?}");
        assert!(!taken.iter().any(|&(a, b)| a < foreign + PAGE && foreign < b), "{taken:x?}");
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(foreign), PAGE_READWRITE, "the other allocation is not");
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take_split(p, p + 2 * PAGE), (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)]));
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Pages of the ranges armed keep their bytes from before the first
    /// write after they were taken, whichever overlapping ranges armed
    /// them; a page unarmed keeps none until it is armed again, and none
    /// does once the tracker is disarmed.
    #[test]
    fn armed_ranges_keep_their_pages_bytes_from_before_the_first_write() {
        let p = pool(4);
        let t = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let all = || t.take(p, p + 4 * PAGE);
        // SAFETY: (every write below) a byte of our pool; a guarded page
        // faults into the handler, which saves it first where it is armed.
        let write = |page: usize, value: u8| unsafe { ((p + page * PAGE + 8) as *mut u8).write_volatile(value) };
        let saved = |page: usize| t.saved(p / PAGE + page).map(|bytes| bytes[8]);
        all();
        write(0, 1);
        assert_eq!(saved(0), None, "nothing armed yet");
        all();
        // Bytes 100 of page 0 to 1 of page 2: pages 0 to 2, page 3 not.
        t.arm(p + 100, p + 2 * PAGE + 1);
        t.arm(p + PAGE, p + 2 * PAGE);
        t.arm(p + PAGE + 5, p + 2 * PAGE + 1);
        t.unarm(p / PAGE + 1);
        for page in 0..4 {
            write(page, 2);
        }
        assert_eq!([saved(0), saved(1), saved(2), saved(3)], [Some(1), None, Some(0), None]);
        assert_eq!(saved(0), None, "handed out once");
        all();
        // Armed again by a range holding it.
        t.arm(p + PAGE, p + 2 * PAGE);
        write(1, 3);
        write(1, 4);
        assert_eq!(saved(1), Some(2), "from before the first write");
        t.disarm();
        all();
        write(2, 5);
        assert_eq!(saved(2), None, "disarmed");
        drop(t);
        free(p);
    }

    /// Runs armed that touch or overlap merge into one, so a page's check
    /// stays a search however many sub-ranges are armed; pages unarmed in
    /// them stay unarmed until a range holding them is armed again.
    #[test]
    fn adjacent_and_overlapping_armed_runs_coalesce() {
        let mut s = Saved::default();
        // Adjacent: [2k, 2k + 2) end to end, in order and out of it.
        for k in 0..200 {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        let mut s = Saved::default();
        for k in (0..200).rev() {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        // Overlapping, nested and disjoint.
        let mut s = Saved::default();
        s.arm(10, 20);
        s.arm(15, 25);
        assert_eq!(s.armed, [(10, 25)]);
        s.arm(12, 14);
        assert_eq!(s.armed, [(10, 25)], "nested");
        s.arm(40, 50);
        s.arm(0, 5);
        assert_eq!(s.armed, [(0, 5), (10, 25), (40, 50)], "disjoint, sorted");
        s.arm(5, 10);
        assert_eq!(s.armed, [(0, 25), (40, 50)], "touching both sides");
        s.arm(30, 35);
        s.arm(20, 45);
        assert_eq!(s.armed, [(0, 50)], "spanning several");
        s.arm(60, 70);
        s.arm(55, 55);
        assert_eq!(s.armed, [(0, 50), (60, 70)], "an empty run arms nothing");
        assert!(s.armed(0) && s.armed(49) && !s.armed(50) && !s.armed(59));
        assert!(s.armed(60) && s.armed(69) && !s.armed(70) && !s.armed(1000));
        // Unarmed pages stay out of a merged run until armed again.
        s.unarmed.insert(45);
        s.unarmed.insert(65);
        s.arm(50, 60);
        assert_eq!(s.armed, [(0, 70)]);
        assert!(!s.armed(45) && !s.armed(65) && s.armed(55));
        s.arm(44, 46);
        assert!(s.armed(45) && !s.armed(65));
        s.arm(0, 70);
        assert!(s.armed(65) && s.unarmed.is_empty());
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(track(view, 2 * PAGE, false).is_none(), "views only where asked");
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) }, b"from the disk");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    thread_local! {
        /// `VirtualProtect` calls this thread made in `protect`.
        pub(crate) static PROTECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// System calls this thread made asking about a page's region in
        /// `protect` ([`RuntimeRegions::region`]).
        pub(crate) static QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// The rest policy of what this thread takes and faults ([`policy`]).
        pub(super) static POLICY: std::cell::Cell<Policy> = const { std::cell::Cell::new(NO_REST) };
        /// The [`Narrow`] switches on for this thread, a bit each.
        pub(crate) static NARROWED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// The presented frame this thread's frame policy reads ([`frame_now`]).
        pub(crate) static FRAME: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// Whether this thread's takes hold pages in part ([`subpage`]).
        pub(crate) static SUBPAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Has this thread's takes hold pages in part ([`subpage`]) while it
    /// lives.
    pub(crate) struct Subpage(bool);

    impl Subpage {
        pub(crate) fn on() -> Subpage {
            Subpage(SUBPAGE.replace(true))
        }
    }

    impl Drop for Subpage {
        fn drop(&mut self) {
            SUBPAGE.set(self.0);
        }
    }

    /// `single` views of one page each side by side, as the runtime's page
    /// mappings make them, then one view of `single` pages: the address of
    /// the first, and of the long one.
    fn views_side_by_side(single: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = 2 * single * PAGE;
        // SAFETY: a pagefile section and a placeholder of our own, split
        // and filled with views of the section; the test keeps them.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(base, 0);
            let map = |at: usize, offset: usize, n: usize| {
                VirtualFree(at as *mut _, n * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at as *const _,
                    offset as u64,
                    n * PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, at);
            };
            for k in 0..single {
                map(base + k * PAGE, k * PAGE, 1);
            }
            let long = base + single * PAGE;
            map(long, single * PAGE, single);
            (base, long)
        }
    }

    /// Guarding pages of separate views takes one call per view, not a
    /// call over all of them that fails first and then one per page.
    #[test]
    fn takes_guard_one_view_per_call() {
        let calls = || PROTECTS.with(std::cell::Cell::get);
        // Four one-page views and a four-page view, taken together.
        let (base, _) = views_side_by_side(4);
        let t = track(base, 8 * PAGE, true).expect("views are tracked");
        let before = calls();
        assert_eq!(t.take(base, base + 8 * PAGE), [(base, base + 8 * PAGE)]);
        assert_eq!(calls() - before, 5);
        assert!((0..8).all(|k| read_only(base + k * PAGE)));
        drop(t);
        // Each kind alone, written after: the guards catch it.
        let (base, long) = views_side_by_side(4);
        for (at, want) in [(base, 4), (long, 1)] {
            let t = track(at, 4 * PAGE, true).expect("views are tracked");
            let before = calls();
            assert_eq!(t.take(at, at + 4 * PAGE), [(at, at + 4 * PAGE)]);
            assert_eq!(calls() - before, want, "calls for the views at {at:#x}");
            for k in 0..4 {
                assert!(read_only(at + k * PAGE), "page {k} at {at:#x} guarded");
            }
            // Guarded, they mark the tracker when written.
            // SAFETY: a page of the views; the handler opens it.
            unsafe { ((at + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
            assert!(t.changed(at / PAGE + 2));
            assert!(!t.changed(at / PAGE + 1));
        }
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert!(read_only(a + PAGE), "marked, still guarded: no call to guard it again");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// Pages are reported aliased while the runtime says they are shown
    /// twice, and not after either mapping changes.
    #[test]
    fn aliased_pages_are_found_by_range() {
        let (a, b) = twin_views(3);
        assert!(
            aliased(a, 1) && aliased(b + 2 * PAGE + 5, 10),
            "either view, any byte"
        );
        assert!(aliased(a + PAGE - 1, 2), "a range that reaches a page");
        assert!(!aliased(a, 0), "no bytes");
        let plain = pool(1);
        assert!(!aliased(plain, PAGE));
        free(plain);
        // One page shown once only again: its link goes, the others stay.
        title_memory_remapped(b + PAGE, PAGE);
        assert!(!aliased(a + PAGE, PAGE) && !aliased(b + PAGE, PAGE));
        assert!(aliased(a, PAGE) && aliased(b + 2 * PAGE, PAGE));
        assert!(aliased(a, usize::MAX), "no overflow");
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(!texture.changed(p / PAGE + 1) && texture.clean(), "the texture's tracker is left alone");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1), "a title write marks both");
    }

    /// A copy cut from a tracked copy (`track_copy_within`) tracks the
    /// parent's pages in its range without asking the kernel: the pages
    /// `track_copy` finds there, none the parent leaves out (those are copied
    /// whole), and once taken a title write marks it as it marks the parent.
    /// Outside the parent's range it is `track_copy`'s.
    #[test]
    fn a_copy_cut_from_a_tracked_copy_tracks_its_pages() {
        let p = pool(3);
        let parent = track_copy(p, 3 * PAGE, true).expect("pool memory is tracked");
        let pages = |t: &Tracked| t.changed.0.lock().unwrap().iter().copied().collect::<Vec<_>>();
        let (s, n) = (p + PAGE - 8, 16);
        let cut = track_copy_within(&parent, s, n, false).expect("tracked");
        let asked = track_copy(s, n, true).expect("tracked");
        assert_eq!(pages(&cut), pages(&asked));
        assert_eq!(pages(&cut), [p / PAGE, p / PAGE + 1]);
        assert!(cut.untracked.is_empty() && (cut.start, cut.end) == (s, s + n));
        // Taken, then written by the title: marked, as the parent is.
        assert_eq!(parent.take(p, p + 3 * PAGE), [(p, p + 3 * PAGE)]);
        assert_eq!(cut.take(s, s + n), [(s, s + n)]);
        assert!(!cut.changed(p / PAGE + 1));
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 4) as *mut u8).write_volatile(1) };
        assert!(cut.changed(p / PAGE + 1) && parent.changed(p / PAGE + 1), "a title write marks both");
        // A page the parent leaves out is left out here too.
        let left_out = Tracked {
            start: p,
            end: p + 3 * PAGE,
            changed: Arc::new(Changed(Mutex::default(), Mutex::default(), None, true, true)),
            untracked: vec![(p + PAGE, p + 2 * PAGE)],
            pending: None,
        };
        let around = track_copy_within(&left_out, p + 100, 2 * PAGE, false).expect("tracked");
        assert_eq!(pages(&around), [p / PAGE, p / PAGE + 2]);
        assert_eq!(around.untracked, [(p + PAGE, p + 2 * PAGE)]);
        // Past the parent's range: as `track_copy`.
        let past = track_copy_within(&left_out, p + 2 * PAGE, 2 * PAGE, false);
        let direct = track_copy(p + 2 * PAGE, 2 * PAGE, true);
        assert_eq!(past.as_ref().map(pages), direct.as_ref().map(pages));
        drop((cut, asked, around, past, direct, left_out, parent));
        free(p);
    }

    /// A copy's tracker made without the guard lock (`defer`) holds all its
    /// pages as changed until it is registered; its first take registers it
    /// if the registrar did not, and from then on a title write marks it.
    /// One dropped before it is registered leaves no holder naming it.
    #[test]
    fn a_tracker_made_without_the_lock_is_registered_by_its_first_take() {
        let p = pool(2);
        let parent = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let s = p + PAGE + 64;
        let cut = track_copy_within(&parent, s, 256, true).expect("tracked");
        assert!(cut.changed(p / PAGE + 1), "all its pages count as changed");
        assert_eq!(cut.take(s, s + 256), [(s, s + 256)]);
        assert!(!cut.pending.as_ref().unwrap().load(Ordering::Acquire), "registered by its take at the latest");
        assert!(!cut.changed(p / PAGE + 1));
        let _ = parent.take(p, p + 2 * PAGE);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(cut.changed(p / PAGE + 1), "a title write marks it");
        // Dropped at once (before the registrar, if it is not quicker).
        let early = track_copy_within(&parent, p + 512, 128, true).expect("tracked");
        let named = Arc::downgrade(&early.changed);
        drop(early);
        assert!(named.upgrade().is_none(), "no holder names it");
        drop((cut, parent));
        free(p);
    }

    /// A write under way on another mapping of a page keeps the page open
    /// there, so taking the page (or marking it taken) through its tracked
    /// mapping must leave it changed and keep what was saved of it; aliasing
    /// a busy mapping to a guarded one must mark the guarded page changed.
    #[test]
    fn a_busy_alias_leaves_the_page_changed_and_keeps_saved_bytes() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        t.arm(a, a + PAGE);
        let write = writing(b, 16);
        assert!(t.changed(a / PAGE));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.changed(a / PAGE), "take must leave the page changed");
        t.taken(&[a / PAGE]);
        assert!(t.changed(a / PAGE), "taken must leave the page changed");
        // SAFETY: the second view of the page, kept open by `write`.
        unsafe { (b as *mut u32).write_volatile(0x1234) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        drop(write);
        let saved = t.saved(a / PAGE).expect("saved bytes survive");
        assert_eq!(&saved[..4], &[0, 0, 0, 0]);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + PAGE).is_empty(), "taken once the write ended");
        let (c, _) = twin_views(1);
        let busy_c = writing(c, 16);
        title_memory_aliased(c, &[a]);
        assert!(
            t.changed(a / PAGE),
            "aliasing a busy page marks the tracked one"
        );
        drop(busy_c);
    }

    /// Memory given up while a tracker holds it guarded (a pool page
    /// decommitted here; the title frees and allocates its pools again,
    /// which no one tells the guards of) is guarded when it comes back: the
    /// guard goes with it, and a take while it goes leaves it unguarded. A
    /// guard set that still named the page would skip it as guarded already,
    /// and the new memory's writes would go unseen.
    #[test]
    fn memory_given_up_under_a_guard_is_guarded_when_it_comes_back() {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let p = pool(2);
        let page = p + PAGE;
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(read_only(page));
        let going = title_memory_unmapping(page, PAGE);
        assert!(writable(page), "given up: no guard while it goes");
        assert_eq!(
            t.take(p, p + 2 * PAGE),
            [(page, p + 2 * PAGE)],
            "changed, and taken"
        );
        assert!(writable(page), "a take while it goes guards nothing");
        // SAFETY: the second page of our pool; the reservation stays.
        let freed = unsafe { VirtualFree(page as *mut _, PAGE, MEM_DECOMMIT) };
        assert_ne!(freed, 0);
        drop(going);
        // SAFETY: the same page of our reservation, committed again.
        let back =
            unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(back, page);
        assert_eq!(t.take(p, p + 2 * PAGE), [(page, p + 2 * PAGE)]);
        assert!(read_only(page), "the memory that came back is guarded");
        // SAFETY: a byte of the page, guarded: the handler opens it.
        unsafe { ((page + 8) as *mut u8).write_volatile(1) };
        assert!(t.changed(page / PAGE), "and its writes are seen");
        drop(t);
        free(p);
    }

    /// Memory kept mapped and handed out again (`title_memory_recycled`,
    /// list upload memory with `VICTORY_UPLOAD_POOL`): the guard a copy's
    /// take left on it is opened, so clearing it and its next owner's first
    /// store do not fault on a page nobody tracks; a copy that still holds
    /// the memory takes it again, and a later take guards it as before.
    #[test]
    fn memory_handed_out_again_is_open_cleared_and_changed() {
        let p = pool(1);
        poke(p + 16, 0xab);
        let t = track(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "taken: guarded");
        let mut seen = (false, 0xffu8);
        title_memory_recycled(p, PAGE, || {
            seen.0 = writable(p);
            // SAFETY: the test's own page, opened by the call.
            unsafe {
                std::ptr::write_bytes(p as *mut u8, 0, PAGE);
                seen.1 = ((p + 16) as *const u8).read_volatile();
            }
        });
        assert_eq!(seen, (true, 0), "open while it is cleared, and cleared");
        assert!(writable(p), "handed out open");
        // The next owner's first store lands with no guard in its way.
        poke(p + 32, 7);
        assert!(writable(p));
        // A copy still holding the memory takes all of it again, and its
        // take guards it: the owner's next store faults and is seen.
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)], "changed for the copy that still holds it");
        assert!(read_only(p));
        poke(p + 48, 9);
        assert!(t.changed(p / PAGE), "a store after the take is seen");
        // SAFETY: the test's page.
        assert_eq!(unsafe { ((p + 32) as *const u8).read_volatile() }, 7);
        drop(t);
        free(p);
    }

    /// With length 0, the whole allocation at the address goes (as
    /// `VirtualFree` with `MEM_RELEASE` frees it).
    #[test]
    fn unmapping_with_no_length_takes_the_whole_allocation() {
        let p = pool(3);
        let t = track(p, 3 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p, p + 3 * PAGE)]);
        let going = title_memory_unmapping(p, 0);
        assert!((0..3).all(|k| writable(p + k * PAGE)));
        assert_eq!(t.take(p, p + 3 * PAGE), [(p, p + 3 * PAGE)]);
        drop(going);
        drop(t);
        free(p);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    /// Sets this thread's rest policy while it lives.
    pub(crate) struct Resting(Policy);

    impl Resting {
        pub(crate) fn new(rest: Duration, window: Duration) -> Resting {
            Resting(POLICY.replace(Policy { rest, window, frames: 0 }))
        }
    }

    impl Drop for Resting {
        fn drop(&mut self) {
            POLICY.set(self.0);
        }
    }

    /// A byte written at `at`, inside memory of the test's: a guarded page
    /// faults into the handler.
    fn poke(at: usize, value: u8) {
        // SAFETY: the caller's allocation.
        unsafe { (at as *mut u8).write_volatile(value) };
    }

    #[test]
    fn the_rest_policy_follows_the_variables() {
        let ms = Duration::from_millis;
        assert_eq!(Policy::parse(None, None), Policy { rest: ms(20), window: ms(100), frames: 0 });
        assert_eq!(Policy::parse(Some("3"), Some("50")), Policy { rest: ms(3), window: ms(50), frames: 0 });
        assert_eq!((Policy::frames(None), Policy::frames(Some("3")), Policy::frames(Some("0")), Policy::frames(Some("x"))), (8, 3, 8, 8));
        assert_eq!(Policy::parse(Some("0"), Some("50")), NO_REST, "0: no rest");
        assert_eq!(Policy::parse(Some("x"), Some("y")), Policy::parse(None, None));
    }

    /// A page that faults twice within the window rests: a buffer copy's
    /// take leaves it open and changed, so it is copied at every take; the
    /// first take after the rest guards it again, and the next write faults.
    #[test]
    fn a_page_faulting_again_rests_until_its_rest_is_over() {
        let rest = Duration::from_millis(400);
        let _policy = Resting::new(rest, Duration::from_secs(60));
        let p = pool(2);
        let t = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let take = || t.take(p, p + 2 * PAGE);
        let first = [(p, p + PAGE)];
        take();
        poke(p, 1);
        assert_eq!(take(), first);
        assert!(read_only(p), "one fault: guarded again");
        poke(p, 2);
        let since = Instant::now();
        assert_eq!(take(), first, "copied");
        assert!(writable(p), "faulted again within the window: left open");
        assert!(read_only(p + PAGE), "its neighbour never faulted");
        assert!(t.changed(p / PAGE) && !t.clean(), "so it stays changed");
        poke(p, 3);
        assert_eq!(take(), first, "a write with no fault is copied all the same");
        assert!(since.elapsed() < rest, "the machine stalled longer than the rest");
        std::thread::sleep(rest + Duration::from_millis(50));
        // Armed again before anything relies on a fault.
        assert_eq!(take(), first);
        assert!(read_only(p) && !t.changed(p / PAGE) && t.clean());
        assert!(take().is_empty());
        poke(p, 4);
        assert!(t.changed(p / PAGE), "the guard sees the next write");
        drop(t);
        free(p);
    }

    /// Faults further apart than the window, and any with no rest asked,
    /// leave the take guarding as ever.
    #[test]
    fn faults_apart_or_without_a_rest_are_guarded_at_once() {
        let p = pool(1);
        let t = track_copy(p, PAGE, true).expect("tracked");
        for policy in [(Duration::from_secs(60), Duration::from_millis(20)), (Duration::ZERO, Duration::ZERO)] {
            let _policy = Resting::new(policy.0, policy.1);
            t.take(p, p + PAGE);
            for k in 0..3 {
                std::thread::sleep(Duration::from_millis(50));
                poke(p, k);
                t.take(p, p + PAGE);
                assert!(read_only(p) && t.clean(), "{policy:?}, write {k}");
            }
        }
        drop(t);
        free(p);
    }

    /// A page's writes are forgotten with it: memory mapped anew, or tracked
    /// anew at the address, does not start out resting.
    #[test]
    fn a_rest_ends_with_the_memory() {
        let _policy = Resting::new(Duration::from_secs(60), Duration::from_secs(60));
        let p = pool(1);
        let heat = |t: &Tracked| {
            for k in 0..2 {
                t.take(p, p + PAGE);
                poke(p, k);
            }
            t.take(p, p + PAGE);
            assert!(writable(p) && !t.clean());
        };
        let t = track_copy(p, PAGE, true).expect("tracked");
        heat(&t);
        title_memory_remapped(p, PAGE);
        t.take(p, p + PAGE);
        assert!(read_only(p) && t.clean(), "other memory now");
        poke(p, 5);
        heat(&t);
        drop(t);
        let t = track_copy(p, PAGE, true).expect("tracked");
        t.take(p, p + PAGE);
        assert!(read_only(p) && t.clean(), "tracked anew");
        drop(t);
        free(p);
    }

    /// Only buffer copies rest: a tracker that would have to do its work
    /// again for a page that did not change (a texture, a heap) guards it,
    /// which ends the rest for the copies too.
    #[test]
    fn a_texture_tracker_guards_a_resting_page() {
        let _policy = Resting::new(Duration::from_secs(60), Duration::from_secs(60));
        let p = pool(1);
        let copy = track_copy(p, PAGE, true).expect("tracked");
        let texture = track(p, PAGE, true).expect("tracked");
        for k in 0..2 {
            copy.take(p, p + PAGE);
            poke(p, k);
        }
        copy.take(p, p + PAGE);
        assert!(writable(p) && !copy.clean());
        texture.take(p, p + PAGE);
        assert!(read_only(p) && texture.clean());
        copy.take(p, p + PAGE);
        assert!(copy.clean(), "guarded already");
        poke(p, 9);
        assert!(copy.changed(p / PAGE) && texture.changed(p / PAGE));
        drop((copy, texture));
        free(p);
    }

    /// A page whose other mapping rests cannot be taken until that mapping
    /// is guarded: it stays changed, so a write there, which faults no more,
    /// is copied.
    #[test]
    fn a_resting_mapping_keeps_the_others_changed() {
        let rest = Duration::from_millis(400);
        let _policy = Resting::new(rest, Duration::from_secs(60));
        let (a, b) = twin_views(1);
        let t = track_copy(a, PAGE, true).expect("views are tracked");
        for k in 0..2 {
            t.take(a, a + PAGE);
            poke(b + 4, k);
        }
        let since = Instant::now();
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(writable(b) && t.changed(a / PAGE));
        poke(b + 4, 7);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(since.elapsed() < rest, "the machine stalled longer than the rest");
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + 4) as *const u8).read_volatile() }, 7);
        std::thread::sleep(rest + Duration::from_millis(50));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(read_only(a) && read_only(b) && t.clean());
        poke(b + 4, 8);
        assert!(t.changed(a / PAGE));
        drop(t);
    }

    /// What a copy holds of a resting page is kept for copy-back: from a
    /// refresh of all the tracker holds of it, through a disarm, until the
    /// page is guarded again or shows other memory.
    #[test]
    fn a_resting_pages_copied_bytes_are_kept_until_it_is_guarded() {
        let rest = Duration::from_millis(400);
        let _policy = Resting::new(rest, Duration::from_secs(60));
        let p = pool(2);
        let t = track_copy(p, 2 * PAGE, true).expect("tracked");
        let heat = || {
            for k in 0..2 {
                t.take(p, p + 2 * PAGE);
                poke(p, k);
            }
            t.take(p, p + 2 * PAGE);
            assert!(writable(p));
        };
        let bytes = vec![5u8; PAGE];
        heat();
        t.refreshed(p + 100, &bytes[..200]);
        assert!(t.rest_saved(p / PAGE).is_none(), "part of the page says nothing of the rest");
        t.refreshed(p, &bytes);
        t.refreshed(p + 8, &[6]);
        t.disarm();
        let kept = t.rest_saved(p / PAGE).expect("kept");
        assert_eq!((kept[0], kept[8], kept[9]), (5, 6, 5));
        t.refreshed(p + PAGE, &bytes);
        assert!(t.rest_saved(p / PAGE + 1).is_none(), "a page that does not rest");
        t.refreshed(p, &bytes);
        title_memory_remapped(p, PAGE);
        assert!(t.rest_saved(p / PAGE).is_none(), "other memory now");
        heat();
        t.refreshed(p, &bytes);
        std::thread::sleep(rest + Duration::from_millis(50));
        t.take(p, p + 2 * PAGE);
        assert!(read_only(p) && t.rest_saved(p / PAGE).is_none(), "guarded again");
        drop(t);
        free(p);
    }

    /// A write on the thread holding the shared lock does not hang.
    #[test]
    fn a_fault_under_the_shared_guard_lock_does_not_hang() {
        let p = pool(1);
        let t = track(p, PAGE, true).expect("tracked");
        t.take(p, p + PAGE);
        {
            let mut g = shared();
            g.lock_pages([p / PAGE]);
            poke(p + 100, 7);
        }
        assert!(writable(p));
        drop(guards());
        assert!(t.changed(p / PAGE), "marked by the next holder");
        drop(t);
        free(p);
    }

    /// A write fault waits for a holder that changes pages of its stripe and
    /// for no other.
    #[test]
    fn a_fault_waits_only_for_its_stripe() {
        // Alone in a process: a test taking the lock alone meanwhile would
        // have the faults wait behind it.
        const CHILD: &str = "VICTORY_TEST_STRIPE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "watch::tests::a_fault_waits_only_for_its_stripe";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run the stripe test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "stripe child {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        let p = pool(2 * STRIPE_PAGES);
        let other = p + STRIPE_PAGES * PAGE;
        assert_ne!(stripe_of(p / PAGE), stripe_of(other / PAGE));
        let t = track(p, 2 * STRIPE_PAGES * PAGE, true).expect("tracked");
        t.take(p, p + 2 * STRIPE_PAGES * PAGE);
        let mut g = shared();
        g.lock_pages([p / PAGE]);
        let write = |at: usize| {
            let (done, wait) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                poke(at, 1);
                done.send(()).ok();
            });
            wait
        };
        let free_one = write(other);
        assert!(free_one.recv_timeout(Duration::from_secs(10)).is_ok(), "another stripe: no wait");
        let held_one = write(p);
        assert!(held_one.recv_timeout(Duration::from_millis(200)).is_err(), "its stripe: waits");
        drop(g);
        assert!(held_one.recv_timeout(Duration::from_secs(10)).is_ok());
        assert!(t.changed(p / PAGE) && t.changed(other / PAGE));
    }

    /// Writers fault while several copies take the same pages, through two
    /// mappings of them, with and without a rest: when the writing is over,
    /// every copy holds what the memory holds.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn no_write_is_lost_between_faults_and_takes() {
        const PAGES: usize = 40;
        for rest in [Duration::ZERO, Duration::from_micros(300)] {
            let (a, b) = twin_views(PAGES);
            let trackers: Vec<Tracked> =
                (0..3).map(|_| track_copy(a, PAGES * PAGE, true).expect("views are tracked")).collect();
            let writing = std::sync::atomic::AtomicUsize::new(4);
            std::thread::scope(|s| {
                for w in 0..4usize {
                    let writing = &writing;
                    s.spawn(move || {
                        let mut seed = w as u64 * 7919 + 1;
                        for n in 1..=20_000u64 {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            let page = (seed >> 33) as usize % PAGES;
                            let view = if seed >> 20 & 1 == 0 { a } else { b };
                            // SAFETY: this writer's own word of a page.
                            unsafe { ((view + page * PAGE + 8 * w) as *mut u64).write_volatile(n) };
                        }
                        writing.fetch_sub(1, Ordering::Release);
                    });
                }
                for t in &trackers {
                    let writing = &writing;
                    s.spawn(move || {
                        let _policy = Resting::new(rest, Duration::from_secs(1));
                        // The copy: the writers' words of every page.
                        let mut copy = vec![[0u64; 4]; PAGES];
                        let mut take = || {
                            for (from, to) in t.take(a, a + PAGES * PAGE) {
                                for page in (from - a) / PAGE..(to - a) / PAGE {
                                    for (w, word) in copy[page].iter_mut().enumerate() {
                                        // SAFETY: a word of the view.
                                        *word = unsafe { ((a + page * PAGE + 8 * w) as *const u64).read_volatile() };
                                    }
                                }
                            }
                        };
                        while writing.load(Ordering::Acquire) != 0 {
                            take();
                        }
                        take();
                        for (page, words) in copy.iter().enumerate() {
                            for (w, &word) in words.iter().enumerate() {
                                // SAFETY: as above; the writers are done.
                                let now = unsafe { ((a + page * PAGE + 8 * w) as *const u64).read_volatile() };
                                assert_eq!(word, now, "rest {rest:?}, page {page}, writer {w}");
                            }
                        }
                    });
                }
            });
        }
    }

    /// Soft views for tests (`VICTORY_SOFT_VIEWS`): the ranges registered
    /// here are soft to the guards. One set for every test of the process,
    /// as the hooks are installed once ([`use_soft_views`]); each test
    /// registers its own reservations. `materialize` only notes what it was
    /// asked for and makes nothing real.
    static TEST_SOFT: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    static TEST_MATERIALIZED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn test_soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
        let end = at.saturating_add(len);
        let mut out = Vec::new();
        for &(base, size) in TEST_SOFT.lock().unwrap().iter() {
            let (a, b) = (at.max(base), end.min(base + size));
            if a < b {
                out.push((a, b - a));
            }
        }
        out.sort_unstable();
        out
    }

    /// Makes `[at, at + len)` a soft view (installing the test hooks first).
    fn soft_test_view(at: usize, len: usize) {
        use_soft_views(SoftViews {
            materialize: |at, len| {
                if !test_soft_runs(at, len).is_empty() {
                    TEST_MATERIALIZED.lock().unwrap().push((at, len));
                }
                false
            },
            fault: |_, _| false,
            read: |_, _, len| (false, len),
            write: |_, _, len| (false, len),
            runs: test_soft_runs,
        });
        TEST_SOFT.lock().unwrap().push((at, len));
    }

    /// The soft view at `at` is no more.
    fn soft_test_view_gone(at: usize) {
        TEST_SOFT.lock().unwrap().retain(|&(b, _)| b != at);
    }

    /// Whether the hooks were asked to materialize part of `[at, at + len)`.
    fn materialized_in(at: usize, len: usize) -> bool {
        TEST_MATERIALIZED.lock().unwrap().iter().any(|&(a, n)| a < at + len && at < a + n.max(1))
    }

    #[test]
    fn soft_views_guard_open_and_made_real_without_virtual_protect() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        // A reserved (PAGE_NOACCESS) region that VirtualProtect would reject.
        // SAFETY: standalone reservation freed at the end of the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        soft_test_view(base, PAGE);

        let t = track_copy(base, 2 * PAGE, true).expect("placeholder range is tracked");
        let before_protects = PROTECTS.with(|n| n.get());
        let before_guards = soft_view_guards()[0];
        let (copy, zero) = t.take_split(base, base + 2 * PAGE);
        // Page 0 is soft -> taken in `copy` with ZERO VirtualProtect calls;
        // Page 1 is genuinely unmapped -> returned in `zero`.
        assert_eq!(copy, vec![(base, base + PAGE)]);
        assert_eq!(zero, vec![(base + PAGE, base + 2 * PAGE)]);
        assert_eq!(PROTECTS.with(|n| n.get()), before_protects);
        assert!(soft_view_guards()[0] > before_guards);
        assert!(!t.changed(base / PAGE));

        // Materializing marks the tracker dirty again without calling VirtualProtect.
        soft_test_view_gone(base);
        title_memory_made_real(base, PAGE);
        assert!(t.changed(base / PAGE));
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// What a part holds: the gaps of a range are what it lacks, in order,
    /// and the range is held after; ranges that touch join.
    #[test]
    fn a_part_gives_what_it_lacks_and_then_holds_it() {
        let mut part = Part::default();
        assert_eq!(part.gaps(100, 200), [(100, 200)]);
        assert!(part.gaps(120, 180).is_empty());
        assert_eq!(part.gaps(150, 250), [(200, 250)]);
        assert_eq!(part.gaps(300, 400), [(300, 400)]);
        assert_eq!(part.held, [(100, 250), (300, 400)]);
        assert_eq!(part.gaps(0, 500), [(0, 100), (250, 300), (400, 500)]);
        assert_eq!(part.held, [(0, 500)]);
        assert!(part.covers(0, 500) && part.covers(10, 20) && !part.covers(0, 501));
        // Touching ranges join; an empty range holds nothing.
        let mut part = Part::default();
        part.add(10, 20);
        part.add(20, 30);
        part.add(5, 5);
        assert_eq!(part.held, [(10, 30)]);
        part.add(40, 50);
        part.add(0, 10);
        assert_eq!(part.held, [(0, 30), (40, 50)]);
        assert!(!part.covers(25, 45));
    }

    /// With parts kept, a page a range holds only in part is guarded and the
    /// bytes it took are not copied again until the page is written; then
    /// all of it is copied again. Taking the rest holds the page whole, and
    /// the tracker is clean only then.
    #[test]
    fn a_page_held_in_part_copies_only_what_it_lacks() {
        let _on = Subpage::on();
        let p = pool(2);
        let t = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(read_only(p), "guarded though taken in part");
        assert!(!t.changed(p / PAGE));
        assert!(t.take(p + 100, p + 200).is_empty(), "held already");
        assert!(t.take(p + 120, p + 180).is_empty(), "held already");
        assert_eq!(t.take(p + 150, p + 300), [(p + 200, p + 300)]);
        assert!(!t.clean(), "a page held in part keeps the tracker dirty");
        // A write anywhere in the page: all of it is old.
        poke(p + PAGE - 1, 9);
        assert!(t.changed(p / PAGE));
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(t.take(p + 100, p + 200).is_empty());
        // The second page whole, the first one's rest: the page is held whole.
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 100), (p + 200, p + 2 * PAGE)]);
        assert!(t.clean());
        assert!(t.take(p, p + 2 * PAGE).is_empty());
        poke(p + 8, 1);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        drop(t);
        free(p);
    }

    /// `VICTORY_SYNC_EPOCH`'s question ([`Tracked::unchanged`]) answers what
    /// a take of the range would find: nothing only where no page is changed
    /// and every page held in part holds the range's bytes of it. Each answer
    /// here is checked against the take that follows it.
    #[test]
    fn unchanged_is_what_a_take_would_find() {
        let _on = Subpage::on();
        let p = pool(2);
        let t = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert!(!t.unchanged(p, p + 2 * PAGE), "nothing taken yet");
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(!t.changed(p / PAGE), "held in part");
        assert!(t.unchanged(p + 120, p + 180), "the part holds it");
        assert!(t.take(p + 120, p + 180).is_empty(), "and the take finds nothing");
        assert!(!t.unchanged(p + 150, p + 300), "the part lacks [200, 300)");
        assert_eq!(t.take(p + 150, p + 300), [(p + 200, p + 300)], "which the take copies");
        assert!(t.unchanged(p + 100, p + 300), "held now");
        assert!(!t.unchanged(p + PAGE, p + PAGE + 8), "the second page is changed");
        assert!(!t.unchanged(p + 100, p + PAGE + 8), "so is a range reaching it");
        assert_eq!(t.take(p + PAGE, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(t.unchanged(p + PAGE, p + 2 * PAGE));
        assert!(t.take(p + PAGE, p + 2 * PAGE).is_empty());
        assert!(!t.unchanged(p, p + 2 * PAGE), "the first page's part lacks [0, 100)");
        // A write anywhere in the page: all of it is due.
        poke(p + PAGE - 1, 9);
        assert!(!t.unchanged(p + 100, p + 200));
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(t.unchanged(p + 100, p + 200));
        // Held whole: clean, unchanged everywhere.
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 100), (p + 200, p + PAGE)]);
        assert!(t.clean() && t.unchanged(p, p + 2 * PAGE));
        // Outside the tracked memory nothing is due.
        assert!(t.unchanged(p + 2 * PAGE, p + 3 * PAGE));
        drop(t);
        free(p);
    }

    /// With parts dropped (the switch off), a page held in part is due: the
    /// take that meets the part makes it changed and copies the range.
    #[test]
    fn a_part_met_with_the_switch_off_is_not_unchanged() {
        if std::env::var_os("VICTORY_MEM_SUBPAGE").is_some() {
            return; // the suite runs with parts kept
        }
        let p = pool(1);
        let t = track_copy(p, PAGE, true).expect("pool memory is tracked");
        {
            let _on = Subpage::on();
            assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
            assert!(t.unchanged(p + 100, p + 200), "held while on");
        }
        assert!(!t.unchanged(p + 100, p + 200), "off: the part goes at the next take");
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)], "which copies it");
        assert!(t.changed(p / PAGE));
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(t.unchanged(p, p + PAGE));
        drop(t);
        free(p);
    }

    /// Without the switch nothing changes: a page a range holds in part is
    /// copied in part and stays changed. A part kept while it was on is
    /// dropped by the first take that meets it while it is off.
    #[test]
    fn parts_are_kept_only_while_asked() {
        if std::env::var_os("VICTORY_MEM_SUBPAGE").is_some() {
            return; // the suite runs with parts kept
        }
        let p = pool(1);
        let t = track_copy(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(t.changed(p / PAGE));
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)], "copied again");
        {
            let _on = Subpage::on();
            assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
            assert!(t.take(p + 100, p + 200).is_empty(), "held");
        }
        assert!(!t.changed(p / PAGE));
        assert_eq!(t.take(p + 150, p + 250), [(p + 150, p + 250)], "dropped while off: copied in part");
        assert!(t.changed(p / PAGE), "and changed, as without parts");
        assert_eq!(t.take(p + 150, p + 250), [(p + 150, p + 250)]);
        poke(p + 4, 2);
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Pages armed for shaders' writes are not held in part (copy-back reads
    /// their title bytes as the copy's from before), nor are textures'
    /// trackers' pages.
    #[test]
    fn armed_pages_and_other_trackers_are_not_held_in_part() {
        let _on = Subpage::on();
        let p = pool(1);
        let t = track_copy(p, PAGE, true).expect("pool memory is tracked");
        t.arm(p, p + PAGE);
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(t.changed(p / PAGE), "armed: copied in part, still changed");
        t.disarm();
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(!t.changed(p / PAGE), "disarmed: held in part");
        let texture = track(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(texture.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(texture.changed(p / PAGE), "not a buffer copy's");
        drop((t, texture));
        free(p);
    }

    /// A page held in part found at copy-back is released: it counts as
    /// changed again, so the next take copies what it asks for, and a title
    /// write to it is not saved as the copy's bytes from before.
    #[test]
    fn a_part_released_at_copy_back_is_changed_again() {
        let _on = Subpage::on();
        let p = pool(1);
        let t = track_copy(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        assert!(!t.release_part(p / PAGE + 1), "no part there");
        assert!(t.release_part(p / PAGE));
        assert!(!t.release_part(p / PAGE), "released once");
        assert!(t.changed(p / PAGE) && !t.clean());
        assert_eq!(t.take(p + 100, p + 200), [(p + 100, p + 200)]);
        // Held in part, armed later, then written: nothing saved.
        t.arm(p, p + PAGE);
        poke(p + 150, 3);
        assert!(t.saved(p / PAGE).is_none());
        assert!(t.changed(p / PAGE));
        t.disarm();
        drop(t);
        free(p);
    }

    /// Writers fault while copies take random ranges of the same pages,
    /// holding pages in part: when the writing is over, a take of any range
    /// leaves the copy equal to the memory there.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn no_write_is_lost_with_pages_held_in_part() {
        const PAGES: usize = 8;
        let (a, b) = twin_views(PAGES);
        let trackers: Vec<Tracked> =
            (0..3).map(|_| track_copy(a, PAGES * PAGE, true).expect("views are tracked")).collect();
        let writing = std::sync::atomic::AtomicUsize::new(4);
        let read = |at: usize| {
            // SAFETY: a byte of the view.
            unsafe { (at as *const u8).read_volatile() }
        };
        std::thread::scope(|s| {
            for w in 0..4usize {
                let writing = &writing;
                s.spawn(move || {
                    let mut seed = w as u64 * 7919 + 1;
                    for n in 1..=20_000u64 {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let at = (seed >> 33) as usize % (PAGES * PAGE);
                        let view = if seed >> 20 & 1 == 0 { a } else { b };
                        // SAFETY: a byte of the view.
                        unsafe { ((view + at) as *mut u8).write_volatile(n as u8) };
                    }
                    writing.fetch_sub(1, Ordering::Release);
                });
            }
            for (k, t) in trackers.iter().enumerate() {
                let writing = &writing;
                s.spawn(move || {
                    let _on = Subpage::on();
                    let mut copy = vec![0u8; PAGES * PAGE];
                    let mut seed = k as u64 * 104_729 + 3;
                    let mut range = || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let from = (seed >> 33) as usize % (PAGES * PAGE);
                        let len = 1 + (seed >> 13) as usize % (3 * PAGE / 2);
                        (from, (from + len).min(PAGES * PAGE))
                    };
                    let take = |copy: &mut [u8], from: usize, to: usize| {
                        for (x, y) in t.take(a + from, a + to) {
                            for at in x..y {
                                copy[at - a] = read(at);
                            }
                        }
                    };
                    while writing.load(Ordering::Acquire) != 0 {
                        let (from, to) = range();
                        take(&mut copy, from, to);
                    }
                    for _ in 0..200 {
                        let (from, to) = range();
                        take(&mut copy, from, to);
                        for at in from..to {
                            assert_eq!(copy[at], read(a + at), "tracker {k}, byte {at:#x} of {from:#x}..{to:#x}");
                        }
                    }
                });
            }
        });
    }

    /// The [`Narrow`] switches `on` for this thread while it lives (the
    /// others off).
    pub(crate) struct Narrowed(u32);

    impl Narrowed {
        pub(crate) fn new(on: &[Narrow]) -> Narrowed {
            Narrowed(NARROWED.replace(on.iter().fold(0, |m, &w| m | 1 << w as u32)))
        }
    }

    impl Drop for Narrowed {
        fn drop(&mut self) {
            NARROWED.set(self.0);
        }
    }

    /// `VirtualProtect` calls this thread made in `protect` so far.
    pub(crate) fn protect_calls() -> usize {
        PROTECTS.with(std::cell::Cell::get)
    }

    fn queries() -> usize {
        QUERIES.with(std::cell::Cell::get)
    }

    /// Two views of one fresh pagefile section of `pages` pages, not
    /// reported to each other as the title's mappings are: the first plays
    /// the runtime's own view of the section ([`title_memory_shown_from`]),
    /// the second the title's.
    pub(crate) fn section_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            assert!(!section.is_null());
            let own = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            let title = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            assert!(own != 0 && title != 0);
            (own, title)
        }
    }

    /// `VICTORY_PROTECT_KNOWN`: a page guarded once is guarded again with
    /// one call and no question about its region, until it shows other
    /// memory, no tracker holds it, or guarding it fails. Off, every guard
    /// asks.
    #[test]
    fn known_pages_are_guarded_again_without_asking() {
        let (base, long) = views_side_by_side(2);
        for known in [true, false] {
            let on: &[Narrow] = if known { &[Narrow::Known] } else { &[] };
            let _on = Narrowed::new(on);
            let t = track(base, 2 * PAGE, true).expect("views are tracked");
            let u = track(long, 2 * PAGE, true).expect("views are tracked");
            let (c, q) = (protect_calls(), queries());
            assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
            assert_eq!(u.take(long, long + 2 * PAGE), [(long, long + 2 * PAGE)]);
            assert_eq!(protect_calls() - c, 3, "a call per view");
            assert!(queries() - q >= 3, "each region asked about first");
            for at in [base, base + PAGE, long, long + PAGE] {
                poke(at + 8, 1);
            }
            let (c, q) = (protect_calls(), queries());
            assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
            assert_eq!(u.take(long, long + 2 * PAGE), [(long, long + 2 * PAGE)]);
            assert_eq!(protect_calls() - c, 3, "known pages of a view still go in one call");
            if known {
                assert_eq!(queries() - q, 0, "guarded again without a question");
            } else {
                assert!(queries() - q >= 3, "off: asked again");
            }
            assert!([base, base + PAGE, long, long + PAGE].iter().all(|&at| read_only(at)));
            // Other memory at a page: asked about again.
            title_memory_remapped(base, PAGE);
            let q = queries();
            assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
            assert!(queries() > q, "remapped: asked again");
            assert!(read_only(base));
            drop((t, u));
            let mut g = guards();
            for at in [base, base + PAGE, long, long + PAGE] {
                assert!(!g.at(at / PAGE).known.contains_key(&(at / PAGE)), "nobody holds it: forgotten");
            }
        }
    }

    /// A known page whose memory went without a word (here a view unmapped
    /// behind the guards' back) is guarded no more: guarding it fails, what
    /// was known of it goes, and it is taken as nothing mapped.
    #[test]
    fn a_known_page_that_cannot_be_guarded_is_asked_about_again() {
        use windows_sys::Win32::System::Memory::{MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let _on = Narrowed::new(&[Narrow::Known]);
        let (base, _) = views_side_by_side(2);
        let t = track(base, 2 * PAGE, true).expect("views are tracked");
        t.take(base, base + 2 * PAGE);
        poke(base + PAGE + 8, 1);
        assert!(guards().at(base / PAGE + 1).known.contains_key(&(base / PAGE + 1)));
        // SAFETY: the test's own one-page view, back to a placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: (base + PAGE) as *mut _ }, MEM_PRESERVE_PLACEHOLDER)
        };
        let (copy, zero) = t.take_split(base, base + 2 * PAGE);
        assert!(copy.is_empty() && zero == [(base + PAGE, base + 2 * PAGE)], "{copy:x?} {zero:x?}");
        assert!(!guards().at(base / PAGE + 1).known.contains_key(&(base / PAGE + 1)), "forgotten");
        drop(t);
    }

    /// `VICTORY_PROTECT_MARK`: a write that landed through another mapping
    /// marks the page's trackers, and those of the pages showing the same
    /// memory, and leaves the guards: no call to open, none to guard again.
    /// Off, the page is opened as before a kernel write.
    #[test]
    fn writes_through_another_view_mark_without_opening() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        let take = || {
            t.take(a, a + PAGE);
            u.take(b, b + PAGE);
            assert!(read_only(a) && read_only(b) && t.clean() && u.clean());
        };
        take();
        {
            let _on = Narrowed::new(&[Narrow::Mark]);
            let c = protect_calls();
            title_memory_written(a + 16, 8);
            assert!(t.changed(a / PAGE) && u.changed(b / PAGE), "both mappings' trackers");
            assert!(read_only(a) && read_only(b), "guards stay");
            take();
            notify_written(b, 4);
            assert!(t.changed(a / PAGE) && u.changed(b / PAGE) && read_only(a) && read_only(b));
            take();
            assert_eq!(protect_calls(), c, "no call to guard them again");
            // A title write still faults.
            poke(a + 32, 3);
            assert!(t.changed(a / PAGE) && u.changed(b / PAGE) && writable(a));
            take();
        }
        title_memory_written(a + 16, 8);
        assert!(writable(a) && t.changed(a / PAGE), "off: opened");
        drop((t, u));
    }

    /// `VICTORY_PROTECT_OWN`: copy-back runs go through the runtime's own
    /// view of the pages. They land in title memory, every tracker of the
    /// pages takes them again (an armed one with its bytes from before), the
    /// guards stay with no call, and a title write still faults. Remapped,
    /// the pages have no such view; off, nothing goes that way.
    #[test]
    fn copy_back_runs_go_through_the_runtimes_own_view() {
        let (own, a) = section_views(2);
        title_memory_shown_from(a, 2 * PAGE, own);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track(a, 2 * PAGE, true).expect("views are tracked");
        t.take(a, a + 2 * PAGE);
        u.take(a, a + 2 * PAGE);
        u.arm(a, a + PAGE);
        assert!(read_only(a) && read_only(a + PAGE));
        let src = vec![7u8; 2 * PAGE];
        let runs = [(a + 100, a + 200), (a + PAGE - 4, a + PAGE + 4)];
        let from = |at: usize| src[at - a..].as_ptr();
        assert!(!write_own(&runs, from), "off: not this way");
        let _on = Narrowed::new(&[Narrow::Own]);
        let c = protect_calls();
        assert!(write_own(&runs, from));
        // SAFETY: (reads below) bytes of the title's view.
        let read = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!((read(a + 100), read(a + 199), read(a + PAGE - 4), read(a + PAGE + 3)), (7, 7, 7, 7));
        assert_eq!((read(a + 99), read(a + 200), read(a + PAGE + 4)), (0, 0, 0), "only the runs");
        assert!(read_only(a) && read_only(a + PAGE), "guards stay");
        assert!(t.changed(a / PAGE) && t.changed(a / PAGE + 1) && u.changed(a / PAGE) && u.changed(a / PAGE + 1));
        assert_eq!(u.saved(a / PAGE).map(|b| (b[100], b[150])), Some((0, 0)), "the armed tracker kept the bytes from before");
        t.taken(&[a / PAGE, a / PAGE + 1]);
        assert!(t.clean() && protect_calls() == c, "taken again with no call");
        poke(a + 300, 9);
        assert!(t.changed(a / PAGE) && writable(a), "a title write still faults");
        // Remapped: the run's own view is forgotten, whole.
        title_memory_remapped(a + PAGE, PAGE);
        assert!(!write_own(&[(a + 8, a + 16)], from));
        assert!(!write_own(&[(a + PAGE + 8, a + PAGE + 16)], from));
        drop((t, u));
    }

    /// `VICTORY_SOFT_VIEWS` with the `VICTORY_PROTECT_*` switches, each on
    /// its own pages: a soft page is guarded and opened in our books alone,
    /// with KNOWN on too (which keeps no verdict of it); a write through its
    /// section only marks it (MARK) or opens it in the books (MARK off),
    /// materializing nothing; and copy-back goes through the section's own
    /// view (OWN: xmem tells it for soft views as for real ones). No
    /// protection call or region question anywhere; remapped, the own view
    /// is forgotten.
    #[test]
    fn soft_pages_stay_in_the_books_with_the_protect_switches() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let (own, _) = section_views(1);
        // SAFETY: a standalone reservation (the soft view's placeholder),
        // freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        soft_test_view(at, PAGE);
        title_memory_shown_from(at, PAGE, own);
        let page = at / PAGE;
        let _on = Narrowed::new(&[Narrow::Known, Narrow::Mark, Narrow::Own]);
        let t = track_copy(at, PAGE, true).expect("a soft view is tracked");
        let (calls, asked) = (protect_calls(), queries());
        let take = || {
            let (copy, zero) = t.take_split(at, at + PAGE);
            assert!(zero.is_empty(), "taken as memory, not as nothing mapped: {zero:x?}");
            copy
        };
        assert_eq!(take(), [(at, at + PAGE)]);
        assert!(t.clean(), "guarded in the books");
        assert!(!guards().at(page).known.contains_key(&page), "no region verdict kept for a soft page");
        // DirectStorage's bytes land through the section, then its report.
        // SAFETY: the test's own view of its section.
        unsafe { ((own + 16) as *mut u64).write_volatile(0x1234) };
        title_memory_written(at + 16, 8);
        assert!(t.changed(page), "MARK: marked");
        assert_eq!(take(), [(at, at + PAGE)], "taken again");
        assert!(t.clean());
        {
            let _mark_off = Narrowed::new(&[Narrow::Known, Narrow::Own]);
            title_memory_written(at + 16, 8);
            assert!(t.changed(page), "MARK off: opened in the books");
            assert_eq!(take(), [(at, at + PAGE)]);
            assert!(t.clean());
        }
        // Copy-back of what shaders wrote, through the section's own view.
        let src = vec![7u8; PAGE];
        assert!(write_own(&[(at + 100, at + 200)], |a| src[a - at..].as_ptr()));
        // SAFETY: (reads below) bytes of the test's own view.
        let read = |a: usize| unsafe { (a as *const u8).read_volatile() };
        assert_eq!((read(own + 99), read(own + 100), read(own + 199), read(own + 200)), (0, 7, 7, 0));
        assert!(t.changed(page), "every tracker of the page takes it again");
        t.taken(&[page]);
        assert!(t.clean());
        assert_eq!((protect_calls(), queries()), (calls, asked), "no protection call or region question");
        assert!(!materialized_in(at, PAGE), "nothing materialized");
        // Remapped: the page's own view is forgotten, and copy-back goes the
        // caller's way again.
        title_memory_remapped(at, PAGE);
        assert!(!write_own(&[(at + 8, at + 16)], |a| src[a - at..].as_ptr()));
        soft_test_view_gone(at);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// `VICTORY_PROTECT_REST`: a page written in two presented frames in a
    /// row rests for the policy's frames, copied at every take; the take
    /// after the rest guards it, and a write in the frame after rests it
    /// again at once. A page written frames apart is guarded every time.
    #[test]
    fn pages_written_frame_after_frame_rest_for_frames() {
        let at_frame = |n: u64| FRAME.with(|f| f.set(n));
        let _policy = Resting(POLICY.replace(Policy { frames: 3, ..NO_REST }));
        let p = pool(2);
        let t = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let take = || t.take(p, p + 2 * PAGE);
        let first = [(p, p + PAGE)];
        at_frame(10);
        take();
        poke(p, 1);
        assert_eq!(take(), first);
        assert!(read_only(p), "one frame's writes: guarded again");
        at_frame(11);
        poke(p, 2);
        assert_eq!(take(), first);
        assert!(writable(p) && t.changed(p / PAGE), "the next frame's too: rests, changed");
        at_frame(13);
        poke(p, 3);
        assert_eq!(take(), first, "copied at every take");
        assert!(writable(p));
        at_frame(14);
        assert_eq!(take(), first);
        assert!(read_only(p) && t.clean(), "the rest is over: guarded");
        at_frame(15);
        poke(p, 4);
        assert_eq!(take(), first);
        assert!(writable(p), "written right after its rest: rests again");
        at_frame(30);
        poke(p + PAGE, 5);
        take();
        at_frame(32);
        poke(p + PAGE, 6);
        take();
        assert!(read_only(p + PAGE), "frames apart: guarded");
        drop(t);
        free(p);
        at_frame(0);
    }
}
