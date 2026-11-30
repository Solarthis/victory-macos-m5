//! Keeping memory the runtime reads every frame in RAM
//! (`VICTORY_WORKING_SET_CAP_MB`).
//!
//! macOS has no per-process working-set ceiling (Wine's
//! `SetProcessWorkingSetSize` does nothing): under memory pressure the kernel
//! compresses, then swaps, whatever anonymous pages it finds least recently
//! used, and every later touch of one is a decompression fault. A late-scene
//! boot (pl-1, 2026-11-27) ran 73k-373k compressions and as many
//! decompressions per 5 s with 5.2-5.8 GiB of compressor memory. The only
//! residency guarantee there is wiring: Wine's `VirtualLock` is `mlock(2)`
//! (`NtLockVirtualMemory`), bounded by `vm.user_wire_limit`, not by a
//! working-set quota as on Windows.
//!
//! `VICTORY_WORKING_SET_CAP_MB=N` wires up to N MB of the ranges marked hot
//! ([`hot`]), first marked first: every shader-visible descriptor heap's
//! memory (the title writes descriptors there and the heap sync reads them
//! back each frame) and each host view heap's per-slot `ready` table (read
//! by every title thread binding a view). Ranges past the cap stay pageable.
//! `VICTORY_WORKING_SET_WIRE` switches it: on by default once a cap is set,
//! `0` off, `abK` wired from draw-cost A/B stage K on and let go below it
//! (one boot measures both). Without a cap nothing is kept or called.
//!
//! Wired pages count as wired memory, as the GPU's own allocations do: keep
//! the cap small (the hot ranges of Grand Theft Auto VI are ~50 MB).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The cap in bytes: `VICTORY_WORKING_SET_CAP_MB` (0 or unset: off).
fn cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| parse_cap(std::env::var("VICTORY_WORKING_SET_CAP_MB").ok().as_deref()))
}

fn parse_cap(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(0, |mb| mb.saturating_mul(1 << 20))
}

/// `VICTORY_WORKING_SET_WIRE`: on unless `0` once a cap is set; `abK` from
/// A/B stage K.
#[cfg(windows)]
fn switch() -> crate::drawcost::Experiment {
    static ON: std::sync::OnceLock<crate::drawcost::Experiment> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::drawcost::Experiment::parse(
            std::env::var("VICTORY_WORKING_SET_WIRE").ok().as_deref(),
            true,
        )
    })
}

/// One range marked hot.
#[derive(Debug, Clone, PartialEq)]
struct Range {
    len: u64,
    what: &'static str,
    wired: bool,
}

/// The ranges marked hot, by start; which are wired now.
#[derive(Debug, Default)]
struct Book {
    ranges: BTreeMap<u64, Range>,
    /// Marking order, so the cap keeps what was marked first.
    order: Vec<u64>,
    wired_bytes: u64,
    /// Whether the switch was on at the last [`frame`].
    applied: bool,
}

impl Book {
    /// Marks `[start, start + len)` hot; replaces a range at the same start.
    /// Returns the range a replaced one leaves to let go of, if it was wired.
    fn mark(&mut self, start: u64, len: u64, what: &'static str) -> Option<(u64, u64)> {
        let old = self.forget(start);
        self.ranges.insert(
            start,
            Range {
                len,
                what,
                wired: false,
            },
        );
        self.order.push(start);
        old
    }

    /// Forgets the range at `start`: what to let go of if it was wired.
    fn forget(&mut self, start: u64) -> Option<(u64, u64)> {
        let old = self.ranges.remove(&start)?;
        self.order.retain(|&s| s != start);
        old.wired.then(|| {
            self.wired_bytes -= old.len;
            (start, old.len)
        })
    }

    /// The unwired ranges that fit under `cap`, in marking order, taken as
    /// wired (the caller wires them and gives back those that failed).
    fn take_to_wire(&mut self, cap: u64) -> Vec<(u64, u64)> {
        let mut take = Vec::new();
        for &start in &self.order {
            let Some(r) = self.ranges.get_mut(&start) else {
                continue;
            };
            if r.wired || self.wired_bytes + r.len > cap {
                continue;
            }
            r.wired = true;
            self.wired_bytes += r.len;
            take.push((start, r.len));
        }
        take
    }

    /// A range [`take_to_wire`](Self::take_to_wire) gave out that could not
    /// be wired.
    fn failed(&mut self, start: u64) {
        if let Some(r) = self.ranges.get_mut(&start).filter(|r| r.wired) {
            r.wired = false;
            self.wired_bytes -= r.len;
        }
    }

    /// Every wired range, taken as let go.
    fn take_wired(&mut self) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for (&start, r) in &mut self.ranges {
            if r.wired {
                r.wired = false;
                out.push((start, r.len));
            }
        }
        self.wired_bytes = 0;
        out
    }
}

static BOOK: Mutex<Book> = Mutex::new(Book {
    ranges: BTreeMap::new(),
    order: Vec::new(),
    wired_bytes: 0,
    applied: false,
});

/// Wire calls that failed (diagnostics).
static FAILED: AtomicU64 = AtomicU64::new(0);

fn book() -> std::sync::MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Marks `[start, start + len)` as read every frame; wired now if the
/// switch is on and the cap has room.
pub(crate) fn hot(start: u64, len: u64, what: &'static str) {
    let cap = cap();
    if cap == 0 || len == 0 || start == 0 {
        return;
    }
    let mut book = book();
    if let Some((s, l)) = book.mark(start, len, what) {
        unlock(s, l);
    }
    if book.applied {
        wire_fitting(&mut book, cap);
    }
}

/// Forgets the range marked at `start` (its memory is going), letting go of
/// its pages if they were wired.
pub(crate) fn cold(start: u64) {
    if cap() == 0 {
        return;
    }
    let mut book = book();
    if let Some((s, l)) = book.forget(start) {
        unlock(s, l);
    }
}

/// Once a presented frame: wires or lets go as the switch's A/B stage asks.
#[cfg(windows)]
pub(crate) fn frame() {
    let cap = cap();
    if cap == 0 {
        return;
    }
    let want = switch().on();
    let mut book = book();
    if want == book.applied {
        return;
    }
    book.applied = want;
    if want {
        let started = std::time::Instant::now();
        let n = wire_fitting(&mut book, cap);
        tracing::debug!(
            ranges = n,
            mb = book.wired_bytes >> 20,
            us = started.elapsed().as_micros() as u64,
            "working set: hot ranges wired"
        );
    } else {
        for (s, l) in book.take_wired() {
            unlock(s, l);
        }
        tracing::debug!("working set: hot ranges let go");
    }
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        let kinds: Vec<String> = book
            .ranges
            .iter()
            .map(|(s, r)| {
                format!(
                    "{}@{s:#x}+{:#x}{}",
                    r.what,
                    r.len,
                    if r.wired { "" } else { " (not wired)" }
                )
            })
            .collect();
        tracing::info!(
            cap_mb = cap >> 20,
            wired_mb = book.wired_bytes >> 20,
            failed = FAILED.load(Relaxed),
            "working set: wiring hot ranges (VICTORY_WORKING_SET_CAP_MB): {}",
            kinds.join(", ")
        );
    });
}

/// What is wired now, what the cap is, ranges marked and wire calls failed,
/// in bytes and counts; `None` without a cap.
pub(crate) fn summary() -> Option<[u64; 4]> {
    let cap = cap();
    (cap != 0).then(|| {
        let book = book();
        [
            book.wired_bytes,
            cap,
            book.ranges.len() as u64,
            FAILED.load(Relaxed),
        ]
    })
}

/// Wires the unwired ranges that fit; returns how many it wired.
fn wire_fitting(book: &mut Book, cap: u64) -> usize {
    let mut n = 0;
    for (s, l) in book.take_to_wire(cap) {
        if lock(s, l) {
            n += 1;
        } else {
            book.failed(s);
            if FAILED.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(
                    start = s,
                    len = l,
                    "working set: a hot range could not be wired"
                );
            }
        }
    }
    n
}

#[cfg(windows)]
fn lock(start: u64, len: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    // Some Wine builds report success even for an unmapped address.
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let mut cursor = start;
    while cursor < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery writes to the local structure and does not read cursor.
        let size = unsafe {
            VirtualQuery(
                cursor as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if size == 0 || info.State != MEM_COMMIT {
            return false;
        }
        cursor = info.BaseAddress as u64 + info.RegionSize as u64;
    }
    // SAFETY: a range of this process's own memory; the call only wires it.
    unsafe { windows_sys::Win32::System::Memory::VirtualLock(start as *const _, len as usize) != 0 }
}

#[cfg(windows)]
fn unlock(start: u64, len: u64) {
    // SAFETY: as above. Fails harmlessly where the memory went meanwhile.
    unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(start as *const _, len as usize) };
}

#[cfg(not(windows))]
fn lock(_: u64, _: u64) -> bool {
    true
}

#[cfg(not(windows))]
fn unlock(_: u64, _: u64) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_is_read_in_megabytes_and_off_without_one() {
        assert_eq!(parse_cap(None), 0);
        assert_eq!(parse_cap(Some("")), 0);
        assert_eq!(parse_cap(Some("x")), 0);
        assert_eq!(parse_cap(Some("0")), 0);
        assert_eq!(parse_cap(Some(" 64 ")), 64 << 20);
    }

    /// The cap keeps what was marked first; a range that does not fit is
    /// skipped, not split, and a smaller one after it still fits.
    #[test]
    fn the_cap_wires_in_marking_order_and_skips_what_does_not_fit() {
        let mut b = Book::default();
        b.mark(0x30_000, 40, "a");
        b.mark(0x10_000, 50, "b");
        b.mark(0x20_000, 10, "c");
        assert_eq!(b.take_to_wire(55), [(0x30_000, 40), (0x20_000, 10)]);
        assert_eq!(b.wired_bytes, 50);
        // Nothing more fits; a second pass takes nothing.
        assert!(b.take_to_wire(55).is_empty());
        // A failed wire gives its bytes back.
        b.failed(0x20_000);
        assert_eq!(b.wired_bytes, 40);
        // Forgetting a wired range lets it go and frees room.
        assert_eq!(b.forget(0x30_000), Some((0x30_000, 40)));
        assert_eq!(b.wired_bytes, 0);
        assert_eq!(b.take_to_wire(55), [(0x10_000, 50)]);
        // Forgetting an unwired one has nothing to let go.
        assert_eq!(b.forget(0x20_000), None);
        assert_eq!(b.take_wired(), [(0x10_000, 50)]);
        assert_eq!(b.wired_bytes, 0);
        assert!(b.ranges.values().all(|r| !r.wired));
    }

    /// Marking a start again replaces its range (a heap made where one was
    /// released) and lets the old one go if it was wired.
    #[test]
    fn marking_a_start_again_replaces_it() {
        let mut b = Book::default();
        b.mark(0x1000, 8, "a");
        assert_eq!(b.take_to_wire(100), [(0x1000, 8)]);
        assert_eq!(b.mark(0x1000, 16, "b"), Some((0x1000, 8)));
        assert_eq!(b.wired_bytes, 0);
        assert_eq!(b.order, [0x1000]);
        assert_eq!(b.take_to_wire(100), [(0x1000, 16)]);
    }

    /// Under Wine `VirtualLock` is `mlock`: a committed block wires and
    /// lets go, through the book as `hot` and `frame` use it. (Failure is
    /// not tested here: macOS wires Wine's reserved low pages too, so no
    /// address this process can name reliably fails; the book's own tests
    /// cover giving a failed range back.)
    #[cfg(windows)]
    #[test]
    fn virtual_lock_wires_committed_memory() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 4usize << 20;
        // SAFETY: a fresh allocation of our own.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        assert!(!p.is_null());
        // SAFETY: inside the block.
        unsafe { p.cast::<u8>().write_bytes(0x5a, len) };
        assert!(
            lock(p as u64, len as u64),
            "VirtualLock of committed memory"
        );
        unlock(p as u64, len as u64);
        let mut b = Book::default();
        b.mark(p as u64, len as u64, "block");
        let mut wired = 0;
        for (s, l) in b.take_to_wire(16 << 20) {
            if lock(s, l) {
                wired += 1;
            } else {
                b.failed(s);
            }
        }
        assert_eq!(wired, 1, "the block wires");
        assert_eq!(b.wired_bytes, len as u64);
        for (s, l) in b.take_wired() {
            unlock(s, l);
        }
        // SAFETY: our block, released whole.
        unsafe { VirtualFree(p, 0, MEM_RELEASE) };
    }
}
