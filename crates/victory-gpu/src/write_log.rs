//! The last host writes into title memory, for crash dumps.
//!
//! Every write of ours into title memory (shadow write-backs, texture read
//! backs, host copies, DirectStorage and file reads) announces itself to
//! [`crate::watch::writing`] first, which records it here: where, how much,
//! when and from which line. The title's minidump carries the ring
//! (`victory_hle::modules::dbghelp`), so a corrupted object in it can be
//! checked against what we wrote there. A slot is written field by field,
//! so one being overwritten while it is read can come out mixed.

use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Instant;

/// Writes kept.
const SLOTS: usize = 1 << 16;

struct Slot {
    at: AtomicU64,
    len: AtomicU64,
    micros: AtomicU64,
    site: AtomicUsize,
}

static RING: [Slot; SLOTS] = [const {
    Slot {
        at: AtomicU64::new(0),
        len: AtomicU64::new(0),
        micros: AtomicU64::new(0),
        site: AtomicUsize::new(0),
    }
}; SLOTS];
static NEXT: AtomicUsize = AtomicUsize::new(0);

/// The granule of [`pages`]: 64 KiB title pages.
pub const PAGE: u64 = 1 << 16;

/// Our writes into one title page over the whole run: the ring keeps only
/// the last minute or so (DirectStorage's page reports fill it), while a
/// corrupted object may have been written long before the crash.
#[derive(Debug, Clone, Copy)]
pub struct Page {
    /// Microseconds of the first and the last write.
    pub first: u64,
    pub last: u64,
    pub count: u64,
    /// The line of the last write.
    pub site: &'static Location<'static>,
}

static PAGES: LazyLock<Mutex<HashMap<u64, Page>>> = LazyLock::new(Mutex::default);

/// Microseconds since the first write (or the first question).
pub fn micros() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Records our write of `[at, at + len)`, made from the caller's caller.
#[track_caller]
pub(crate) fn record(at: usize, len: usize) {
    let site: &'static Location<'static> = Location::caller();
    let slot = &RING[NEXT.fetch_add(1, Relaxed) % SLOTS];
    slot.at.store(at as u64, Relaxed);
    slot.len.store(len as u64, Relaxed);
    slot.micros.store(micros(), Relaxed);
    slot.site.store(std::ptr::from_ref(site) as usize, Relaxed);
    let now = slot.micros.load(Relaxed);
    let (first, last) = (at as u64 / PAGE, (at as u64).saturating_add(len.max(1) as u64 - 1) / PAGE);
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    for page in first..=last {
        pages
            .entry(page)
            .and_modify(|p| {
                p.last = now;
                p.count += 1;
                p.site = site;
            })
            .or_insert(Page { first: now, last: now, count: 1, site });
    }
}

/// Runs of title pages we wrote over the run, by address: `(first page
/// address, end address, summary)`, adjacent pages whose last write came
/// from the same line merged (first and last times widened, counts added).
pub fn pages() -> Vec<(u64, u64, Page)> {
    let mut all: Vec<(u64, Page)> = PAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&k, &v)| (k, v))
        .collect();
    all.sort_unstable_by_key(|&(k, _)| k);
    let mut runs: Vec<(u64, u64, Page)> = Vec::new();
    for (k, p) in all {
        // The last page of the address space ends at its top (a write that
        // runs past the end is recorded up to there).
        let (from, to) = (k * PAGE, (k * PAGE).saturating_add(PAGE));
        match runs.last_mut() {
            Some((_, end, r)) if *end == from && std::ptr::eq(r.site, p.site) => {
                *end = to;
                r.first = r.first.min(p.first);
                r.last = r.last.max(p.last);
                r.count += p.count;
            }
            _ => runs.push((from, to, p)),
        }
    }
    runs
}

/// One recorded write.
#[derive(Debug, Clone, Copy)]
pub struct Write {
    pub at: u64,
    pub len: u64,
    pub micros: u64,
    pub site: &'static Location<'static>,
}

/// The writes still in the ring, oldest first.
pub fn recent() -> Vec<Write> {
    let mut out: Vec<Write> = RING
        .iter()
        .filter_map(|s| {
            let site = s.site.load(Relaxed);
            // SAFETY: only `record` stores a site: a `&'static Location`.
            let site = unsafe { (site as *const Location<'static>).as_ref() }?;
            Some(Write {
                at: s.at.load(Relaxed),
                len: s.len.load(Relaxed),
                micros: s.micros.load(Relaxed),
                site,
            })
        })
        .collect();
    out.sort_by_key(|w| w.micros);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn writes_are_kept_with_their_site() {
        let line = line!() + 1;
        super::record(0x1234_5000, 0x40);
        let found = super::recent()
            .into_iter()
            .find(|w| w.at == 0x1234_5000)
            .unwrap();
        assert_eq!((found.len, found.site.line()), (0x40, line));
        assert!(found.site.file().ends_with("write_log.rs"));
    }

    #[test]
    fn pages_keep_every_write_merged_by_site() {
        let base = 0x7654_0000_0000u64;
        let line = line!() + 1;
        let record = |at: u64, len: usize| super::record(at as usize, len);
        record(base + 0x10, 0x20);
        record(base + super::PAGE - 8, 16);
        record(base + 3 * super::PAGE, 1);
        let runs: Vec<_> = super::pages().into_iter().filter(|r| r.0 >= base && r.0 < base + 0x10_0000).collect();
        assert_eq!(runs.len(), 2, "{runs:?}");
        assert_eq!((runs[0].0, runs[0].1, runs[0].2.count), (base, base + 2 * super::PAGE, 3));
        assert_eq!((runs[1].0, runs[1].2.count), (base + 3 * super::PAGE, 1));
        assert_eq!(runs[0].2.site.line(), line);
    }
}
