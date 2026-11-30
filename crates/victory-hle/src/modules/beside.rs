//! Reads into title memory land beside first (JoshuuDev, victory-amd
//! `10ea38e`): the bytes go into a buffer of ours, and are copied into the
//! title's memory from user mode.
//!
//! A read straight into title memory is the kernel's write, and the kernel
//! does not fault into the GPU side's guard (`victory_gpu::watch`): a block
//! guarded while it reads fails the read (`ERROR_INVALID_USER_BUFFER`), and
//! under Wine on Rosetta a kernel write into a guarded block can stop the
//! process for good (#50). On the AMD fork two runs of two stopped seconds
//! after the world's first frame on the first such failed request; with the
//! fix a run went 5.5 minutes. Here the blocks are also held open for the
//! copy ([`victory_gpu::kernel_will_write`]), and for the copy alone: the
//! read from disk (milliseconds to seconds while streaming) runs with them
//! guarded as usual, so copies of the memory stay exact meanwhile.
//!
//! `VICTORY_READ_BESIDE=0` reads in place as before, `1` reads beside even
//! with fault tracking off; unset, reads land beside while the GPU side
//! guards title memory (`victory_gpu::fault_tracking`), the only time a
//! guard can stand in the kernel's way.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The most a read lands beside at once: a buffer this size per reading
/// thread, whatever the request's size.
pub(crate) const CHUNK: usize = 1 << 20;

/// The host's page: protection (Wine's write watch, the guards) changes per
/// page of this size or a multiple of it.
const HOST_PAGE: usize = 4 << 10;

/// Whether reads into title memory land beside first.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_READ_BESIDE").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        // Tests take the path the guards need (they run with the GPU
        // crate's default, which is off under Rosetta).
        _ => cfg!(test) || victory_gpu::fault_tracking(),
    })
}

/// Since the start: chunks copied in, their bytes, and the nanoseconds the
/// copies took (blocks opened, bytes copied, blocks marked).
static COPIED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Chunks, bytes and nanoseconds copied in since the start.
pub(crate) fn copied() -> (u64, u64, u64) {
    (COPIED[0].load(Relaxed), COPIED[1].load(Relaxed), COPIED[2].load(Relaxed))
}

/// Copies `bytes` into title memory at `at` from user mode, its guarded
/// blocks held open and marked changed around the copy (a block guarded
/// anyway faults into the guard like the title's own writes).
///
/// Each host page is entered by a single byte store first: a page Wine
/// still watches (written for the first time) faults on that store, which
/// Rosetta resumes, and the bulk copy into it runs without a fault. A wide
/// store sequence that faults part way, as a copy into a watched page can,
/// is one Rosetta cannot resume.
///
/// # Safety
/// `[at, at + bytes.len())` is title memory the caller may write: a
/// request's destination, which nothing else writes until it completes.
pub(crate) unsafe fn copy_in(at: usize, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let writing = victory_gpu::kernel_will_write(at, bytes.len());
    let end = at + bytes.len();
    let mut from = at;
    while from < end {
        let to = ((from / HOST_PAGE + 1) * HOST_PAGE).min(end);
        let src = &bytes[from - at..to - at];
        // SAFETY: the caller's range, one host page of it at a time.
        unsafe {
            let dst = from as *mut u8;
            dst.write_volatile(src[0]);
            std::ptr::copy_nonoverlapping(src.as_ptr().add(1), dst.add(1), src.len() - 1);
        }
        from = to;
    }
    drop(writing);
    COPIED[0].fetch_add(1, Relaxed);
    COPIED[1].fetch_add(bytes.len() as u64, Relaxed);
    COPIED[2].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 13 + i / 4093) as u8).collect()
    }

    #[test]
    fn copies_land_exactly_across_pages() {
        let mut out = vec![0x5au8; 5 * HOST_PAGE + 64];
        // Starts and ends inside pages; one byte; a page boundary exactly.
        for (offset, len) in [(17, 3 * HOST_PAGE + 5), (HOST_PAGE - 1, 2), (HOST_PAGE, HOST_PAGE), (3, 1), (0, 0)] {
            out.iter_mut().for_each(|b| *b = 0x5a);
            let bytes = pattern(len);
            // SAFETY: inside `out`.
            unsafe { copy_in(out.as_mut_ptr() as usize + offset, &bytes) };
            assert_eq!(&out[offset..offset + len], &bytes[..], "{offset}+{len}");
            assert!(out[..offset].iter().chain(&out[offset + len..]).all(|&b| b == 0x5a), "{offset}+{len}");
        }
    }

    /// Pages Wine watches by protection (macOS) fault on their first write:
    /// the copy goes through, and the watch sees every page it wrote.
    #[test]
    fn copies_into_watched_memory_are_seen_by_the_watch() {
        let len = 8 * HOST_PAGE;
        // SAFETY: a fresh allocation of ours, freed below.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        let bytes = pattern(5 * HOST_PAGE + 100);
        let at = base + HOST_PAGE + 7;
        // SAFETY: inside the allocation.
        unsafe { copy_in(at, &bytes) };
        // SAFETY: inside the allocation.
        let landed = unsafe { std::slice::from_raw_parts(at as *const u8, bytes.len()) };
        assert_eq!(landed, &bytes[..]);
        let (mut found, mut count, mut granularity) = ([0usize; 16], 16usize, 0u32);
        // SAFETY: room for `count` addresses.
        let asked = unsafe {
            GetWriteWatch(0, base as *const _, len, found.as_mut_ptr().cast(), &mut count, &mut granularity)
        };
        assert_eq!(asked, 0);
        let g = granularity as usize;
        let written: Vec<usize> = found[..count].iter().map(|&p| (p - base) / g).collect();
        let expected: Vec<usize> = ((at - base) / g..=(at + bytes.len() - 1 - base) / g).collect();
        assert_eq!(written, expected, "granularity {g}");
        // SAFETY: our own allocation.
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    }
}
