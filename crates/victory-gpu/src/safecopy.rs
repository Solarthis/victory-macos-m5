//! Reads of title memory that fail instead of faulting, in our own code.
//!
//! Title memory may be unmapped or remapped by the title's other threads
//! while we read it, so reads go through the kernel (`ReadProcessMemory`),
//! which reports a missing page instead of faulting. Under CrossOver's Wine
//! that call is a trip into the Unix side for every page: `NtReadVirtualMemory`
//! touches each page of the destination, then copies under an exception
//! frame of its own (`dlls/ntdll/unix/virtual.c`).
//!
//! [`copy`] is one `rep movsb`. A read fault in it is taken by our handler
//! ([`install`]), which sends the copy to its failing exit: the bytes before
//! the page that could not be read may have been copied, as with the kernel.
//! Faults anywhere else, and write faults (ours write only our own memory),
//! are left to the other handlers.
//!
//! Ported from readmet3xt-lab/foxhound `safecopy` (its copy, without the
//! stores into title memory), for `VICTORY_SYNC_IN_PLACE`
//! (`crate::descriptor::sync_heaps`).

use std::sync::OnceLock;

std::arch::global_asm!(
    ".globl victory_safe_copy",
    ".globl victory_safe_copy_at",
    ".globl victory_safe_copy_after",
    ".globl victory_safe_copy_failed",
    // rcx destination, rdx source, r8 bytes; eax: whether all were copied.
    // A leaf that leaves the stack alone (the two registers it must give
    // back are kept in volatile ones), so a stack walk through it works.
    "victory_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "victory_safe_copy_at:",
    "rep movsb",
    "victory_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
);

unsafe extern "system" {
    fn victory_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn victory_safe_copy_at();
    fn victory_safe_copy_after();
    fn victory_safe_copy_failed();
}

/// Copies faulted out of since the start (diagnostics).
static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The copies [`copy`] gave up on since the start: a page of the source
/// could not be read.
#[cfg(test)]
pub(crate) fn failed() -> u64 {
    FAILED.load(std::sync::atomic::Ordering::Relaxed)
}

/// For the handler: where a fault at instruction `at` goes on, if it is
/// [`copy`]'s.
fn failing_exit(at: usize) -> Option<usize> {
    let (from, to) = (victory_safe_copy_at as *const () as usize, victory_safe_copy_after as *const () as usize);
    (from..to).contains(&at).then_some(victory_safe_copy_failed as *const () as usize)
}

/// Registers the handler that sends read faults of [`copy`] to its failing
/// exit, once: true when it is in place.
pub(crate) fn install() -> bool {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS, STATUS_GUARD_PAGE_VIOLATION};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_read(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let (r, context) = unsafe { (&*(*info).ExceptionRecord, (*info).ContextRecord) };
        const READ: usize = 0;
        let read_fault = (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && r.ExceptionInformation[0] == READ)
            // A guard page fails the kernel's read too (its guard is gone).
            || r.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION;
        let Some(exit) = read_fault.then(|| failing_exit(r.ExceptionAddress as usize)).flatten() else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the context the system passes, to go on from.
        unsafe { (*context).Rip = exit as u64 };
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ON: OnceLock<bool> = OnceLock::new();
    // SAFETY: the handler only looks at its own code's faults.
    *ON.get_or_init(|| unsafe { !AddVectoredExceptionHandler(1, Some(on_read)).is_null() })
}

/// Copies `len` bytes from `src` (title memory) to `dst` (ours). False if a
/// page of the source cannot be read; then some of the bytes may have been
/// copied.
///
/// # Safety
/// `dst` is `len` bytes of ours that can be written and that no Rust
/// reference covers meanwhile; [`install`] returned true.
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: a read fault leaves through the failing exit (`install`); the
    // rest is the caller's.
    len == 0 || unsafe { victory_safe_copy(dst, src, len) != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };

    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Pages {
            // SAFETY: plain allocation.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            Pages(at.cast(), len)
        }
        fn fill(&self) {
            for i in 0..self.1 {
                // SAFETY: inside the allocation.
                unsafe { self.0.add(i).write((i * 31 + 7) as u8) };
            }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    /// Every length and alignment comes out as the source, and nothing
    /// beside it is written.
    #[test]
    fn copies_every_length_and_alignment() {
        assert!(install());
        let a = Pages::new(1 << 16);
        a.fill();
        let mut b = vec![0u8; 1 << 16];
        for len in [0usize, 1, 3, 4, 8, 31, 64, 255, 4095, 4096, 4097, 60_000] {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                b.fill(0xEE);
                // SAFETY: inside the allocation and the vector.
                unsafe {
                    assert!(copy(b.as_mut_ptr().add(da), a.0.add(sa), len));
                    let from = std::slice::from_raw_parts(a.0, a.1);
                    assert_eq!(b[da..da + len], from[sa..sa + len]);
                }
                assert!(b[..da].iter().chain(&b[da + len..]).all(|&x| x == 0xEE));
            }
        }
    }

    /// A source page that is not there, or not readable, fails the copy
    /// (the pages before it copied); read-only pages are read.
    #[test]
    fn a_page_that_cannot_be_read_fails_the_copy() {
        assert!(install());
        let pages = Pages::new(3 << 12);
        pages.fill();
        let mut out = vec![0u8; 3 << 12];
        let before = failed();
        // SAFETY: our own pages.
        unsafe {
            VirtualProtect(pages.0.cast(), 4096, PAGE_READONLY, &mut 0);
            assert!(copy(out.as_mut_ptr(), pages.0, 3 << 12), "read-only pages read");
            VirtualFree(pages.0.add(4096).cast(), 4096, MEM_DECOMMIT);
            assert!(!copy(out.as_mut_ptr(), pages.0, 3 << 12), "a page not there fails");
            assert_eq!(out[..4096], std::slice::from_raw_parts(pages.0, 4096)[..]);
            assert!(copy(out.as_mut_ptr(), pages.0.add(8192), 4096), "the page after it reads");
            VirtualProtect(pages.0.add(8192).cast(), 4096, PAGE_NOACCESS, &mut 0);
            assert!(!copy(out.as_mut_ptr(), pages.0.add(8192), 16), "no access fails");
        }
        assert!(failed() - before >= 2, "both failures counted");
    }
}
