//! dbghelp.dll: the host's `MiniDumpWriteDump`, with title memory added.
//!
//! The title's crash handler writes its minidump through the host's dbghelp
//! (loaded by name). Wine's writes the thread stacks and nothing of the
//! heaps: `MiniDumpWithDataSegs` is not implemented there, nor indirectly
//! referenced memory. The stab13 dumps (11-26) showed a GC object whose
//! header was zero or two floats, and an exhausted handle pool, with
//! neither the object, the pool nor the title's globals in them. So the
//! dump gets one user stream more, [`STREAM`], of memory read page by page
//! (pages that do not read are left out), up to [`BUDGET`], in this order:
//!
//! 1. the 16 KiB blocks before, at and after each register of the faulting
//!    thread (the title's GC heap is made of 16 KiB blocks);
//! 2. the writable sections of the title's main image (its globals);
//! 3. 128 KiB from each pointer within 256 bytes of a register (a pool's
//!    arrays, an object's fields);
//! 4. 512 bytes around each pointer in the top 16 KiB of the stack.
//!
//! The stream is [`MAGIC`], then runs of `base: u64`, `len: u64` and `len`
//! bytes, all little-endian. A second stream, [`WRITES`], lists our own
//! last writes into title memory (`victory_gpu::write_log`), one per line:
//! address, length and microseconds in hex, then the line that wrote; its
//! first line gives the time of the dump. A third, [`PAGES`], sums up our
//! writes over the whole run by 64 KiB title page (the ring holds about a
//! minute): runs of pages whose last write came from one line, as `from to
//! first last count` in hex and the line. `VICTORY_DUMP_MEMORY=0` leaves the
//! dump as the host writes it.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeSet;
use std::ffi::c_void;

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Diagnostics::Debug::{
    MINIDUMP_EXCEPTION_INFORMATION, MINIDUMP_USER_STREAM, MINIDUMP_USER_STREAM_INFORMATION,
    ReadProcessMemory,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId};

use crate::{HleModule, hle_export};

/// The stream's type: above the reserved range, so readers that do not
/// know it skip it.
pub const STREAM: u32 = 0x5643_4d01;
/// The first bytes of the stream.
pub const MAGIC: &[u8; 16] = b"VICTORY-MEMORY\0\x01";
/// The type of the stream of our writes.
pub const WRITES: u32 = 0x5643_4d02;
/// The type of the stream of the pages we wrote over the run.
pub const PAGES: u32 = 0x5643_4d03;
/// Bytes of memory the stream holds at most.
pub const BUDGET: usize = 160 << 20;
const PAGE: u64 = 0x1000;
/// The title's GC block.
const BLOCK: u64 = 0x4000;

type Write = unsafe extern "system" fn(
    HANDLE,
    u32,
    HANDLE,
    u32,
    *const MINIDUMP_EXCEPTION_INFORMATION,
    *const MINIDUMP_USER_STREAM_INFORMATION,
    *const c_void,
) -> i32;

pub extern "system" fn MiniDumpWriteDump(
    process: HANDLE,
    pid: u32,
    file: HANDLE,
    kind: u32,
    exception: *const MINIDUMP_EXCEPTION_INFORMATION,
    user: *const MINIDUMP_USER_STREAM_INFORMATION,
    callback: *const c_void,
) -> i32 {
    let Some(write) = host_write() else {
        tracing::error!("minidump: the host's dbghelp has no MiniDumpWriteDump");
        return 0;
    };
    // SAFETY: always callable.
    let ours = pid == unsafe { GetCurrentProcessId() };
    let memory = if ours && enabled() {
        collect(exception)
    } else {
        Vec::new()
    };
    if memory.len() <= MAGIC.len() {
        // SAFETY: the title's arguments, passed on as they came.
        return unsafe { write(process, pid, file, kind, exception, user, callback) };
    }
    // The title's own streams first, then ours.
    let mut streams: Vec<MINIDUMP_USER_STREAM> = Vec::new();
    // SAFETY: the title's stream information, null or valid for the call.
    if let Some(user) = unsafe { user.as_ref() }
        && !user.UserStreamArray.is_null()
    {
        // SAFETY: the title's array of UserStreamCount streams.
        let theirs = unsafe {
            std::slice::from_raw_parts(user.UserStreamArray, user.UserStreamCount as usize)
        };
        streams.extend_from_slice(theirs);
    }
    streams.push(MINIDUMP_USER_STREAM {
        Type: STREAM,
        BufferSize: memory.len() as u32,
        Buffer: memory.as_ptr().cast_mut().cast(),
    });
    let writes = writes();
    streams.push(MINIDUMP_USER_STREAM {
        Type: WRITES,
        BufferSize: writes.len() as u32,
        Buffer: writes.as_ptr().cast_mut().cast(),
    });
    let pages = pages();
    streams.push(MINIDUMP_USER_STREAM {
        Type: PAGES,
        BufferSize: pages.len() as u32,
        Buffer: pages.as_ptr().cast_mut().cast(),
    });
    let info = MINIDUMP_USER_STREAM_INFORMATION {
        UserStreamCount: streams.len() as u32,
        UserStreamArray: streams.as_mut_ptr(),
    };
    tracing::info!(
        bytes = memory.len(),
        stream = format_args!("{STREAM:#x}"),
        "minidump: title memory added"
    );
    // SAFETY: the title's arguments, with stream information that lives
    // until the call returns.
    unsafe { write(process, pid, file, kind, exception, &info, callback) }
}

/// The [`PAGES`] stream.
fn pages() -> String {
    use std::fmt::Write as _;
    let mut text = format!("VICTORY-PAGES now {:x}\n", victory_gpu::write_log::micros());
    for (from, to, p) in victory_gpu::write_log::pages() {
        let _ = writeln!(
            text,
            "{from:x} {to:x} {:x} {:x} {:x} {}:{}",
            p.first,
            p.last,
            p.count,
            p.site.file(),
            p.site.line()
        );
    }
    text
}

/// The [`WRITES`] stream.
fn writes() -> String {
    use std::fmt::Write as _;
    let mut text = format!(
        "VICTORY-WRITES now {:x}\n",
        victory_gpu::write_log::micros()
    );
    for w in victory_gpu::write_log::recent() {
        let _ = writeln!(
            text,
            "{:x} {:x} {:x} {}:{}",
            w.at,
            w.len,
            w.micros,
            w.site.file(),
            w.site.line()
        );
    }
    text
}

fn enabled() -> bool {
    std::env::var("VICTORY_DUMP_MEMORY").as_deref() != Ok("0")
}

/// The host's own function, from the dbghelp the title loaded (a native
/// one next to the executable, when there is one) or else System32's.
fn host_write() -> Option<Write> {
    // SAFETY: NUL-terminated names.
    let module = unsafe { GetModuleHandleA(c"dbghelp.dll".as_ptr().cast()) };
    let address = if module.is_null() {
        crate::host::function("dbghelp.dll", "MiniDumpWriteDump")?
    } else {
        // SAFETY: a loaded module, a NUL-terminated name.
        unsafe { GetProcAddress(module, c"MiniDumpWriteDump".as_ptr().cast()) }? as usize
    };
    // SAFETY: dbghelp exports it with this signature.
    Some(unsafe { std::mem::transmute::<usize, Write>(address) })
}

/// Whether `p` may point into user memory.
fn plausible(p: u64) -> bool {
    (0x1_0000..0x8000_0000_0000).contains(&p)
}

/// `buf.len()` bytes at `at`, if all of them read.
fn read(at: u64, buf: &mut [u8]) -> bool {
    let mut n = 0;
    // SAFETY: our own process; a fault reading is a failed call.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const c_void,
            buf.as_mut_ptr().cast(),
            buf.len(),
            &mut n,
        )
    };
    ok != 0 && n == buf.len()
}

/// Up to `n` qwords from `at`, as far as whole pages read.
fn qwords(at: u64, n: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let mut page = [0u8; PAGE as usize];
    let mut p = at & !(PAGE - 1);
    while out.len() < n {
        if !read(p, &mut page) {
            break;
        }
        let from = if p < at { (at - p) as usize } else { 0 };
        for q in page[from..].as_chunks::<8>().0 {
            if out.len() == n {
                break;
            }
            out.push(u64::from_le_bytes(*q));
        }
        p += PAGE;
    }
    out
}

/// The faulting thread's 16 general registers (rax, rcx, rdx, rbx, rsp,
/// rbp, rsi, rdi, r8-r15), from the exception the title passes.
fn registers(exception: *const MINIDUMP_EXCEPTION_INFORMATION) -> Vec<u64> {
    // SAFETY: the title's exception information, null or valid.
    let Some(e) = (unsafe { exception.as_ref() }) else {
        return Vec::new();
    };
    // EXCEPTION_POINTERS: the record, then the context.
    let pointers = qwords(e.ExceptionPointers as u64, 2);
    match pointers.get(1) {
        // CONTEXT: Rax at 0x78, then the rest in order to R15.
        Some(&context) if plausible(context) => qwords(context + 0x78, 16),
        _ => Vec::new(),
    }
}

/// The writable sections of the image mapped at `base`, as address ranges.
fn writable_sections(base: u64) -> Vec<(u64, u64)> {
    let mut header = [0u8; PAGE as usize];
    if !read(base, &mut header) {
        return Vec::new();
    }
    let word = |at: usize| {
        header
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let half = |at: usize| {
        header
            .get(at..at + 2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(pe) = word(0x3c).map(|w| w as usize) else {
        return Vec::new();
    };
    let (Some(count), Some(optional)) = (half(pe + 6), half(pe + 20)) else {
        return Vec::new();
    };
    let table = pe + 24 + optional as usize;
    (0..count as usize)
        .filter_map(|i| {
            let s = table + 40 * i;
            let (size, rva, flags) = (word(s + 8)?, word(s + 12)?, word(s + 36)?);
            // IMAGE_SCN_MEM_WRITE
            (flags & 0x8000_0000 != 0).then(|| {
                let start = base + u64::from(rva);
                (start, start + u64::from(size).next_multiple_of(PAGE))
            })
        })
        .collect()
}

/// Pages to read, kept to a budget in the order they are asked for.
struct Pages {
    pages: BTreeSet<u64>,
    left: usize,
}

impl Pages {
    fn new(budget: usize) -> Self {
        Pages {
            pages: BTreeSet::new(),
            left: budget / PAGE as usize,
        }
    }

    /// The pages of `[from, to)`, as far as the budget goes.
    fn add(&mut self, from: u64, to: u64) {
        let mut p = from & !(PAGE - 1);
        while p < to && self.left > 0 {
            if self.pages.insert(p) {
                self.left -= 1;
            }
            p += PAGE;
        }
    }

    /// Runs of consecutive pages, as (start, end).
    fn runs(&self) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for &p in &self.pages {
            match runs.last_mut() {
                Some((_, end)) if *end == p => *end = p + PAGE,
                _ => runs.push((p, p + PAGE)),
            }
        }
        runs
    }

    /// The stream: each run as far as its pages read, split where one
    /// does not.
    fn read(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        let mut page = [0u8; PAGE as usize];
        for (start, end) in self.runs() {
            let mut header: Option<usize> = None;
            let mut p = start;
            while p < end {
                if read(p, &mut page) {
                    let at = *header.get_or_insert_with(|| {
                        out.extend_from_slice(&p.to_le_bytes());
                        out.extend_from_slice(&0u64.to_le_bytes());
                        out.len() - 8
                    });
                    out.extend_from_slice(&page);
                    let len = u64::from_le_bytes(out[at..at + 8].try_into().unwrap()) + PAGE;
                    out[at..at + 8].copy_from_slice(&len.to_le_bytes());
                } else {
                    header = None;
                }
                p += PAGE;
            }
        }
        out
    }
}

/// The stream for the exception the title passes (see the module's doc).
fn collect(exception: *const MINIDUMP_EXCEPTION_INFORMATION) -> Vec<u8> {
    let registers = registers(exception);
    let mut pages = Pages::new(BUDGET);
    for &r in registers.iter().filter(|&&r| plausible(r)) {
        let block = r & !(BLOCK - 1);
        pages.add(block.saturating_sub(BLOCK), block + 2 * BLOCK);
    }
    if let Some(base) = crate::runtime::main_image() {
        for (from, to) in writable_sections(base as u64) {
            pages.add(from, to);
        }
    }
    for &r in registers.iter().filter(|&&r| plausible(r)) {
        for q in qwords(r.saturating_sub(0x100), 64)
            .into_iter()
            .filter(|&q| plausible(q))
        {
            pages.add(q.saturating_sub(PAGE), q + 0x2_0000);
        }
    }
    if let Some(&rsp) = registers.get(4) {
        for q in qwords(rsp, 2048).into_iter().filter(|&q| plausible(q)) {
            pages.add(q - 0x100, q + 0x100);
        }
    }
    pages.read()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dbghelp",
        dlls: &["dbghelp.dll"],
        exports: vec![hle_export!(MiniDumpWriteDump)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_keep_to_the_budget_in_the_order_asked() {
        let mut pages = Pages::new(3 * PAGE as usize);
        pages.add(0x10_0800, 0x10_2000); // two pages
        pages.add(0x10_1000, 0x10_3000); // one new, one already in
        pages.add(0x50_0000, 0x50_1000); // over budget
        assert_eq!(pages.runs(), [(0x10_0000, 0x10_3000)]);
    }

    #[test]
    fn the_stream_holds_the_registers_memory() {
        // A "faulting" context whose rcx points into a buffer of ours,
        // and whose rdx points at a pointer to a second one.
        let first: Vec<u8> = (0..0x6000u32).map(|i| (i % 251) as u8).collect();
        let second = vec![0x5au8; 0x3000];
        let far = Box::new(second.as_ptr() as u64);
        let mut context = vec![0u64; 0x500 / 8];
        context[0x80 / 8] = first.as_ptr() as u64 + 0x2345; // rcx
        context[0x88 / 8] = &raw const *far as u64; // rdx
        let pointers: [u64; 2] = [0, context.as_ptr() as u64];
        let exception = MINIDUMP_EXCEPTION_INFORMATION {
            ThreadId: 0,
            ExceptionPointers: pointers.as_ptr().cast_mut().cast(),
            ClientPointers: 0,
        };
        let stream = collect(&exception);
        assert_eq!(&stream[..16], MAGIC);
        // Every byte of both buffers is in some run, as it is in memory.
        let mut runs = Vec::new();
        let mut at = 16;
        while at < stream.len() {
            let base = u64::from_le_bytes(stream[at..at + 8].try_into().unwrap());
            let len = u64::from_le_bytes(stream[at + 8..at + 16].try_into().unwrap()) as usize;
            runs.push((base, &stream[at + 16..at + 16 + len]));
            at += 16 + len;
        }
        let holds = |buf: &[u8]| {
            let start = buf.as_ptr() as u64;
            runs.iter().any(|&(base, bytes)| {
                base <= start
                    && start + buf.len() as u64 <= base + bytes.len() as u64
                    && &bytes[(start - base) as usize..][..buf.len()] == buf
            })
        };
        assert!(holds(&first), "the block around rcx");
        assert!(holds(&second[..0x1000]), "memory a pointer near rdx names");
    }

    #[test]
    fn the_hosts_dump_carries_the_stream() {
        use std::os::windows::io::AsRawHandle;
        let target = vec![0xa5u8; 0x2000];
        let mut context = vec![0u64; 0x500 / 8];
        context[0x90 / 8] = target.as_ptr() as u64; // rbx
        let record = [0u64; 20]; // EXCEPTION_RECORD, zeroed
        let pointers: [u64; 2] = [record.as_ptr() as u64, context.as_ptr() as u64];
        let exception = MINIDUMP_EXCEPTION_INFORMATION {
            // SAFETY: always callable.
            ThreadId: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
            ExceptionPointers: pointers.as_ptr().cast_mut().cast(),
            ClientPointers: 0,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.dmp");
        let file = std::fs::File::create(&path).unwrap();
        // SAFETY: our process, a file open for writing, valid exception
        // information, no streams or callback of the caller's.
        let ok = MiniDumpWriteDump(
            unsafe { GetCurrentProcess() },
            unsafe { GetCurrentProcessId() },
            file.as_raw_handle() as HANDLE,
            0,
            &exception,
            std::ptr::null(),
            std::ptr::null(),
        );
        assert_ne!(ok, 0);
        drop(file);
        let dump = std::fs::read(&path).unwrap();
        let u32_at = |at: usize| u32::from_le_bytes(dump[at..at + 4].try_into().unwrap());
        assert_eq!(&dump[..4], b"MDMP");
        let (count, dir_at) = (u32_at(8) as usize, u32_at(12) as usize);
        let entry = (0..count)
            .map(|i| dir_at + 12 * i)
            .find(|&e| u32_at(e) == STREAM)
            .expect("the stream is in the directory");
        let (size, at) = (u32_at(entry + 4) as usize, u32_at(entry + 8) as usize);
        let stream = &dump[at..at + size];
        assert_eq!(&stream[..16], MAGIC);
        let writes = (0..count)
            .map(|i| dir_at + 12 * i)
            .find(|&e| u32_at(e) == WRITES)
            .expect("the writes stream is in the directory");
        let (size, at) = (u32_at(writes + 4) as usize, u32_at(writes + 8) as usize);
        assert!(dump[at..at + size].starts_with(b"VICTORY-WRITES now "));
        let pages = (0..count)
            .map(|i| dir_at + 12 * i)
            .find(|&e| u32_at(e) == PAGES)
            .expect("the pages stream is in the directory");
        let (size, at) = (u32_at(pages + 4) as usize, u32_at(pages + 8) as usize);
        assert!(dump[at..at + size].starts_with(b"VICTORY-PAGES now "));
        // The block around rbx, its bytes as they are in memory.
        let needle = &target[..0x1000];
        assert!(stream.windows(needle.len()).any(|w| w == needle));
    }
}
