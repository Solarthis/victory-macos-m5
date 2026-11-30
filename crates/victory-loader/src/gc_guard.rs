//! A guard on the managed heap's free slot lists (`VICTORY_GC_GUARD=1`, off
//! without it) for Grand Theft Auto VI 1.0.2.1.
//!
//! The title's small-object allocator (+0x1c34e0, see `gc_delay` for the
//! block layout) takes a slot from the current block of its size class: the
//! head of the block's free slot list at block+0x10, whose first qword names
//! the next free slot. A store through a stale pointer into a freed slot
//! overwrites that link, and a later allocation follows it: playthrough-6
//! died so at +0x1c3652 (`mov rdx, [r15]`, r15 a float pattern).
//!
//! With the guard, a head outside its block's slots (block+0x130 up to
//! block+0x4000) takes the block off its class list, as the title does with a
//! block whose last slot was taken (+0x1c366a), and the allocation looks
//! again. The block keeps its live objects; the next sweep counts its marks
//! and rebuilds its list. The bad block's address and a count go in the log.
//! A bad link that points inside the block is not caught.
// The title's code and the stub only run on Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

/// The place patched, with the bytes it must hold (retail 1.0.2.1).
#[derive(Debug, Clone, Copy)]
pub struct Site {
    /// `mov r15, [rcx+0x10]; test r15, r15; je retry`
    pub at: u32,
    pub code: [u8; 9],
    /// `mov rdx, [r15]`: where a good head goes on.
    pub next: [u8; 3],
    /// Where the allocation looks at its class list again.
    pub retry: u32,
}

/// Grand Theft Auto VI 1.0.2.1 (image b99f876b).
pub const SITE: Site = Site {
    at: 0x1c_3649,
    code: [0x4c, 0x8b, 0x79, 0x10, 0x4d, 0x85, 0xff, 0x74, 0xd3],
    next: [0x49, 0x8b, 0x17],
    retry: 0x1c_3625,
};

/// Where a block's slots start and end.
const SLOTS: u32 = 0x130;
const BLOCK: u32 = 0x4000;

/// Blocks taken off their class list for a bad head, and the last one.
static BAD: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);

/// How many blocks have been taken off for a bad head, and the last one.
pub fn caught() -> (u64, u64) {
    (BAD.load(Ordering::Relaxed), LAST.load(Ordering::Relaxed))
}

/// `jcc rel32` / `jmp rel32` from the end of the instruction at `c.len()`
/// (whose first byte will be at `at + c.len()`) to `to`.
fn rel32(c: &mut Vec<u8>, op: &[u8], at: u64, to: u64) -> Option<()> {
    c.extend_from_slice(op);
    let end = at + c.len() as u64 + 4;
    c.extend_from_slice(&i32::try_from(to as i64 - end as i64).ok()?.to_le_bytes());
    Some(())
}

/// The checked load, placed at `at`, for the image mapped at `base`.
fn stub(site: &Site, base: u64, at: u64) -> Option<Vec<u8>> {
    let retry = base + u64::from(site.retry);
    let cont = base + u64::from(site.at) + site.code.len() as u64;
    let mut c = Vec::with_capacity(128);
    c.extend_from_slice(&[0x4c, 0x8b, 0x79, 0x10]); // mov r15, [rcx+0x10]
    c.extend_from_slice(&[0x4d, 0x85, 0xff]); // test r15, r15
    rel32(&mut c, &[0x0f, 0x84], at, retry)?; // je retry
    c.extend_from_slice(&[0x4c, 0x89, 0xf8]); // mov rax, r15
    c.extend_from_slice(&[0x48, 0x29, 0xc8]); // sub rax, rcx
    c.extend_from_slice(&[0x48, 0x3d]); // cmp rax, SLOTS
    c.extend_from_slice(&SLOTS.to_le_bytes());
    let jb = c.len();
    c.extend_from_slice(&[0x72, 0]); // jb bad
    c.extend_from_slice(&[0x48, 0x3d]); // cmp rax, BLOCK
    c.extend_from_slice(&BLOCK.to_le_bytes());
    let jae = c.len();
    c.extend_from_slice(&[0x73, 0]); // jae bad
    rel32(&mut c, &[0xe9], at, cont)?; // jmp cont (mov rdx, [r15])
    let bad = c.len();
    c[jb + 1] = u8::try_from(bad - (jb + 2)).ok()?;
    c[jae + 1] = u8::try_from(bad - (jae + 2)).ok()?;
    // Off the class list if it is still its head (as +0x1c366a does).
    c.extend_from_slice(&[0x48, 0x8b, 0x51, 0x28]); // mov rdx, [rcx+0x28]
    c.extend_from_slice(&[0x48, 0x89, 0xc8]); // mov rax, rcx
    c.extend_from_slice(&[0xf0, 0x4a, 0x0f, 0xb1, 0x14, 0xf6]); // lock cmpxchg [rsi+r14*8], rdx
    rel32(&mut c, &[0x0f, 0x85], at, retry)?; // jne retry (someone else changed it)
    c.extend_from_slice(&[0x48, 0xc7, 0x41, 0x10, 0, 0, 0, 0]); // mov qword [rcx+0x10], 0
    c.extend_from_slice(&[0x48, 0xc7, 0x41, 0x28, 0, 0, 0, 0]); // mov qword [rcx+0x28], 0
    c.extend_from_slice(&[0x48, 0xb8]); // mov rax, &LAST
    c.extend_from_slice(&(std::ptr::from_ref(&LAST) as u64).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
    c.extend_from_slice(&[0x48, 0xb8]); // mov rax, &BAD
    c.extend_from_slice(&(std::ptr::from_ref(&BAD) as u64).to_le_bytes());
    c.extend_from_slice(&[0xf0, 0x48, 0xff, 0x00]); // lock inc qword [rax]
    rel32(&mut c, &[0xe9], at, retry)?; // jmp retry
    Some(c)
}

/// Guards the allocator of the image mapped at `base` (`size` bytes),
/// before any title thread runs. Nothing changes unless the place has the
/// bytes expected.
#[cfg(windows)]
pub fn apply(base: u64, size: usize, site: &Site) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, PAGE_EXECUTE_READ, VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let holds = |at: u32, bytes: &[u8]| {
        (at as usize + bytes.len()) <= size
            // SAFETY: inside the mapped image.
            && unsafe {
                std::slice::from_raw_parts((base + u64::from(at)) as *const u8, bytes.len())
            } == bytes
    };
    // The `je` must go where the stub retries.
    let je = i64::from(site.at) + 9 + i64::from(site.code[8] as i8);
    if !(holds(site.at, &site.code) && holds(site.at + 9, &site.next) && je == i64::from(site.retry))
    {
        return Err("the allocator's code there is not what 1.0.2.1 has");
    }
    let page = crate::patch::page_near(base, 0x1000).ok_or("no memory near the image")?;
    let failed = |why| {
        // SAFETY: our page, not yet jumped to.
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
        Err(why)
    };
    let at = page as u64;
    let (Some(code), Ok(rel)) = (
        stub(site, base, at),
        i32::try_from(at as i64 - (base as i64 + i64::from(site.at) + 5)),
    ) else {
        return failed("our code is out of the title code's reach");
    };
    // SAFETY: our own page, written before it is made executable.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        let mut old = 0;
        if VirtualProtect(page, 0x1000, PAGE_EXECUTE_READ, &mut old) == 0 {
            return failed("our code could not be made executable");
        }
        FlushInstructionCache(GetCurrentProcess(), page, 0x1000);
    }
    let mut jump = vec![0xe9];
    jump.extend_from_slice(&rel.to_le_bytes());
    jump.resize(site.code.len(), 0xcc);
    if !crate::patch_code(base, site.at, &site.code, &jump) {
        return Err("the allocator could not be changed");
    }
    Ok(())
}

/// Applies `VICTORY_GC_GUARD=1` to the image mapped at `base` (`size`
/// bytes), before any title thread runs, and says what it did.
#[cfg(windows)]
pub fn apply_asked(base: u64, size: usize) {
    match std::env::var("VICTORY_GC_GUARD").ok().as_deref().map(str::trim) {
        None | Some("" | "0") => return,
        Some("1") => {}
        Some(other) => return println!("gc guard       off: VICTORY_GC_GUARD={other}: expected 1"),
    }
    match apply(base, size, &SITE) {
        Ok(()) => {
            println!("gc guard       a managed-heap block with a bad free slot list is skipped until its next sweep");
            std::thread::spawn(|| {
                let mut seen = 0;
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    let (n, last) = caught();
                    if n != seen {
                        seen = n;
                        println!("gc guard: {n} blocks skipped for a bad free slot list (last {last:#x})");
                    }
                }
            });
        }
        Err(why) => println!("gc guard       off: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_je_goes_where_the_stub_retries() {
        let je = i64::from(SITE.at) + 9 + i64::from(SITE.code[8] as i8);
        assert_eq!(je, i64::from(SITE.retry));
    }

    /// The patched load, run on a fake image: its retry and go-on places are
    /// pads that return 2 and 1, and a shim calls the patched place with a
    /// block in rcx, a class list in rsi and its index in r14.
    #[cfg(windows)]
    mod run {
        use super::super::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };

        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

        fn alloc(size: usize) -> u64 {
            // SAFETY: a fresh allocation, ours alone.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    size,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                )
            };
            assert!(!p.is_null());
            p as u64
        }

        /// The fake image, patched once; returns its base.
        fn image() -> u64 {
            static IMAGE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            *IMAGE.get_or_init(|| {
                let size = 0x20_0000;
                let base = alloc(size);
                let put = |rva: u32, bytes: &[u8]| {
                    // SAFETY: inside the fake image.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            (base + u64::from(rva)) as *mut u8,
                            bytes.len(),
                        )
                    }
                };
                put(SITE.at, &SITE.code);
                put(SITE.at + 9, &SITE.next);
                apply(base, size, &SITE).unwrap();
                // The pads: go on returns 1, retry returns 2.
                put(SITE.at + 9, &[0xb8, 1, 0, 0, 0, 0xc3]);
                put(SITE.retry, &[0xb8, 2, 0, 0, 0, 0xc3]);
                base
            })
        }

        /// Calls the patched place with `rcx`, `rsi`, `r14` set; returns the
        /// pad's answer.
        fn run(base: u64, block: u64, list: u64, index: u64) -> u32 {
            let shim = alloc(0x1000);
            let mut c = vec![0x56, 0x41, 0x56, 0x41, 0x57]; // push rsi, r14, r15
            c.extend_from_slice(&[0x48, 0xb9]); // mov rcx, block
            c.extend_from_slice(&block.to_le_bytes());
            c.extend_from_slice(&[0x48, 0xbe]); // mov rsi, list
            c.extend_from_slice(&list.to_le_bytes());
            c.extend_from_slice(&[0x49, 0xbe]); // mov r14, index
            c.extend_from_slice(&index.to_le_bytes());
            c.extend_from_slice(&[0x48, 0xb8]); // mov rax, site
            c.extend_from_slice(&(base + u64::from(SITE.at)).to_le_bytes());
            c.extend_from_slice(&[0xff, 0xd0]); // call rax
            c.extend_from_slice(&[0x41, 0x5f, 0x41, 0x5e, 0x5e, 0xc3]); // pop r15, r14, rsi; ret
            // SAFETY: our page.
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), shim as *mut u8, c.len()) };
            // SAFETY: the shim just written.
            let f: extern "system" fn() -> u32 = unsafe { std::mem::transmute(shim) };
            f()
        }

        fn q(at: u64) -> u64 {
            // SAFETY: test memory.
            unsafe { (at as *const u64).read() }
        }

        fn set(at: u64, v: u64) {
            // SAFETY: test memory.
            unsafe { (at as *mut u64).write(v) }
        }

        /// A block (16 KiB aligned) and a class list of 4 heads.
        fn setup() -> (u64, u64) {
            let block = alloc(0x8000).next_multiple_of(0x4000);
            let list = alloc(0x1000);
            (block, list)
        }

        #[test]
        fn good_and_empty_heads_go_on_as_before() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let base = image();
            let (block, list) = setup();
            set(list + 16, block);
            let before = caught().0;
            set(block + 0x10, block + 0x130 + 0x80);
            assert_eq!(run(base, block, list, 2), 1, "a slot of the block: go on");
            set(block + 0x10, block + 0x3f80);
            assert_eq!(run(base, block, list, 2), 1, "the last slot room: go on");
            set(block + 0x10, 0);
            assert_eq!(run(base, block, list, 2), 2, "empty: look again, as the title does");
            assert_eq!(caught().0, before);
            assert_eq!(q(list + 16), block, "the list is untouched");
        }

        #[test]
        fn a_bad_head_takes_the_block_off_its_list() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let base = image();
            for bad in [0xff7f_ffff_7f80_0007, 0x10, 0x4000, 0x12f] {
                let (block, list) = setup();
                let next = alloc(0x1000);
                set(list + 8, block);
                set(block + 0x28, next);
                // A float pattern, or an offset in the header or past the end.
                let head = if bad > 0x4000 { bad } else { block + bad };
                set(block + 0x10, head);
                let before = caught().0;
                assert_eq!(run(base, block, list, 1), 2, "{bad:#x}: look again");
                assert_eq!(q(list + 8), next, "{bad:#x}: the next block heads the list");
                assert_eq!((q(block + 0x10), q(block + 0x28)), (0, 0), "{bad:#x}");
                assert_eq!(caught(), (before + 1, block));
            }
        }

        #[test]
        fn a_block_no_longer_heading_its_list_is_left_alone() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let base = image();
            let (block, list) = setup();
            let other = alloc(0x1000);
            set(list, other);
            set(block + 0x10, 0xdead_beef);
            set(block + 0x28, 0x1234);
            let before = caught().0;
            assert_eq!(run(base, block, list, 0), 2);
            assert_eq!(q(list), other);
            assert_eq!((q(block + 0x10), q(block + 0x28)), (0xdead_beef, 0x1234));
            assert_eq!(caught().0, before);
        }
    }
}
