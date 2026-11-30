//! Delayed reuse of the title's managed-heap blocks (`VICTORY_GC_DELAY=<blocks>`,
//! off without it) for Grand Theft Auto VI 1.0.2.1.
//!
//! The title's collector keeps its small objects in 16 KiB blocks of one size
//! each (image offsets): a block is {+0 slot size, +4 size class, +8 live
//! count, +0xb flags, +0x10 free slot list, +0x18 heap, +0x28 next block of
//! its class with free slots, +0x30 mark bits (one per 8 bytes), +0x130 the
//! slots}. The sweep (+0x127e270) empties every class list, then +0x847ef0
//! counts each block's mark bits; a block with none set goes to +0x8486b0,
//! which clears its cards, zeroes all 16 KiB and pushes it on the heap's free
//! block list (heap+0x790, a lock-free LIFO). The next refill of any class
//! (+0x551d360 through +0x14c5200) takes that block first.
//!
//! So a pointer the marking missed reads zeros, and soon the objects of
//! whatever size took the block. That is the crash family of
//! `opus-corruptcause` cc-2 and cc-3 and the later +0x3de... crashes: a scene
//! node pointer that lands inside fresh 0x80-byte records, a null at +0x30.
//! On the console nothing has been seen to miss a mark; here something does
//! (not known what: VIctory never writes that memory).
//!
//! With the delay the sweep's call at +0x848183 queues the block instead,
//! its bytes untouched (its old objects, header and mark bits stay), and the
//! oldest queued go through +0x8486b0 once more than `blocks` are queued.
//! A stale pointer then finds its old object for that much longer. Blocks
//! queued are in no list the allocator reads. A refill that finds the free
//! block list empty first passes on the four oldest queued blocks of its
//! heap (+0x14c5200's entry), so the heap never takes a new 64 KiB chunk
//! from its region while blocks wait here, and running short is no more
//! likely than without the delay. Large objects (their own chunks) and
//! freed slots inside blocks that keep live objects are not covered.
// The title's code and the stubs only run on Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

/// What `VICTORY_GC_DELAY=1` asks for: 64 blocks, 1 MiB of a 16 MiB heap.
pub const DEFAULT_BLOCKS: u32 = 64;
/// The longest delay accepted.
pub const MOST_BLOCKS: u32 = 1024;

/// `VICTORY_GC_DELAY`: unset, empty or `0` is off (`Ok(None)`), `1` is
/// [`DEFAULT_BLOCKS`], else the number of freed blocks held back.
pub fn parse(value: Option<&str>) -> Result<Option<u32>, String> {
    let Some(value) = value.map(str::trim) else {
        return Ok(None);
    };
    match value {
        "" | "0" => Ok(None),
        "1" => Ok(Some(DEFAULT_BLOCKS)),
        _ => match value.parse() {
            Ok(n) if n <= MOST_BLOCKS => Ok(Some(n)),
            _ => Err(format!(
                "VICTORY_GC_DELAY={value}: expected 1 ({DEFAULT_BLOCKS} blocks) or up to {MOST_BLOCKS}"
            )),
        },
    }
}

/// The places patched, with the bytes each must hold (retail 1.0.2.1).
#[derive(Debug, Clone, Copy)]
pub struct Sites {
    /// The sweep's call of the block release, `call +0x8486b0`.
    pub release_call: u32,
    pub release_call_code: [u8; 5],
    /// Around it: `vzeroupper` before, `mov qword [r14+rbx*8], 0` after.
    pub before_call: [u8; 3],
    pub after_call: [u8; 8],
    /// The block release (zeroes the block, pushes it on the free list).
    pub release: u32,
    pub release_code: [u8; 17],
    /// The free block list's pop: its prologue is moved to our code, which
    /// runs first; what follows it reads the list head.
    pub take: u32,
    pub take_prologue: [u8; 9],
    pub take_next: [u8; 7],
}

/// Grand Theft Auto VI 1.0.2.1 (image b99f876b).
pub const SITES: Sites = Sites {
    release_call: 0x84_8183,
    release_call_code: [0xe8, 0x28, 0x05, 0x00, 0x00],
    before_call: [0xc5, 0xf8, 0x77],
    after_call: [0x49, 0xc7, 0x04, 0xde, 0x00, 0x00, 0x00, 0x00],
    release: 0x84_86b0,
    release_code: [
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb6, 0x5a, 0x0b, 0x48, 0x89, 0xd7, 0x48,
        0x89, 0xce,
    ],
    take: 0x14c_5200,
    take_prologue: [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce],
    take_next: [0x48, 0x8b, 0x86, 0x90, 0x07, 0x00, 0x00],
};

/// The heap's free block list head (the one +0x14c5200 pops).
const FREE_LIST: usize = 0x790;
/// Blocks passed on for one refill that found the free list empty: one
/// chunk's worth, what the heap would otherwise have taken new.
const FOR_REFILL: usize = 4;
/// How many blocks one release passes on at most.
const BATCH: usize = 8;

/// A freed block held back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Held {
    heap: usize,
    block: usize,
}

#[derive(Debug)]
struct Queue {
    held: VecDeque<Held>,
    /// Passed on: after the delay, for refills, straight (queue busy).
    delayed: u64,
    refills: u64,
    straight: u64,
    most: usize,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    held: VecDeque::new(),
    delayed: 0,
    refills: 0,
    straight: 0,
    most: 0,
});
/// Blocks queued, read without the lock by refills.
static HELD: AtomicUsize = AtomicUsize::new(0);
static BLOCKS: AtomicUsize = AtomicUsize::new(0);
/// The title's block release.
static RELEASE: AtomicUsize = AtomicUsize::new(0);
/// Blocks queued since the start.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// How often a title thread tries for the queue before it goes on without it.
const TRIES: u32 = 1000;

/// The queue for a title thread: `None` if another holds it far longer than
/// a release takes (a thread the title suspended while it held the lock must
/// not stop the collector).
fn lock_briefly() -> Option<MutexGuard<'static, Queue>> {
    for _ in 0..TRIES {
        match QUEUE.try_lock() {
            Ok(guard) => return Some(guard),
            Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
        }
    }
    None
}

/// The title's release of `held`: clears its cards, zeroes it, lists it.
fn release(held: Held) {
    let at = RELEASE.load(Ordering::Acquire);
    // SAFETY: the title's `release(heap, block)`, checked at load (or a
    // test's stand-in), with a block its sweep released into that heap.
    let release: extern "system" fn(usize, usize) = unsafe { std::mem::transmute(at) };
    release(held.heap, held.block);
}

/// What the sweep's release call reaches, on the collector's thread: the
/// block at `block` of the heap at `heap` has no live object left.
extern "system" fn hold_block(heap: usize, block: usize) {
    let mut due = [None; BATCH];
    let held = Held { heap, block };
    match lock_briefly() {
        Some(mut q) => {
            q.held.push_back(held);
            q.most = q.most.max(q.held.len());
            QUEUED.fetch_add(1, Ordering::Relaxed);
            let keep = BLOCKS.load(Ordering::Relaxed);
            for d in &mut due {
                if q.held.len() <= keep {
                    break;
                }
                *d = q.held.pop_front();
            }
            q.delayed += due.iter().flatten().count() as u64;
            HELD.store(q.held.len(), Ordering::Release);
        }
        None => {
            due[0] = Some(held);
            if let Ok(mut q) = QUEUE.try_lock() {
                q.straight += 1;
            }
        }
    }
    for held in due.into_iter().flatten() {
        release(held);
    }
}

/// What the free block list's pop runs first, on the allocating thread: if
/// the list of the heap at `heap` is empty, the oldest blocks of that heap
/// held here are released onto it, so the pop takes them and not new memory.
extern "system" fn block_wanted(heap: usize) {
    if HELD.load(Ordering::Acquire) == 0 {
        return;
    }
    // SAFETY: the heap the title is taking a block from; its list head is a
    // pointer-sized field the title reads and swaps atomically.
    let head = unsafe { &*((heap + FREE_LIST) as *const AtomicU64) };
    if head.load(Ordering::Acquire) != 0 {
        return;
    }
    let mut due = [None; FOR_REFILL];
    if let Some(mut q) = lock_briefly() {
        let mut n = 0;
        let mut i = 0;
        while n < FOR_REFILL && i < q.held.len() {
            if q.held[i].heap == heap {
                due[n] = q.held.remove(i);
                n += 1;
            } else {
                i += 1;
            }
        }
        q.refills += n as u64;
        HELD.store(q.held.len(), Ordering::Release);
    }
    for held in due.into_iter().flatten() {
        release(held);
    }
}

/// A line for the log.
fn report() -> String {
    let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    format!(
        "gc delay: {} blocks held (most {}), {} queued in all, {} passed on after the delay, {} for refills, {} straight",
        q.held.len(),
        q.most,
        QUEUED.load(Ordering::Relaxed),
        q.delayed,
        q.refills,
        q.straight
    )
}

/// `mov rax, imm64; jmp rax`: the release call's new target, a tail jump to
/// [`hold_block`] (the title's return address stays on the stack).
fn release_stub(handler: u64) -> Vec<u8> {
    let mut c = vec![0x48, 0xb8];
    c.extend_from_slice(&handler.to_le_bytes());
    c.extend_from_slice(&[0xff, 0xe0]);
    c
}

/// The pop's new start, placed at `at`: [`block_wanted`] with the heap
/// (`rcx`) kept, then the pop's own prologue, then on at `resume`. At the
/// entry `rsp` is 8 past a multiple of 16; after `push rcx` and the 32-byte
/// shadow space the call is aligned as the ABI wants.
fn take_stub(sites: &Sites, handler: u64, at: u64, resume: u64) -> Option<Vec<u8>> {
    let mut c = vec![0x51, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8]; // push rcx; sub rsp, 32; mov rax,
    c.extend_from_slice(&handler.to_le_bytes());
    c.extend_from_slice(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x59]); // call rax; add rsp, 32; pop rcx
    c.extend_from_slice(&sites.take_prologue);
    let next = at + c.len() as u64 + 5;
    c.push(0xe9);
    c.extend_from_slice(
        &i32::try_from(resume as i64 - next as i64)
            .ok()?
            .to_le_bytes(),
    );
    Some(c)
}

/// A 5-byte `call` (`e8`) or `jmp` (`e9`) at `from` to `to`.
fn branch(op: u8, from: u64, to: u64) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (from as i64 + 5)).ok()?;
    let r = rel.to_le_bytes();
    Some([op, r[0], r[1], r[2], r[3]])
}

/// Room for each stub.
const STUB: usize = 0x80;

/// Holds the image's freed managed-heap blocks back for `blocks` later ones,
/// for the image mapped at `base` (`size` bytes), before any title thread
/// runs. `release` is the block release to call when one is passed on (the
/// title's own, `base + sites.release`, outside tests). Nothing changes
/// unless every place has the bytes expected.
#[cfg(windows)]
pub fn apply(
    base: u64,
    size: usize,
    sites: &Sites,
    release: u64,
    blocks: u32,
) -> Result<(), &'static str> {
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
    let call = sites.release_call;
    let target = i32::from_le_bytes(sites.release_call_code[1..].try_into().unwrap_or_default());
    if !(holds(call - 3, &sites.before_call)
        && holds(call, &sites.release_call_code)
        && holds(call + 5, &sites.after_call)
        && i64::from(call) + 5 + i64::from(target) == i64::from(sites.release)
        && holds(sites.release, &sites.release_code)
        && holds(sites.take, &sites.take_prologue)
        && holds(
            sites.take + sites.take_prologue.len() as u32,
            &sites.take_next,
        ))
    {
        return Err("the collector's code there is not what 1.0.2.1 has");
    }
    let page = crate::patch::page_near(base, 0x1000).ok_or("no memory near the image")?;
    let failed = |why| {
        // SAFETY: our page, not yet jumped to.
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
        Err(why)
    };
    let hold: extern "system" fn(usize, usize) = hold_block;
    let wanted: extern "system" fn(usize) = block_wanted;
    let (a, b) = (page as u64, page as u64 + STUB as u64);
    let resume = base + u64::from(sites.take) + sites.take_prologue.len() as u64;
    let first = release_stub(hold as usize as u64);
    let Some(second) = take_stub(sites, wanted as usize as u64, b, resume) else {
        return failed("the title's code is out of our code's reach");
    };
    let (Some(to_hold), Some(to_take)) = (
        branch(0xe8, base + u64::from(call), a),
        branch(0xe9, base + u64::from(sites.take), b),
    ) else {
        return failed("our code is out of the title code's reach");
    };
    // SAFETY: our own page, written before it is made executable.
    unsafe {
        std::ptr::copy_nonoverlapping(first.as_ptr(), a as *mut u8, first.len());
        std::ptr::copy_nonoverlapping(second.as_ptr(), b as *mut u8, second.len());
        let mut old = 0;
        if VirtualProtect(page, 0x1000, PAGE_EXECUTE_READ, &mut old) == 0 {
            return failed("our code could not be made executable");
        }
        FlushInstructionCache(GetCurrentProcess(), page, 0x1000);
    }
    RELEASE.store(release as usize, Ordering::Release);
    BLOCKS.store(blocks as usize, Ordering::Relaxed);
    // The pop first (it only ever passes blocks on), then the release call.
    let mut take = to_take.to_vec();
    take.resize(sites.take_prologue.len(), 0xcc);
    if !crate::patch_code(base, sites.take, &sites.take_prologue, &take) {
        return Err("the free block list's pop could not be changed");
    }
    if !crate::patch_code(base, call, &sites.release_call_code, &to_hold) {
        return Err("the sweep's release could not be changed");
    }
    Ok(())
}

/// Applies `VICTORY_GC_DELAY` to the image mapped at `base` (`size` bytes),
/// before any title thread runs, and says what it did.
#[cfg(windows)]
pub fn apply_asked(base: u64, size: usize) {
    let blocks = match parse(std::env::var("VICTORY_GC_DELAY").ok().as_deref()) {
        Ok(Some(blocks)) => blocks,
        Ok(None) => return,
        Err(why) => return println!("gc delay       off: {why}"),
    };
    match apply(base, size, &SITES, base + u64::from(SITES.release), blocks) {
        Ok(()) => {
            println!(
                "gc delay       freed managed-heap blocks held back for {blocks} later ones ({} KiB)",
                u64::from(blocks) * 16
            );
            std::thread::spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    println!("{}", report());
                }
            });
        }
        Err(why) => println!("gc delay       off: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_blocks() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some(" 0 ")), Ok(None));
        assert_eq!(parse(Some("1")), Ok(Some(DEFAULT_BLOCKS)));
        assert_eq!(parse(Some("256")), Ok(Some(256)));
        assert!(parse(Some("4096")).is_err());
        assert!(parse(Some("many")).is_err());
    }

    #[test]
    fn the_release_call_reaches_the_release() {
        let rel = i32::from_le_bytes(SITES.release_call_code[1..].try_into().unwrap());
        assert_eq!(
            i64::from(SITES.release_call) + 5 + i64::from(rel),
            i64::from(SITES.release)
        );
    }

    /// The stubs and the patch, run: a fake heap and blocks, a stand-in for
    /// the title's release that zeroes and lists as it does, a fake image
    /// holding the title's bytes at the three places, and a fake pop that is
    /// the title's prologue, its head read, and a return.
    #[cfg(windows)]
    mod run {
        use super::super::*;
        use std::sync::Mutex as StdMutex;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc,
            VirtualProtect,
        };

        /// Released blocks, in order, for the stand-in.
        static RELEASED: StdMutex<Vec<usize>> = StdMutex::new(Vec::new());
        /// The tests share the queue and the patch; one at a time.
        static ONE: StdMutex<()> = StdMutex::new(());

        /// The title's release, as it acts on the block and list: zeroes the
        /// block, links it at the head of `heap + 0x790`.
        extern "system" fn stand_in(heap: usize, block: usize) {
            // SAFETY: test memory: a fake heap and block.
            unsafe {
                std::ptr::write_bytes(block as *mut u8, 0, 64);
                let head = &*((heap + FREE_LIST) as *const AtomicU64);
                (block as *mut u64).write(head.load(Ordering::Acquire));
                head.store(block as u64, Ordering::Release);
            }
            RELEASED.lock().unwrap().push(block);
        }

        fn alloc(size: usize) -> usize {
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
            p as usize
        }

        /// A fake image: the three places hold the title's bytes; after the
        /// pop's prologue, `mov rax, [rsi+0x790]` then `add rsp, 0x28; pop
        /// rdi; pop rsi; ret`, so calling it returns the list head.
        fn image() -> (u64, usize) {
            let size = 0x150_0000;
            let base = alloc(size) as u64;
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
            let s = &SITES;
            put(s.release_call - 3, &s.before_call);
            put(s.release_call, &s.release_call_code);
            put(s.release_call + 5, &s.after_call);
            put(s.release, &s.release_code);
            put(s.take, &s.take_prologue);
            put(s.take + 9, &s.take_next);
            put(s.take + 16, &[0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3]);
            let mut old = 0;
            // SAFETY: the fake image; its code is not writable, as the title's.
            let protected = unsafe { VirtualProtect(base as *mut _, size, PAGE_EXECUTE_READ, &mut old) };
            assert_ne!(protected, 0);
            (base, size)
        }

        /// A fake heap (its list head at +0x790) and `n` blocks of 64 bytes.
        fn heap_and_blocks(n: usize) -> (usize, Vec<usize>) {
            let heap = alloc(0x1000);
            let blocks = alloc(0x1000);
            (heap, (0..n).map(|i| blocks + i * 64).collect())
        }

        fn fill(block: usize, byte: u8) {
            // SAFETY: test memory.
            unsafe { std::ptr::write_bytes(block as *mut u8, byte, 64) };
        }

        fn byte(block: usize) -> u8 {
            // SAFETY: test memory.
            unsafe { (block as *const u8).add(8).read() }
        }

        fn head(heap: usize) -> u64 {
            // SAFETY: test memory.
            unsafe { &*((heap + FREE_LIST) as *const AtomicU64) }.load(Ordering::Acquire)
        }

        fn patched() -> (u64, usize) {
            static IMAGE: std::sync::OnceLock<(u64, usize)> = std::sync::OnceLock::new();
            *IMAGE.get_or_init(|| {
                let (base, size) = image();
                apply(
                    base,
                    size,
                    &SITES,
                    stand_in as extern "system" fn(usize, usize) as usize as u64,
                    3,
                )
                .unwrap();
                (base, size)
            })
        }

        /// The patched call site's target, called as the title does.
        fn sweep_releases(base: u64, heap: usize, block: usize) {
            // SAFETY: the patched image's bytes: `call rel32` at the site.
            let code = unsafe {
                std::slice::from_raw_parts((base + u64::from(SITES.release_call)) as *const u8, 5)
            };
            assert_eq!(code[0], 0xe8);
            let rel = i32::from_le_bytes(code[1..].try_into().unwrap());
            let target =
                (base as i64 + i64::from(SITES.release_call) + 5 + i64::from(rel)) as usize;
            // SAFETY: our stub, which tail-jumps to `hold_block`.
            let f: extern "system" fn(usize, usize) = unsafe { std::mem::transmute(target) };
            f(heap, block);
        }

        fn pop(base: u64, heap: usize) -> u64 {
            // SAFETY: the fake pop: prologue, head read, epilogue.
            let f: extern "system" fn(usize) -> u64 =
                unsafe { std::mem::transmute(base + u64::from(SITES.take)) };
            f(heap)
        }

        fn reset() {
            let mut q = QUEUE.lock().unwrap();
            q.held.clear();
            HELD.store(0, Ordering::Release);
            drop(q);
            RELEASED.lock().unwrap().clear();
        }

        #[test]
        fn freed_blocks_keep_their_bytes_until_three_more_come() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let (base, _) = patched();
            reset();
            let (heap, blocks) = heap_and_blocks(5);
            for (i, &b) in blocks.iter().enumerate() {
                fill(b, 0x10 + i as u8);
                sweep_releases(base, heap, b);
            }
            // The first two went on after three more; the last three wait,
            // untouched, and are in no list.
            assert_eq!(*RELEASED.lock().unwrap(), vec![blocks[0], blocks[1]]);
            assert_eq!(head(heap), blocks[1] as u64);
            assert_eq!(
                byte(blocks[0]),
                0,
                "released blocks are zeroed by the title's release"
            );
            for (i, &b) in blocks.iter().enumerate().skip(2) {
                assert_eq!(byte(b), 0x10 + i as u8, "held blocks keep their objects");
            }
        }

        #[test]
        fn a_refill_on_an_empty_list_takes_the_oldest_held_first() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let (base, _) = patched();
            reset();
            let (heap, blocks) = heap_and_blocks(3);
            let (other, theirs) = heap_and_blocks(1);
            sweep_releases(base, other, theirs[0]);
            for &b in &blocks[..2] {
                sweep_releases(base, heap, b);
            }
            // Nothing passed on yet; the list is empty, so the pop gets the
            // oldest of this heap's (both, at most four), not the other heap's.
            assert!(RELEASED.lock().unwrap().is_empty());
            assert_eq!(head(heap), 0);
            assert_eq!(
                pop(base, heap),
                blocks[1] as u64,
                "the pop reads the head after our release"
            );
            assert_eq!(*RELEASED.lock().unwrap(), vec![blocks[0], blocks[1]]);
            assert_eq!(
                HELD.load(Ordering::Acquire),
                1,
                "the other heap's block stays held"
            );
            // A list that is not empty is left alone.
            sweep_releases(base, heap, blocks[2]);
            assert_eq!(pop(base, heap), blocks[1] as u64);
            assert_eq!(RELEASED.lock().unwrap().len(), 2);
        }

        #[test]
        fn places_that_differ_are_left_alone() {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            let (base, size) = image();
            let mut sites = SITES;
            sites.take_next[0] ^= 1;
            assert!(
                apply(
                    base,
                    size,
                    &sites,
                    stand_in as extern "system" fn(usize, usize) as usize as u64,
                    3
                )
                .is_err()
            );
            // SAFETY: the fake image.
            let call = unsafe {
                std::slice::from_raw_parts((base + u64::from(SITES.release_call)) as *const u8, 5)
            };
            assert_eq!(call, &SITES.release_call_code, "nothing changed");
        }
    }
}
