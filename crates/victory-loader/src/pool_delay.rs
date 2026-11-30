//! Delayed reuse of freed pool slots (`VICTORY_POOL_DELAY=<slots>`, off
//! without it) for Grand Theft Auto VI 1.0.2.1: a slot the title frees in one
//! of the pools below is held off the pool's free list, its bytes untouched,
//! until `slots` more have been freed in that pool, so a use through a stale
//! pointer still finds the old object rather than the next one made there.
//!
//! The pools (image offsets): `Building` (+0xa9ec938), `EntityBatch`, the
//! crash report's `INSTANCE_LIST` (+0xa9ec948), `GrassBatch` (+0xa9ec950),
//! the per-entity component pool (+0x98d79a8), the 192-byte pool
//! (+0x8fe1078) and its 16-byte list nodes (+0x8fe1088). A pool is {+0
//! storage, +8 item size, +0xc slots, +0x10 live, +0x18 page use counts or
//! null, +0x20 free list head (a slot in bits 0..17, 0x1fffe when empty; a tag
//! above bit 32), +0x28 next[] (a u32 a slot: the next free one, 0x1ffff once
//! allocated, and a generation above bit 17), +0x30 0x1ffff}.
//!
//! Each place that frees into one of them is inline code: it makes the
//! slot's next generation, counts it out (`lock dec [pool+0x10]`), pushes it
//! on the free list (`lock cmpxchg [pool+0x20]`), where it is the next one
//! taken, and if the pool counts its pages' use, calls +0x189080 to release
//! the item's pages. From the `lock dec` through the push, each jumps to
//! our code instead: the slot is counted out, marked free but unlisted
//! (next[]: the new generation and no next slot, so the title's handle checks
//! fail as they would), and queued. The oldest queued go back on the free
//! list as the title pushes them, and their pages are released then.
//!
//! A pool with no more than an eighth of its slots free queues nothing (a
//! watcher passes on what is queued once it gets that low), so it does not
//! run out earlier than it would have. The title's managed heap is not a pool:
//! its collector reuses it without going through here.
// The title's free code and the stub are only run on Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};

/// A slot number's bits in the free list head and next[].
const SLOT: u32 = 0x1_ffff;
/// No next slot: the free list's end.
const NO_SLOT: u32 = 0x1_fffe;

/// What `VICTORY_POOL_DELAY=1` asks for.
pub const DEFAULT_DELAY: u32 = 2048;
/// The longest delay accepted.
pub const MOST_DELAY: u32 = 0x1_0000;

/// `VICTORY_POOL_DELAY`: unset, empty or `0` is off (`Ok(None)`), `1` is
/// [`DEFAULT_DELAY`], else the number of later frees a freed slot is held for.
pub fn parse(value: Option<&str>) -> Result<Option<u32>, String> {
    let Some(value) = value.map(str::trim) else {
        return Ok(None);
    };
    match value {
        "" | "0" => Ok(None),
        "1" => Ok(Some(DEFAULT_DELAY)),
        _ => match value.parse() {
            Ok(n) if n <= MOST_DELAY => Ok(Some(n)),
            _ => Err(format!(
                "VICTORY_POOL_DELAY={value}: expected 1 ({DEFAULT_DELAY} frees) or up to {MOST_DELAY}"
            )),
        },
    }
}

/// How many freed slots a pool of `slots` with `live` in use holds back for a
/// delay of `delay`: none once no more than an eighth is free.
pub fn keep(slots: u32, live: u32, delay: u32) -> usize {
    let free = slots.saturating_sub(live);
    delay.min(free.saturating_sub(slots / 8)) as usize
}

/// The register holding the pool at a free site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reg {
    Rcx,
    R8,
    R9,
}

/// A place that frees into a pool.
#[derive(Debug, Clone, Copy)]
pub struct FreeSite {
    /// The pool, for the log.
    pub pool: &'static str,
    /// The `lock dec` of the pool's live count.
    pub at: u32,
    pub reg: Reg,
    /// The code replaced: from there through the push loop's `jne`. The slot
    /// and its next generation are in `edx` at its start.
    pub code: &'static [u8],
    /// What follows it, expected too: the check that calls the page release.
    pub after: &'static [u8],
    /// Where the title goes on, past the page release.
    pub resume: u32,
    /// The instructions of `after` that the title needs on the way there.
    pub tail: &'static [u8],
}

/// The push loop of the pools with 10 generation bits, from the `lock dec`.
const PUSH_10: &[u8] = b"\xf0\xff\x49\x10\x49\xb9\x00\x00\x00\x00\xff\xff\xff\xff\x41\x89\xd0\x81\xe2\
\xff\xff\x01\x00\x41\x81\xe0\x00\x00\xfe\x07\x48\x8b\x59\x28\x49\x89\xc3\x89\xc7\x81\xe7\xff\xff\x01\
\x00\x4d\x21\xcb\x49\x09\xd3\x44\x09\xc7\x4d\x01\xd3\x89\x3c\x93\xf0\x4c\x0f\xb1\x59\x20\x75\xda";

/// The same with 15 generation bits.
const PUSH_15: &[u8] = b"\xf0\xff\x49\x10\x41\x89\xd0\x81\xe2\xff\xff\x01\x00\x41\x81\xe0\x00\x00\xfe\
\xff\x48\x8b\x59\x28\x49\x89\xc3\x89\xc7\x81\xe7\xff\xff\x01\x00\x4d\x21\xcb\x49\x09\xd3\x44\x09\xc7\
\x4d\x01\xd3\x89\x3c\x93\xf0\x4c\x0f\xb1\x59\x20\x75\xda";

/// `cmp qword [rcx+0x18], 0; jne` to the page release.
const AFTER_RCX: &[u8] = b"\x48\x83\x79\x18\x00\x75\x0b";

/// Every place that frees into the pools above, retail 1.0.2.1.
pub const SITES: [FreeSite; 9] = [
    FreeSite {
        pool: "Building",
        at: 0x51f_2cf2,
        reg: Reg::Rcx,
        code: PUSH_10,
        after: AFTER_RCX,
        resume: 0x51f_2d3d,
        tail: &[],
    },
    FreeSite {
        pool: "EntityBatch",
        at: 0x51f_23f2,
        reg: Reg::Rcx,
        code: PUSH_10,
        after: AFTER_RCX,
        resume: 0x51f_243d,
        tail: &[],
    },
    FreeSite {
        pool: "GrassBatch",
        at: 0x95_2332,
        reg: Reg::Rcx,
        code: PUSH_10,
        after: AFTER_RCX,
        resume: 0x95_237d,
        tail: &[],
    },
    FreeSite {
        pool: "component",
        at: 0x54_eaa6,
        reg: Reg::Rcx,
        code: PUSH_15,
        after: b"\x48\x83\x79\x18\x00\x75\x2f",
        resume: 0x54_eae7,
        tail: &[],
    },
    FreeSite {
        pool: "192-byte",
        at: 0x5eb_b924,
        reg: Reg::Rcx,
        code: PUSH_15,
        after: AFTER_RCX,
        resume: 0x5eb_b965,
        tail: &[],
    },
    FreeSite {
        pool: "192-byte",
        at: 0x51f_2836,
        reg: Reg::R9,
        code: b"\xf0\x41\xff\x49\x10\x41\x89\xd2\x44\x21\xfa\x41\x21\xea\x49\x8b\x79\x28\x49\x89\xde\
\x4c\x89\xe3\x41\x89\xc4\x49\x89\xc3\x41\x81\xe4\xff\xff\x01\x00\x45\x09\xd4\x44\x89\x24\x97\x49\x89\
\xdc\x4c\x89\xf3\x4d\x21\xe3\x4d\x01\xf3\x49\x09\xd3\xf0\x4d\x0f\xb1\x59\x20\x75\xcb",
        // cmp qword [r9+0x18], 0; mov r14d, 0x20000; je +0x51f276b
        after: b"\x49\x83\x79\x18\x00\x41\xbe\x00\x00\x02\x00\x0f\x84\xe1\xfe\xff\xff",
        resume: 0x51f_276b,
        tail: b"\x41\xbe\x00\x00\x02\x00",
    },
    FreeSite {
        pool: "list node",
        at: 0x51f_27a7,
        reg: Reg::R8,
        code: b"\xf0\x41\xff\x48\x10\x41\x89\xd1\x44\x21\xfa\x41\x21\xe9\x49\x8b\x78\x28\x49\x89\xc2\
\x41\x89\xc3\x41\x81\xe3\xff\xff\x01\x00\x4d\x21\xe2\x49\x01\xda\x45\x09\xcb\x49\x09\xd2\x44\x89\x1c\
\x97\xf0\x4d\x0f\xb1\x50\x20\x75\xd7",
        after: b"\x49\x83\x78\x18\x00\x0f\x85\xbb\x00\x00\x00",
        resume: 0x51f_27e9,
        tail: &[],
    },
    FreeSite {
        pool: "list node",
        at: 0x101_3577,
        reg: Reg::Rcx,
        code: b"\xf0\xff\x49\x10\x41\x89\xd1\x81\xe2\xff\xff\x01\x00\x41\x81\xe1\x00\x00\xfe\xff\x4c\
\x8b\x71\x28\x48\x89\xc3\x89\xc5\x81\xe5\xff\xff\x01\x00\x4c\x21\xd3\x48\x09\xd3\x44\x09\xcd\x4c\x01\
\xdb\x41\x89\x2c\x96\xf0\x48\x0f\xb1\x59\x20\x75\xd9",
        after: b"\x48\x83\x79\x18\x00\x75\x50",
        resume: 0x101_35b9,
        tail: &[],
    },
    FreeSite {
        pool: "list node",
        at: 0x524_8830,
        reg: Reg::Rcx,
        code: b"\xf0\xff\x49\x10\x41\x89\xd0\x44\x21\xda\x45\x21\xc8\x4c\x8b\x59\x28\x49\x89\xc1\x41\
\x89\xc2\x41\x81\xe2\xff\xff\x01\x00\x4d\x21\xe1\x49\x09\xd1\x45\x09\xc2\x4d\x01\xe9\x45\x89\x14\x93\
\xf0\x4c\x0f\xb1\x49\x20\x75\xd7",
        // cmp qword [rcx+0x18], 0; mov rax, [rsp+0x28]; mov edx, r15d; jne
        after: b"\x48\x83\x79\x18\x00\x48\x8b\x44\x24\x28\x44\x89\xfa\x75\x39",
        resume: 0x524_8875,
        tail: b"\x48\x8b\x44\x24\x28\x44\x89\xfa",
    },
];

/// +0x189080, `release(pool, item)`: counts the item's pages out of use. The
/// sites call it after their push if the pool counts (+0x18 not null).
pub const PAGE_RELEASE: (u32, &[u8]) = (
    0x18_9080,
    b"\x41\x57\x41\x56\x56\x57\x53\x48\x83\xec\x20\x48\x89\xd7\x48\x2b\x39\x8b\x41\x08\x4c\x8d\x74\x38",
);

/// The title's pool at an address.
#[derive(Debug, Clone, Copy)]
struct Pool(usize);

impl Pool {
    /// # Safety
    /// `at` is a pool of the title's, its layout as above, alive for as long
    /// as the value is used.
    unsafe fn at(at: usize) -> Pool {
        Pool(at)
    }

    fn u32_at(self, offset: usize) -> &'static AtomicU32 {
        // SAFETY: a field of a live pool (`Pool::at`).
        unsafe { &*((self.0 + offset) as *const AtomicU32) }
    }

    fn u64_at(self, offset: usize) -> &'static AtomicU64 {
        // SAFETY: a field of a live pool (`Pool::at`).
        unsafe { &*((self.0 + offset) as *const AtomicU64) }
    }

    fn storage(self) -> u64 {
        self.u64_at(0).load(Ordering::Relaxed)
    }

    fn item_size(self) -> u32 {
        self.u32_at(8).load(Ordering::Relaxed)
    }

    fn slots(self) -> u32 {
        self.u32_at(0xc).load(Ordering::Relaxed)
    }

    fn live(self) -> u32 {
        self.u32_at(0x10).load(Ordering::Relaxed)
    }

    fn counts_pages(self) -> bool {
        self.u64_at(0x18).load(Ordering::Relaxed) != 0
    }

    fn head(self) -> &'static AtomicU64 {
        self.u64_at(0x20)
    }

    fn next_array(self) -> u64 {
        self.u64_at(0x28).load(Ordering::Relaxed)
    }

    fn next(self, slot: u32) -> &'static AtomicU32 {
        // SAFETY: next[] has a u32 for each slot the title frees.
        unsafe { &*((self.next_array() + u64::from(slot) * 4) as *const AtomicU32) }
    }

    fn item(self, slot: u32) -> u64 {
        self.storage() + u64::from(slot) * u64::from(self.item_size())
    }

    /// Puts a queued slot back on the free list as the title's push does:
    /// its next[] keeps its generation and points at the head, and the head,
    /// its tag counted up, at it. False, and nothing done, if its next[] is
    /// not what we left there (the pool was made again meanwhile).
    fn pass_on(self, held: Held) -> bool {
        let next = self.next(held.slot);
        if next.load(Ordering::Acquire) != held.mark {
            return false;
        }
        let mut head = self.head().load(Ordering::Acquire);
        loop {
            next.store(
                (held.mark & !SLOT) | (head as u32 & SLOT),
                Ordering::Release,
            );
            let new = (head & !0xffff_ffff).wrapping_add(1 << 32) | u64::from(held.slot);
            match self
                .head()
                .compare_exchange(head, new, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return true,
                Err(now) => head = now,
            }
        }
    }
}

/// A freed slot held back, and the next[] it has meanwhile.
#[derive(Debug, Clone, Copy)]
struct Held {
    slot: u32,
    mark: u32,
}

/// What a pool holds back.
#[derive(Debug)]
struct Queue {
    pool: usize,
    name: &'static str,
    /// The pool's storage and next[] when queued into: another means it was
    /// made again, and what we hold is gone.
    made: (u64, u64),
    held: VecDeque<Held>,
    /// Items the watcher passed on, whose pages a title thread still releases.
    pages_due: Vec<u64>,
    passed: u64,
    lost: u64,
}

static QUEUES: Mutex<Vec<Queue>> = Mutex::new(Vec::new());
static DELAY: AtomicU32 = AtomicU32::new(0);

/// The queues, for the watcher.
fn queues() -> MutexGuard<'static, Vec<Queue>> {
    QUEUES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How often a free tries for the queues before it goes on without them.
const TRIES: u32 = 1000;

/// A lock for a title thread: `None` if another holds it far longer than a
/// free takes. A thread the title suspended while holding it must not stop
/// the one that suspended it.
fn lock_briefly<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    for _ in 0..TRIES {
        match mutex.try_lock() {
            Ok(guard) => return Some(guard),
            Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
        }
    }
    None
}

/// The queue of `pool`, emptied if the pool was made again.
fn queue<'a>(queues: &'a mut Vec<Queue>, pool: Pool, name: &'static str) -> &'a mut Queue {
    let made = (pool.storage(), pool.next_array());
    let i = match queues.iter().position(|q| q.pool == pool.0) {
        Some(i) => i,
        None => {
            queues.push(Queue {
                pool: pool.0,
                name,
                made,
                held: VecDeque::new(),
                pages_due: Vec::new(),
                passed: 0,
                lost: 0,
            });
            queues.len() - 1
        }
    };
    let q = &mut queues[i];
    if q.made != made {
        q.made = made;
        q.held.clear();
        q.pages_due.clear();
    }
    q
}

/// Calls the title's page release for `item`.
fn release_pages(release: usize, pool: Pool, item: u64) {
    // SAFETY: the title's `release(pool, item)`, checked at load, on one of
    // its threads.
    let release: extern "system" fn(usize, u64) = unsafe { std::mem::transmute(release) };
    release(pool.0, item);
}

/// How many slots one call passes on at most; the rest wait for the next.
const BATCH: usize = 8;

/// What our code at a free site calls, on the title's thread: the title freed
/// `entry` (a slot and its next generation) into the pool at `pool`.
/// `release` is the title's page release.
extern "system" fn hold(pool: usize, entry: u32, site: &'static FreeSite, release: usize) {
    // SAFETY: the pool the title is freeing into.
    let pool = unsafe { Pool::at(pool) };
    let held = Held {
        slot: entry & SLOT,
        mark: (entry & !SLOT) | NO_SLOT,
    };
    pool.next(held.slot).store(held.mark, Ordering::Release);
    let mut due = [None; BATCH];
    let mut pages = [None; BATCH];
    if let Some(mut queues) = lock_briefly(&QUEUES) {
        let q = queue(&mut queues, pool, site.pool);
        q.held.push_back(held);
        let keep = keep(pool.slots(), pool.live(), DELAY.load(Ordering::Relaxed));
        for d in &mut due {
            if q.held.len() <= keep {
                break;
            }
            *d = q.held.pop_front();
        }
        for p in &mut pages {
            *p = q.pages_due.pop();
        }
    } else {
        // Straight back on the free list, as the title would have.
        due[0] = Some(held);
    }
    for item in pages.into_iter().flatten() {
        release_pages(release, pool, item);
    }
    let (mut passed, mut lost) = (0, 0);
    for held in due.into_iter().flatten() {
        if pool.pass_on(held) {
            passed += 1;
            if pool.counts_pages() {
                release_pages(release, pool, pool.item(held.slot));
            }
        } else {
            lost += 1;
        }
    }
    // The counts only go into the log: dropped if the queues are busy.
    if passed + lost > 0
        && let Some(mut queues) = lock_briefly(&QUEUES)
        && let Some(q) = queues.iter_mut().find(|q| q.pool == pool.0)
    {
        q.passed += passed;
        q.lost += lost;
    }
}

/// One look at every pool, as frees alone would not catch one running low
/// while nothing is freed: passes on what is over its share. Their pages are
/// left for the next free (the release runs on title threads).
fn pass_low_pools() {
    let delay = DELAY.load(Ordering::Relaxed);
    for q in queues().iter_mut() {
        // SAFETY: a pool a title thread freed into; pools live as long as the
        // title.
        let pool = unsafe { Pool::at(q.pool) };
        if q.made != (pool.storage(), pool.next_array()) {
            continue;
        }
        while q.held.len() > keep(pool.slots(), pool.live(), delay) {
            let Some(held) = q.held.pop_front() else {
                break;
            };
            if pool.pass_on(held) {
                q.passed += 1;
                if pool.counts_pages() {
                    q.pages_due.push(pool.item(held.slot));
                }
            } else {
                q.lost += 1;
            }
        }
    }
}

/// A line for the log about each queue.
fn report() -> Vec<String> {
    queues()
        .iter()
        .map(|q| {
            // SAFETY: a pool a title thread freed into.
            let pool = unsafe { Pool::at(q.pool) };
            format!(
                "pool delay: {} {}/{} live, {} held, {} passed on, {} lost",
                q.name,
                pool.live(),
                pool.slots(),
                q.held.len(),
                q.passed,
                q.lost
            )
        })
        .collect()
}

/// The code a free site jumps to: the `lock dec`, then `hold` with every
/// register the title may still need saved, then on past the page release.
/// `at` is where the code goes, `resume` where the title goes on.
fn stub(
    site: &'static FreeSite,
    release: u64,
    handler: u64,
    at: u64,
    resume: u64,
) -> Option<Vec<u8>> {
    // `lock dec dword [reg+0x10]`: a REX byte for r8 and r9.
    let dec = if site.reg == Reg::Rcx { 4 } else { 5 };
    let mut c = site.code.get(..dec)?.to_vec();
    // push rax, rcx, rdx, r8, r9, r10, r11
    c.extend_from_slice(&[
        0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
    ]);
    // push pool; pop rcx (rdx already holds the entry)
    c.extend_from_slice(match site.reg {
        Reg::Rcx => &[0x51, 0x59],
        Reg::R8 => &[0x41, 0x50, 0x59],
        Reg::R9 => &[0x41, 0x51, 0x59],
    });
    c.extend_from_slice(&[0x49, 0xb8]); // mov r8, site
    c.extend_from_slice(&(std::ptr::from_ref(site) as u64).to_le_bytes());
    c.extend_from_slice(&[0x49, 0xb9]); // mov r9, release
    c.extend_from_slice(&release.to_le_bytes());
    // push rbp; mov rbp, rsp; and rsp, -16; sub rsp, 0x80 (the callee's
    // shadow space and xmm0..5)
    c.extend_from_slice(&[
        0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xe4, 0xf0, 0x48, 0x81, 0xec, 0x80, 0, 0, 0,
    ]);
    let xmm = |c: &mut Vec<u8>, op: u8| {
        for i in 0..6u8 {
            // movups [rsp+0x20+16i], xmmi (11) or back (10)
            c.extend_from_slice(&[0x0f, op, 0x44 | (i << 3), 0x24, 0x20 + 16 * i]);
        }
    };
    xmm(&mut c, 0x11);
    c.extend_from_slice(&[0x48, 0xb8]); // mov rax, hold
    c.extend_from_slice(&handler.to_le_bytes());
    c.extend_from_slice(&[0xff, 0xd0]); // call rax
    xmm(&mut c, 0x10);
    // mov rsp, rbp; pop rbp; pop r11, r10, r9, r8, rdx, rcx, rax
    c.extend_from_slice(&[
        0x48, 0x89, 0xec, 0x5d, 0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58,
    ]);
    c.extend_from_slice(site.tail);
    let next = at + c.len() as u64 + 5;
    let rel = i32::try_from(resume as i64 - next as i64).ok()?;
    c.push(0xe9);
    c.extend_from_slice(&rel.to_le_bytes());
    Some(c)
}

/// Room for one site's code.
const STUB: usize = 0x100;

/// Redirects `sites` of the image mapped at `base` (`size` bytes) to hold
/// freed slots for `delay` more frees, before any title thread runs.
/// `release` is the address of the title's page release. Nothing changes
/// unless every site has the bytes expected.
#[cfg(windows)]
pub fn apply(
    base: u64,
    size: usize,
    sites: &'static [FreeSite],
    release: u64,
    delay: u32,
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
    if !sites
        .iter()
        .all(|s| holds(s.at, s.code) && holds(s.at + s.code.len() as u32, s.after))
    {
        return Err("the title's free code there is not what 1.0.2.1 has");
    }
    let bytes = (sites.len() * STUB).next_multiple_of(0x1000);
    let page = crate::patch::page_near(base, bytes).ok_or("no memory near the image")?;
    let failed = |why| {
        // SAFETY: our pages, not yet jumped to.
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
        Err(why)
    };
    let handler: extern "system" fn(usize, u32, &'static FreeSite, usize) = hold;
    let mut jumps = Vec::new();
    for (i, site) in sites.iter().enumerate() {
        let at = page as u64 + (i * STUB) as u64;
        let resume = base + u64::from(site.resume);
        let Some(code) = stub(site, release, handler as usize as u64, at, resume) else {
            return failed("the title's code is out of our code's reach");
        };
        let Some(mut jump) = crate::masked::jump(base + u64::from(site.at), site.code.len(), at)
        else {
            return failed("our code is out of reach");
        };
        if code.len() > STUB {
            return failed("our code does not fit");
        }
        // Nothing runs the rest of the replaced code; say so loudly if it does.
        jump[5..].fill(0xcc);
        // SAFETY: our own pages, written before they are made executable.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
        jumps.push((site, jump));
    }
    let mut old = 0;
    // SAFETY: our pages.
    unsafe {
        if VirtualProtect(page, bytes, PAGE_EXECUTE_READ, &mut old) == 0 {
            return failed("our code could not be made executable");
        }
        FlushInstructionCache(GetCurrentProcess(), page, bytes);
    }
    DELAY.store(delay, Ordering::Relaxed);
    for (site, jump) in jumps {
        if !crate::patch_code(base, site.at, site.code, &jump) {
            return Err("a free site could not be changed");
        }
    }
    Ok(())
}

/// Applies `VICTORY_POOL_DELAY` to the image mapped at `base` (`size` bytes),
/// before any title thread runs, and says what it did.
#[cfg(windows)]
pub fn apply_asked(base: u64, size: usize) {
    let delay = match parse(std::env::var("VICTORY_POOL_DELAY").ok().as_deref()) {
        Ok(Some(delay)) => delay,
        Ok(None) => return,
        Err(why) => return println!("pool delay     off: {why}"),
    };
    let (at, expected) = PAGE_RELEASE;
    let there = (at as usize + expected.len()) <= size
        // SAFETY: inside the mapped image.
        && unsafe {
            std::slice::from_raw_parts((base + u64::from(at)) as *const u8, expected.len())
        } == expected;
    if !there {
        return println!("pool delay     off: the title's page release is not 1.0.2.1's");
    }
    match apply(base, size, &SITES, base + u64::from(at), delay) {
        Ok(()) => {
            println!(
                "pool delay     freed slots held back for {delay} later frees at {} places",
                SITES.len()
            );
            std::thread::spawn(|| {
                let mut reported = std::time::Instant::now();
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    pass_low_pools();
                    if reported.elapsed() >= std::time::Duration::from_secs(10) {
                        reported = std::time::Instant::now();
                        for line in report() {
                            println!("{line}");
                        }
                    }
                }
            });
        }
        Err(why) => println!("pool delay     off: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_a_delay() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some("0")), Ok(None));
        assert_eq!(parse(Some("1")), Ok(Some(DEFAULT_DELAY)));
        assert_eq!(parse(Some(" 500 ")), Ok(Some(500)));
        assert!(parse(Some("100000")).is_err());
        assert!(parse(Some("-1")).is_err());
    }

    #[test]
    fn a_title_thread_does_not_wait_on_a_held_lock() {
        let mutex = Mutex::new(5);
        assert_eq!(lock_briefly(&mutex).map(|g| *g), Some(5));
        let held = mutex.lock().unwrap();
        assert!(lock_briefly(&mutex).is_none());
        drop(held);
        assert!(lock_briefly(&mutex).is_some());
    }

    #[test]
    fn a_pool_running_low_holds_less() {
        assert_eq!(keep(45_000, 0, 2048), 2048);
        // 5,625 is an eighth: 6,000 free keeps 375, 5,625 and less nothing.
        assert_eq!(keep(45_000, 39_000, 2048), 375);
        assert_eq!(keep(45_000, 39_375, 2048), 0);
        assert_eq!(keep(45_000, 45_000, 2048), 0);
        assert_eq!(keep(45_000, 50_000, 2048), 0);
    }

    #[test]
    fn each_site_is_a_count_and_a_push_into_its_pool() {
        for s in &SITES {
            let dec: &[u8] = match s.reg {
                Reg::Rcx => &[0xf0, 0xff, 0x49, 0x10],
                Reg::R8 => &[0xf0, 0x41, 0xff, 0x48, 0x10],
                Reg::R9 => &[0xf0, 0x41, 0xff, 0x49, 0x10],
            };
            assert_eq!(&s.code[..dec.len()], dec, "{:#x}", s.at);
            // ... lock cmpxchg [reg+0x20], r ; jne back into the loop
            let n = s.code.len();
            assert_eq!(s.code[n - 2], 0x75);
            let back = i64::from(s.code[n - 1] as i8);
            assert!((dec.len() as i64..n as i64).contains(&(n as i64 + back)));
            // f0 REX 0f b1 modrm 20: the head of the pool in its register.
            let (rex, modrm) = (s.code[n - 7], s.code[n - 4]);
            assert_eq!(s.code[n - 8], 0xf0);
            assert_eq!(rex & 0xf0, 0x40);
            assert_eq!(s.code[n - 6..n - 4], [0x0f, 0xb1]);
            assert_eq!(modrm >> 6, 1, "reg + disp8");
            let pool = match s.reg {
                Reg::Rcx => 1,
                Reg::R8 => 8,
                Reg::R9 => 9,
            };
            assert_eq!((modrm & 7) | ((rex & 1) << 3), pool, "{:#x}", s.at);
            assert_eq!(s.code[n - 3], 0x20);
            // cmp qword [reg+0x18], 0 comes next, and what the stub runs of
            // it is its part before the jump.
            assert_eq!(s.after[3..5], [0x18, 0x00], "{:#x}", s.at);
            assert!(s.tail.is_empty() || s.after[5..].starts_with(s.tail));
            // Resumes after what follows unless that jumps away.
            let past = s.at + (n + s.after.len()) as u32;
            if s.tail.is_empty() {
                assert!(s.resume >= past, "{:#x}", s.at);
            }
        }
        // +0x51f2879 `je` +0x51f276b.
        let s = &SITES[5];
        let end = i64::from(s.at) + (s.code.len() + s.after.len()) as i64;
        let rel = i32::from_le_bytes(s.after[s.after.len() - 4..].try_into().unwrap());
        assert_eq!(end + i64::from(rel), i64::from(s.resume));
    }

    #[cfg(windows)]
    mod run {
        use super::super::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };

        /// A fake title pool with 64 slots of 32 bytes, slot 5 at the head of
        /// its free list.
        #[repr(C)]
        struct Fake {
            storage: u64,
            item_size: u32,
            slots: u32,
            live: AtomicU32,
            pad: u32,
            pages: u64,
            head: AtomicU64,
            next: u64,
            mask: u32,
        }

        const TAG: u64 = 3 << 32;

        fn fake(pages: u64) -> (&'static Fake, &'static [AtomicU32]) {
            let storage = Box::leak(vec![0u8; 64 * 32].into_boxed_slice());
            let next: &'static [AtomicU32] =
                Box::leak((0..64).map(|_| AtomicU32::new(0x1_ffff)).collect());
            next[5].store(0x1_fffe, Ordering::Relaxed);
            let pool = Box::leak(Box::new(Fake {
                storage: storage.as_ptr() as u64,
                item_size: 32,
                slots: 64,
                live: AtomicU32::new(20),
                pad: 0,
                pages,
                head: AtomicU64::new(TAG | 5),
                next: next.as_ptr() as u64,
                mask: 0x1_ffff,
            }));
            (pool, next)
        }

        const RAX: usize = 0;
        const RCX: usize = 1;
        const RDX: usize = 2;
        const RBX: usize = 3;
        const RBP: usize = 5;
        const R8: usize = 8;
        const R9: usize = 9;
        const R10: usize = 10;
        const R11: usize = 11;
        const R12: usize = 12;
        const R13: usize = 13;
        const R14: usize = 14;
        const R15: usize = 15;
        /// What the harness leaves at [rsp+0x28].
        const CANARY: u64 = 0x5afe_5afe_5afe_5afe;
        const TAGS: u64 = 0xffff_ffff_0000_0000;
        const ONE_TAG: u64 = 1 << 32;

        /// The registers the title's code has at each site, besides the pool,
        /// the entry (rdx) and the head (rax).
        fn title_registers(site: usize) -> Vec<(usize, u64)> {
            match site {
                0..=2 => vec![(R10, ONE_TAG)],
                3 | 4 => vec![(R9, TAGS), (R10, ONE_TAG)],
                5 | 6 => vec![
                    (R15, 0x1_ffff),
                    (RBP, 0xfffe_0000),
                    (RBX, ONE_TAG),
                    (R12, TAGS),
                ],
                7 => vec![(R10, TAGS), (R11, ONE_TAG)],
                _ => vec![
                    (R11, 0x1_ffff),
                    (R9, 0xfffe_0000),
                    (R12, TAGS),
                    (R13, ONE_TAG),
                ],
            }
        }

        fn mov(reg: usize, value: u64) -> Vec<u8> {
            let mut c = vec![0x48 | (reg >> 3) as u8, 0xb8 | (reg & 7) as u8];
            c.extend_from_slice(&value.to_le_bytes());
            c
        }

        fn push(reg: usize) -> Vec<u8> {
            if reg < 8 {
                vec![0x50 | reg as u8]
            } else {
                vec![0x41, 0x50 | (reg - 8) as u8]
            }
        }

        fn pop(reg: usize) -> Vec<u8> {
            let mut c = push(reg);
            *c.last_mut().unwrap() += 8;
            c
        }

        /// Runs a free of `entry` into `pool` through production site `i`'s
        /// bytes, placed in code that sets every register as the title would,
        /// patched to hold for 2 frees if `patched`; returns the registers
        /// set and the registers after.
        fn free(
            i: usize,
            pool: &Fake,
            entry: u32,
            patched: bool,
            release: u64,
        ) -> ([u64; 16], [u64; 16]) {
            let site = SITES[i];
            let mut preset: [u64; 16] =
                std::array::from_fn(|r| 0x1111_0000_0000_0000 * r as u64 + r as u64);
            preset[4] = 0;
            preset[RAX] = pool.head.load(Ordering::SeqCst);
            preset[RDX] = u64::from(entry);
            let reg = match site.reg {
                Reg::Rcx => RCX,
                Reg::R8 => R8,
                Reg::R9 => R9,
            };
            preset[reg] = std::ptr::from_ref(pool) as u64;
            for (r, v) in title_registers(i) {
                preset[r] = v;
            }
            let after: &mut [u64; 16] = Box::leak(Box::new([0; 16]));
            // Saved: rbx, rbp, rsi, rdi, r12..r15; then sub rsp, 0x38.
            let saved = [3, 5, 6, 7, 12, 13, 14, 15];
            let mut c: Vec<u8> = saved.iter().flat_map(|&r| push(r)).collect();
            c.extend_from_slice(&[0x48, 0x83, 0xec, 0x38]);
            c.extend(mov(RAX, CANARY));
            c.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x28]); // mov [rsp+0x28], rax
            for r in (0..16).rev().filter(|&r| r != 4) {
                c.extend(mov(r, preset[r]));
            }
            let at = c.len();
            c.extend_from_slice(site.code);
            if patched {
                c.extend_from_slice(site.after);
            }
            let resume = c.len();
            // Record: push all (rax last, so popped first), then pop into
            // `after` through rax.
            for r in (0..16).rev().filter(|&r| r != 4) {
                c.extend(push(r));
            }
            c.extend(mov(RAX, after.as_ptr() as u64));
            for r in (0..16).filter(|&r| r != 4) {
                c.extend_from_slice(&[0x8f, 0x40, 8 * r as u8]); // pop [rax+8r]
            }
            c.extend_from_slice(&[0x48, 0x83, 0xc4, 0x38]);
            c.extend(saved.iter().rev().flat_map(|&r| pop(r)));
            c.push(0xc3);
            // SAFETY: a fresh page for the code.
            let page = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    0x1000,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            }
            .cast::<u8>();
            assert!(!page.is_null());
            // SAFETY: the page has room.
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), page, c.len()) };
            if patched {
                let here: &'static [FreeSite] = Box::leak(Box::new([FreeSite {
                    at: at as u32,
                    resume: resume as u32,
                    ..site
                }]));
                assert_eq!(apply(page as u64, 0x1000, here, release, 2), Ok(()));
            }
            // SAFETY: the code saves what the system's convention keeps.
            let run: extern "system" fn() = unsafe { std::mem::transmute(page) };
            run();
            (preset, *after)
        }

        fn entry(site: usize, slot: u32) -> u32 {
            let generation = if site < 3 { 0x155 } else { 0x2aaa };
            (generation + slot) << 17 | slot
        }

        #[test]
        fn the_titles_code_pushes_the_freed_slot() {
            for i in 0..SITES.len() {
                let (pool, next) = fake(0);
                let e = entry(i, 7);
                free(i, pool, e, false, 0);
                assert_eq!(pool.head.load(Ordering::SeqCst), (TAG + ONE_TAG) | 7, "{i}");
                assert_eq!(next[7].load(Ordering::SeqCst), (e & !SLOT) | 5, "{i}");
                assert_eq!(pool.live.load(Ordering::SeqCst), 19, "{i}");
            }
        }

        #[test]
        fn our_code_holds_the_slot_and_keeps_the_registers() {
            for i in 0..SITES.len() {
                let (pool, next) = fake(0);
                let e = entry(i, 7);
                let (before, after) = free(i, pool, e, true, 0);
                assert_eq!(pool.head.load(Ordering::SeqCst), TAG | 5, "{i}");
                assert_eq!(next[7].load(Ordering::SeqCst), (e & !SLOT) | NO_SLOT, "{i}");
                assert_eq!(pool.live.load(Ordering::SeqCst), 19, "{i}");
                // What the tail of the site's `after` sets.
                let mut expected = before;
                match i {
                    5 => expected[R14] = 0x2_0000,
                    8 => {
                        expected[RAX] = CANARY;
                        expected[RDX] = before[R15] & 0xffff_ffff;
                    }
                    _ => {}
                }
                for r in (0..16).filter(|&r| r != 4) {
                    assert_eq!(after[r], expected[r], "site {i} register {r}");
                }
                let held = queues()
                    .iter()
                    .find(|q| q.pool == std::ptr::from_ref(pool) as usize)
                    .map(|q| q.held.len());
                assert_eq!(held, Some(1), "{i}");
            }
        }

        static RELEASED: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

        extern "system" fn record(pool: usize, item: u64) {
            RELEASED.lock().unwrap().push((pool, item));
        }

        #[test]
        fn the_oldest_goes_back_after_the_delay_and_then_releases_its_pages() {
            let (pool, next) = fake(1);
            let release: extern "system" fn(usize, u64) = record;
            let release = release as usize as u64;
            for slot in [7, 8] {
                free(0, pool, entry(0, slot), true, release);
            }
            assert_eq!(pool.head.load(Ordering::SeqCst), TAG | 5);
            free(0, pool, entry(0, 9), true, release);
            assert_eq!(pool.head.load(Ordering::SeqCst), (TAG + ONE_TAG) | 7);
            assert_eq!(next[7].load(Ordering::SeqCst), (entry(0, 7) & !SLOT) | 5);
            assert_eq!(
                next[8].load(Ordering::SeqCst),
                (entry(0, 8) & !SLOT) | NO_SLOT
            );
            let own = std::ptr::from_ref(pool) as usize;
            let released: Vec<_> = RELEASED
                .lock()
                .unwrap()
                .iter()
                .filter(|(p, _)| *p == own)
                .copied()
                .collect();
            assert_eq!(released, [(own, pool.storage + 7 * 32)]);
        }

        #[test]
        fn a_slot_rewritten_while_held_is_not_listed() {
            let (pool, next) = fake(0);
            free(0, pool, entry(0, 7), true, 0);
            next[7].store(8, Ordering::SeqCst);
            for slot in [8, 9] {
                free(0, pool, entry(0, slot), true, 0);
            }
            assert_eq!(pool.head.load(Ordering::SeqCst), TAG | 5);
            assert_eq!(next[7].load(Ordering::SeqCst), 8);
        }

        #[test]
        fn a_pool_running_low_gets_its_slots_back() {
            let (pool, next) = fake(0);
            free(0, pool, entry(0, 7), true, 0);
            // 64 slots, 56 live: an eighth free, nothing to hold.
            pool.live.store(56, Ordering::SeqCst);
            pass_low_pools();
            assert_eq!(pool.head.load(Ordering::SeqCst), (TAG + ONE_TAG) | 7);
            assert_eq!(next[7].load(Ordering::SeqCst), (entry(0, 7) & !SLOT) | 5);
        }

        #[test]
        fn sites_that_differ_are_left_alone() {
            let image = Box::leak(vec![0x90u8; 0x1000].into_boxed_slice());
            assert!(apply(image.as_ptr() as u64, image.len(), &SITES, 0, 2).is_err());
            assert!(image.iter().all(|&b| b == 0x90));
        }
    }
}
