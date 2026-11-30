//! `clzero` loops made native at load (`VICTORY_PATCH_CLZERO=1`, off by
//! default).
//!
//! Console CPUs are Zen 2 and the title clears memory a cache line at a time
//! with `clzero`, which Rosetta (and Intel) lack: every loop around it is an
//! illegal instruction exception, done whole by the crash handler (`crash.rs`,
//! `clzero`). Boot dc-3 counted 1,930-2,320 of those loops a world frame on
//! the title's threads, each an exception through Wine (Leonida measured ~75
//! us for one).
//!
//! The two loop shapes the handler knows are found in the image's code, and
//! each becomes a jump to a stub of its own that runs the same loop with the
//! `clzero` replaced by eight 8-byte stores of zero (`rax` 64-byte aligned,
//! as the title's are) or, for an unaligned `rax`, by the `clzero` itself,
//! which traps as before. Registers and flags end as the loop's last pass
//! leaves them; the loop's compare and branch stay where they were, so code
//! entering the loop there still runs it.
//!
//! ```text
//! top: clzero                 top: mov rax, a
//!      add rax, 0x40               add a, 0x40
//!      cmp rax, b                  clzero
//!      jb  top                     cmp a, b
//!                                  jb  top
//! ```
//!
//! The bytes before the compare (7 and 10) become the jump and `int3`s. A
//! loop is kept as it is if a direct jump nearby lands inside those bytes.

// The patching itself is Windows-only; the decoding is tested everywhere.
#![cfg_attr(not(windows), allow(dead_code))]

/// A `clzero` loop's shape (see the module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// `clzero; add rax, 0x40; cmp rax, b; jb top` (12 bytes).
    Rax,
    /// `mov rax, a; add a, 0x40; clzero; cmp a, b; jb top` (15 bytes).
    Copied,
}

impl Shape {
    /// The loop's bytes.
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Rax => 12,
            Self::Copied => 15,
        }
    }

    /// Its bytes before the compare: what the jump to the stub replaces.
    pub(crate) fn replaced(self) -> usize {
        match self {
            Self::Rax => 7,
            Self::Copied => 10,
        }
    }
}

/// `cmp rm, reg` between 64-bit registers (`REX.W 39 /r`): (`rm`, `reg`).
fn compare_registers(code: &[u8]) -> Option<(u8, u8)> {
    let &[rex @ 0x48..=0x4f, 0x39, modrm] = code else {
        return None;
    };
    (modrm >> 6 == 3).then_some((modrm & 7 | (rex & 1) << 3, (modrm >> 3) & 7 | (rex & 4) << 1))
}

const RAX: u8 = 0;
const RSP: u8 = 4;

/// The loop whose first byte is `code[0]`, if one is, as the crash handler
/// reads them (and neither register `rsp`).
pub(crate) fn loop_at(code: &[u8]) -> Option<Shape> {
    if let [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, c0, c1, c2, 0x72, 0xf4, ..] = *code
        && let Some((RAX, limit)) = compare_registers(&[c0, c1, c2])
        && limit != RAX
        && limit != RSP
    {
        return Some(Shape::Rax);
    }
    if let [rex @ (0x48 | 0x4c), 0x89, load, add_rex @ (0x48 | 0x49), 0x83, add, 0x40, 0x0f, 0x01, 0xfc, c0, c1, c2, 0x72, 0xf1, ..] =
        *code
        && let Some((a, b)) = compare_registers(&[c0, c1, c2])
        && load & 0xc7 == 0xc0
        && a == (load >> 3) & 7 | (rex & 4) << 1
        && add & 0xf8 == 0xc0
        && a == add & 7 | (add_rex & 1) << 3
        && ![RAX, RSP].contains(&a)
        && ![RAX, RSP].contains(&b)
    {
        return Some(Shape::Copied);
    }
    None
}

/// Every loop in `code`: its offset and shape.
pub(crate) fn loop_sites(code: &[u8]) -> Vec<(usize, Shape)> {
    (0..code.len())
        .filter(|&at| matches!(code[at], 0x0f | 0x48 | 0x4c))
        .filter_map(|at| Some((at, loop_at(&code[at..(at + 15).min(code.len())])?)))
        .collect()
}

/// Whether a direct jump in `code`, read at any byte (a false match only
/// keeps a loop as it is), lands in `from + 1..to`: rel8 jumps from 130
/// bytes around, rel32 ones from 64 KiB around. Calls are not looked for:
/// none lands inside a loop, and bytes read as one gave the only false
/// match in the title's image (`e8 e9 48 ff ff`, "into" a `mov`).
pub(crate) fn lands_inside(code: &[u8], from: usize, to: usize) -> bool {
    let inside = |target: i64| target > from as i64 && target < to as i64;
    let near = from.saturating_sub(130)..(to + 130).min(code.len());
    for i in near {
        if matches!(code[i], 0x70..=0x7f | 0xe0..=0xe3 | 0xeb)
            && let Some(&rel) = code.get(i + 1)
            && inside((i + 2) as i64 + i64::from(rel as i8))
        {
            return true;
        }
    }
    let far = from.saturating_sub(1 << 16)..(to + (1 << 16)).min(code.len());
    for i in far {
        let op = match code[i] {
            0xe9 => 1,
            0x0f if code.get(i + 1).is_some_and(|b| (0x80..=0x8f).contains(b)) => 2,
            _ => continue,
        };
        let Some(rel) = code.get(i + op..i + op + 4) else {
            continue;
        };
        let rel = i32::from_le_bytes([rel[0], rel[1], rel[2], rel[3]]);
        if inside((i + op + 4) as i64 + i64::from(rel)) {
            return true;
        }
    }
    false
}

/// The stub of a loop of `shape` whose bytes are `code` (from its top),
/// its first byte at `at`, ending with a jump to `back` (the loop's end).
pub(crate) fn stub(shape: Shape, code: &[u8], at: u64, back: u64) -> Option<Vec<u8>> {
    let code = code.get(..shape.len())?;
    let mut c = Vec::with_capacity(96);
    if shape == Shape::Copied {
        // mov rax, a; add a, 0x40
        c.extend_from_slice(&code[..7]);
    }
    // test al, 63; jnz slow
    c.extend_from_slice(&[0xa8, 0x3f, 0x75, 0]);
    let jnz = c.len() - 2;
    // mov qword [rax + d], 0 for each 8 bytes of the line.
    c.extend_from_slice(&[0x48, 0xc7, 0x00, 0, 0, 0, 0]);
    for d in (8u8..64).step_by(8) {
        c.extend_from_slice(&[0x48, 0xc7, 0x40, d, 0, 0, 0, 0]);
    }
    // jmp over the clzero
    c.extend_from_slice(&[0xeb, 0x03]);
    c[jnz + 1] = u8::try_from(c.len() - (jnz + 2)).ok()?;
    // slow: clzero (traps; the handler zeroes the line and goes on)
    c.extend_from_slice(&[0x0f, 0x01, 0xfc]);
    match shape {
        // add rax, 0x40; cmp rax, b
        Shape::Rax => c.extend_from_slice(&code[3..10]),
        // cmp a, b
        Shape::Copied => c.extend_from_slice(&code[10..13]),
    }
    // jb top
    let rel = i8::try_from(-(c.len() as i64 + 2)).ok()?;
    c.extend_from_slice(&[0x72, rel as u8]);
    // jmp back
    let end = (at as i64).checked_add(c.len() as i64 + 5)?;
    let rel = i32::try_from(back as i64 - end).ok()?;
    c.push(0xe9);
    c.extend_from_slice(&rel.to_le_bytes());
    Some(c)
}

/// The bytes that replace a loop of `shape` at `site`: a jump to its stub
/// at `stub`, `int3` to the compare.
pub(crate) fn site_jump(shape: Shape, site: u64, stub: u64) -> Option<Vec<u8>> {
    let rel = i32::try_from(stub as i64 - (site as i64 + 5)).ok()?;
    let mut j = vec![0xe9];
    j.extend_from_slice(&rel.to_le_bytes());
    j.resize(shape.replaced(), 0xcc);
    Some(j)
}

/// What [`patch_loops`] did: loops found, made native, kept as they are
/// (a branch lands inside them, or no stub reaches).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Patched {
    pub found: usize,
    pub native: usize,
    pub kept: usize,
}

/// Memory for stubs near `near` (within a rel32 jump), executable once
/// [`Pool::seal`]ed.
#[cfg(windows)]
struct Pool {
    start: u64,
    size: usize,
    used: usize,
}

#[cfg(windows)]
impl Pool {
    fn near(near: u64, size: usize) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // Below the image, where the other stub pools also go (each takes the
        // first free place it finds), within reach of rel32.
        for step in 16..1900u64 {
            let want = near.checked_sub(step << 20)?;
            // SAFETY: a plain reservation of free address space.
            let p = unsafe { VirtualAlloc(want as *const _, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if !p.is_null() {
                return Some(Self { start: p as u64, size, used: 0 });
            }
        }
        None
    }

    /// Room for `n` bytes: where they go.
    fn take(&mut self, n: usize) -> Option<u64> {
        (self.used + n <= self.size).then(|| {
            let at = self.start + self.used as u64;
            self.used = (self.used + n + 15) & !15;
            at
        })
    }

    fn seal(&self) {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        let mut old = 0;
        // SAFETY: our pool.
        unsafe { VirtualProtect(self.start as *const _, self.size, PAGE_EXECUTE_READ, &mut old) };
    }
}

/// Makes every loop in the `len` bytes of code at `start` native (see the
/// module), with stubs from `pool`. Before any thread runs that code. Every
/// site is decided from the code as it was, then written.
#[cfg(windows)]
fn patch_range(start: u64, len: usize, pool: &mut Pool, done: &mut Patched) {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    // The sites, their stubs and where those go.
    let mut plans: Vec<(u64, Vec<u8>, u64, Vec<u8>)> = Vec::new();
    {
        // SAFETY: mapped, readable code, not written while this lives.
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        for (at, shape) in loop_sites(code) {
            done.found += 1;
            let site = start + at as u64;
            let back = site + shape.len() as u64;
            if lands_inside(code, at, at + shape.replaced()) {
                done.kept += 1;
                continue;
            }
            // The stub's length does not depend on where it goes.
            let planned = stub(shape, &code[at..], pool.start, pool.start)
                .and_then(|s| pool.take(s.len()))
                .and_then(|to| Some((stub(shape, &code[at..], to, back)?, to, site_jump(shape, site, to)?)));
            match planned {
                Some((s, to, jump)) => plans.push((site, s, to, jump)),
                None => done.kept += 1,
            }
        }
    }
    for (site, s, to, jump) in plans {
        let mut old = 0;
        // SAFETY: the pool is ours and writable; the site is the image's
        // code, writable for the moment of the write.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), to as *mut u8, s.len());
            if VirtualProtect(site as *const _, jump.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                done.kept += 1;
                continue;
            }
            std::ptr::copy_nonoverlapping(jump.as_ptr(), site as *mut u8, jump.len());
            VirtualProtect(site as *const _, jump.len(), old, &mut old);
        }
        done.native += 1;
    }
}

/// Makes the `clzero` loops of the image mapped at `base` native (see the
/// module). Before any title thread runs.
#[cfg(windows)]
pub fn patch_loops(base: u64, info: &victory_pe::ImageInfo) -> Patched {
    use victory_pe::layout::section_flags::MEM_EXECUTE;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = Patched::default();
    let sections: Vec<(u64, usize)> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & MEM_EXECUTE != 0)
        .map(|s| (base + u64::from(s.rva), s.virtual_size.min(s.file_size) as usize))
        .collect();
    let found: usize = sections
        .iter()
        .map(|&(start, len)| {
            // SAFETY: mapped, readable code.
            let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
            loop_sites(code).len()
        })
        .sum();
    if found == 0 {
        return done;
    }
    let Some(mut pool) = Pool::near(base, (found * 96).next_multiple_of(1 << 16)) else {
        tracing::warn!("no memory near the image for clzero loop stubs");
        return Patched { found, native: 0, kept: found };
    };
    for (start, len) in sections {
        patch_range(start, len, &mut pool, &mut done);
    }
    pool.seal();
    // SAFETY: flushes the whole instruction cache of our process.
    unsafe { FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0) };
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAX_LOOP: [u8; 12] = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4];
    const COPIED_LOOP: [u8; 15] = [
        0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc, 0x4c, 0x39, 0xc2, 0x72, 0xf1,
    ];

    #[test]
    fn loops_are_found_by_their_shape() {
        assert_eq!(loop_at(&RAX_LOOP), Some(Shape::Rax));
        assert_eq!(loop_at(&COPIED_LOOP), Some(Shape::Copied));
        // Not a loop: another branch, another step, rax as the limit.
        let mut other = RAX_LOOP;
        other[11] = 0xf0;
        assert_eq!(loop_at(&other), None);
        let mut other = RAX_LOOP;
        other[6] = 0x80;
        assert_eq!(loop_at(&other), None);
        // cmp rax, rax
        assert_eq!(loop_at(&[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc0, 0x72, 0xf4]), None);
        // mov rax, rdx; add rcx (not rdx), 0x40
        let mut other = COPIED_LOOP;
        other[5] = 0xc1;
        assert_eq!(loop_at(&other), None);
        let mut code = vec![0x90; 40];
        code[3..15].copy_from_slice(&RAX_LOOP);
        code[20..35].copy_from_slice(&COPIED_LOOP);
        assert_eq!(loop_sites(&code), [(3, Shape::Rax), (20, Shape::Copied)]);
        // Cut short at the end of the code: nothing.
        assert!(loop_sites(&COPIED_LOOP[..14]).is_empty());
    }

    #[test]
    fn a_branch_into_the_replaced_bytes_keeps_the_loop() {
        let mut code = vec![0x90; 64];
        code[20..32].copy_from_slice(&RAX_LOOP);
        assert!(!lands_inside(&code, 20, 27), "its own jb lands on its top");
        // jmp rel8 from 10 to 23 (inside), then to 20 (the top: fine).
        code[10] = 0xeb;
        code[11] = 11;
        assert!(lands_inside(&code, 20, 27));
        code[11] = 8;
        assert!(!lands_inside(&code, 20, 27));
        // A call rel32 from 40 to 25 is no branch into the loop; a jmp is.
        code[40..45].copy_from_slice(&[0xe8, 0xec, 0xff, 0xff, 0xff]);
        assert!(!lands_inside(&code, 20, 27));
        code[40] = 0xe9;
        assert!(lands_inside(&code, 20, 27));
    }

    /// Stub bytes, by piece, for both shapes.
    #[test]
    fn stubs_run_the_loop_and_jump_back() {
        let at = 0x1_0000_0000u64;
        let back = 0x1_0000_9000u64;
        let s = stub(Shape::Rax, &RAX_LOOP, at, back).unwrap();
        assert_eq!(&s[..4], &[0xa8, 0x3f, 0x75, 65]);
        assert_eq!(&s[4..11], &[0x48, 0xc7, 0x00, 0, 0, 0, 0]);
        assert_eq!(&s[59..67], &[0x48, 0xc7, 0x40, 56, 0, 0, 0, 0]);
        assert_eq!(&s[67..72], &[0xeb, 0x03, 0x0f, 0x01, 0xfc]);
        assert_eq!(&s[72..79], &RAX_LOOP[3..10]);
        assert_eq!(&s[79..81], &[0x72, (-81i8) as u8]);
        assert_eq!(s[81], 0xe9);
        let rel = i32::from_le_bytes(s[82..86].try_into().unwrap());
        assert_eq!(at as i64 + 86 + i64::from(rel), back as i64);
        let s = stub(Shape::Copied, &COPIED_LOOP, at, back).unwrap();
        assert_eq!(&s[..7], &COPIED_LOOP[..7]);
        assert_eq!(&s[7..11], &[0xa8, 0x3f, 0x75, 65]);
        assert_eq!(&s[74..79], &[0xeb, 0x03, 0x0f, 0x01, 0xfc]);
        assert_eq!(&s[79..82], &COPIED_LOOP[10..13]);
        assert_eq!(&s[82..84], &[0x72, (-84i8) as u8]);
        assert_eq!(s.len(), 89);
        let j = site_jump(Shape::Copied, 0x1000, 0x2000).unwrap();
        assert_eq!(j, [0xe9, 0xfb, 0x0f, 0, 0, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc]);
        assert_eq!(site_jump(Shape::Rax, 0x1000, 0x2000).unwrap().len(), 7);
        assert!(stub(Shape::Rax, &RAX_LOOP, 0, 1 << 40).is_none(), "out of rel32 reach");
    }

    /// Patched loops run natively and end as the trapped ones do: rax (and
    /// the copied register), flags, the lines zeroed; an unaligned rax goes
    /// through the clzero (and the handler). The loops touch no other
    /// register, so the calls below name only theirs.
    #[cfg(windows)]
    #[test]
    fn patched_loops_end_like_their_last_pass() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        crate::report_crashes();
        const CMP_FLAGS: u64 = 0x8d5;
        let native_compare = |a: u64, b: u64| -> u64 {
            let flags: u64;
            // SAFETY: a compare and a flags read.
            unsafe { std::arch::asm!("cmp {a}, {b}", "pushfq", "pop {f}", a = in(reg) a, b = in(reg) b, f = out(reg) flags) };
            flags & CMP_FLAGS
        };
        // SAFETY: a fresh allocation of ours.
        let code = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as u64;
        assert!(code != 0);
        let mut bytes = vec![0xcc; 0x1000];
        bytes[0x100..0x10c].copy_from_slice(&RAX_LOOP);
        bytes[0x10c] = 0xc3;
        bytes[0x200..0x20f].copy_from_slice(&COPIED_LOOP);
        bytes[0x20f] = 0xc3;
        // SAFETY: our page.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), code as *mut u8, bytes.len()) };
        let mut pool = Pool::near(code, 1 << 16).expect("a pool");
        let mut done = Patched::default();
        patch_range(code, 0x1000, &mut pool, &mut done);
        pool.seal();
        assert_eq!(done, Patched { found: 2, native: 2, kept: 0 });
        // SAFETY: our page.
        assert_eq!(unsafe { *((code + 0x100) as *const u8) }, 0xe9, "the site jumps to its stub");
        #[repr(align(64))]
        struct Lines([u8; 256]);
        let zeroed = |l: &Lines| [0, 64, 128, 192].map(|o| l.0[o..o + 64].iter().all(|&b| b == 0));
        for offset in [0u64, 8] {
            let mut mem = Lines([0xff; 256]);
            let start = mem.0.as_mut_ptr() as u64 + offset;
            let (end, flags): (u64, u64);
            // SAFETY: runs the patched loop over the first two lines of `mem`.
            unsafe {
                std::arch::asm!("call {f}", "pushfq", "pop {fl}", f = in(reg) code + 0x100, fl = out(reg) flags,
                    inout("rax") start => end, in("r10") start + 100)
            };
            assert_eq!(end, start + 128, "offset {offset}");
            assert_eq!(flags & CMP_FLAGS, native_compare(end, start + 100));
            assert_eq!(zeroed(&mem), [true, true, false, false], "offset {offset}");
            let mut mem = Lines([0xff; 256]);
            let start = mem.0.as_mut_ptr() as u64 + offset;
            let (last, next, flags): (u64, u64, u64);
            // SAFETY: runs the patched loop over lines 1 and 2 of `mem`.
            unsafe {
                std::arch::asm!("call {f}", "pushfq", "pop {fl}", f = in(reg) code + 0x200, fl = out(reg) flags,
                    out("rax") last, inout("rdx") start + 64 => next, in("r8") start + 192)
            };
            assert_eq!((last, next), (start + 128, start + 192), "offset {offset}");
            assert_eq!(flags & CMP_FLAGS, native_compare(next, start + 192));
            assert_eq!(zeroed(&mem), [false, true, true, false], "offset {offset}");
        }
        // SAFETY: our page; the pool stays (its stubs are tiny).
        unsafe { VirtualFree(code as *mut _, 0, MEM_RELEASE) };
    }
}
