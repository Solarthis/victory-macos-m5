//! Larger entity pools for retail 1.0.2.1 (`VICTORY_POOL_SCALE`), patched
//! at load, each place compared byte for byte first.
//!
//! The opening cutscene's prestream creates more entities than the console's
//! pools hold when the host runs it at about a frame a second: the building
//! pool fills (22,500 on Series S) and the title stops on the allocator's
//! `int3` (`+0x5149aec`, `+0x63966f`). The need is a burst: with larger
//! pools it peaks about a quarter over the console's size and drains once
//! the cutscene is over (Marvisak/VIctory#698, lhnizdo's runs, whose
//! findings on which pools and places this follows).
//!
//! Two things in the image change:
//!
//! - **Pool sizes.** Every pool asks the title's configuration for its size
//!   by name hash (`+0x50cef40`: table, buckets, hash, default). The
//!   function's way out (`+0x50cef6e`, `mov eax, r9d; ret`) goes through our
//!   code, which multiplies the answer for [`POOLS`], each up to its most.
//!   Only `eax` and the flags change, which the function changes anyway.
//! - **The pool arena.** The pools' storage comes from one region whose size
//!   is a constant in the table of the title's memory regions (`+0x6186280`
//!   Series S, `+0x61862d0` Series X). It had 3 MB left on Series S where
//!   looked at, so both grow by [`ARENA_EXTRA`].

/// The pools grown, by name hash (`joaat`), each with the most slots it may
/// get. In order: `Building`, `Object`, `EntityBatch` (the crash report's
/// `INSTANCE_LIST`, full at 45,000 while the prestream is stuck; kept in 16
/// bits, as nothing shows its indices are wider), `GrassBatch`, the
/// per-entity component pool (global `+0x98d79a8`), the 192-byte pool that
/// runs out next (global `+0x8fe1078`) and its 16-byte list nodes (global
/// `+0x8fe1088`).
pub const POOLS: [(u32, u32); 7] = [
    (0x5411_e15c, MAX_SLOTS),
    (0x3995_8261, MAX_SLOTS),
    (0x5817_ce07, 0xffff),
    (0xe0b5_0aa6, 0xffff),
    (0x3f67_8dcf, MAX_SLOTS),
    (0x0ba8_8904, MAX_SLOTS),
    (0xc12c_9884, MAX_SLOTS),
];

/// A pool's slot indices are 17 bits.
pub const MAX_SLOTS: u32 = 0x1_fff0;

/// How much larger each pool arena is made.
pub const ARENA_EXTRA: u64 = 96 << 20;

const LOOKUP: u32 = 0x50c_ef40;
/// The lookup's start: `test edx, edx; je`.
const LOOKUP_START: [u8; 3] = [0x85, 0xd2, 0x74];
const LOOKUP_END: u32 = 0x50c_ef6e;
/// `mov eax, r9d; ret`, then padding.
const END_BYTES: [u8; 5] = [0x44, 0x89, 0xc8, 0xc3, 0xcc];
/// The pool arena's size, per console.
const ARENAS: [(u32, u64); 2] = [(0x618_6280, 0x1020_0000), (0x618_62d0, 0x2540_0000)];

/// The factor `VICTORY_POOL_SCALE` asks for: 2 to 8; `default` without it;
/// `None` for no change (0, 1 or anything else).
pub fn factor(value: Option<&str>, default: Option<u8>) -> Option<u8> {
    match value {
        None => default,
        Some(v) => v.trim().parse().ok().filter(|f| (2..=8).contains(f)),
    }
}

/// The code the lookup ends in: `eax` = `r9d`, times `factor` up to the
/// pool's own most when `r8d` names one of [`POOLS`]; then return.
pub fn stub(factor: u8) -> Vec<u8> {
    let mut c = vec![0x44, 0x89, 0xc8]; // mov eax, r9d
    for (hash, most) in POOLS {
        c.extend_from_slice(&[0x41, 0x81, 0xf8]); // cmp r8d, hash
        c.extend_from_slice(&hash.to_le_bytes());
        c.extend_from_slice(&[0x75, 0x10]); // jne past this pool's 16 bytes
        c.extend_from_slice(&[0x6b, 0xc0, factor]); // imul eax, eax, factor
        c.push(0x3d); // cmp eax, most
        c.extend_from_slice(&most.to_le_bytes());
        c.extend_from_slice(&[0x76, 0x05]); // jbe ret
        c.push(0xb8); // mov eax, most
        c.extend_from_slice(&most.to_le_bytes());
        c.push(0xc3); // ret
    }
    c.push(0xc3); // ret
    c
}

/// Grows the pools of the image mapped at `base` (`size` bytes) by
/// `factor`, before any title thread runs. The image must be retail
/// 1.0.2.1; nothing changes unless every place has the bytes expected.
#[cfg(windows)]
pub fn grow(base: u64, size: usize, factor: u8) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let holds = |rva: u32, bytes: &[u8]| {
        (rva as usize + bytes.len()) <= size
            // SAFETY: inside the mapped image.
            && unsafe {
                std::slice::from_raw_parts((base + u64::from(rva)) as *const u8, bytes.len())
            } == bytes
    };
    if !holds(LOOKUP, &LOOKUP_START)
        || !holds(LOOKUP_END, &END_BYTES)
        || !ARENAS.iter().all(|&(rva, n)| holds(rva, &n.to_le_bytes()))
    {
        return Err("the image is not the one this knows");
    }
    let code = stub(factor);
    // A page within reach of a rel32 jump, below the image.
    let mut page = std::ptr::null_mut();
    for step in 1..2048u64 {
        let Some(want) = base.checked_sub(step << 20) else {
            break;
        };
        // SAFETY: a plain reservation at a hint; failure returns null.
        page = unsafe {
            VirtualAlloc(
                want as *const _,
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if !page.is_null() {
            break;
        }
    }
    if page.is_null() {
        return Err("no memory near the image");
    }
    let site = base + u64::from(LOOKUP_END);
    let Some(jump) = crate::masked::jump(site, END_BYTES.len(), page as u64) else {
        // SAFETY: our page, not used.
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
        return Err("our code is out of reach");
    };
    let mut old = 0;
    // SAFETY: our own page, written before it is made executable.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast::<u8>(), code.len());
        if VirtualProtect(page, 0x1000, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err("our code could not be made executable");
        }
        FlushInstructionCache(GetCurrentProcess(), page, code.len());
    }
    // The arenas first: larger arenas with the console's pools are harmless,
    // larger pools in the console's arena are not.
    for (rva, n) in ARENAS {
        if !crate::patch_code(
            base,
            rva,
            &n.to_le_bytes(),
            &(n + ARENA_EXTRA).to_le_bytes(),
        ) {
            return Err("a pool arena's size could not be changed");
        }
    }
    if !crate::patch_code(base, LOOKUP_END, &END_BYTES, &jump) {
        return Err("the size lookup could not be changed");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_factor_comes_from_the_variable_or_the_default() {
        assert_eq!(factor(None, Some(2)), Some(2));
        assert_eq!(factor(None, None), None);
        assert_eq!(factor(Some("3"), None), Some(3));
        assert_eq!(factor(Some("1"), Some(2)), None);
        assert_eq!(factor(Some("0"), Some(2)), None);
        assert_eq!(factor(Some("9"), Some(2)), None);
    }

    #[cfg(windows)]
    #[test]
    fn the_code_multiplies_only_the_chosen_pools() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        // SAFETY: a fresh page we write and run.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        assert!(!page.is_null());
        let code = stub(3);
        // SAFETY: the page has room.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len()) };
        // The arguments as the lookup holds them: rcx, edx, r8d, r9d.
        // SAFETY: the code follows the system's convention.
        let run: extern "system" fn(u64, u32, u32, u32) -> u32 =
            unsafe { std::mem::transmute(page) };
        for (hash, most) in POOLS {
            assert_eq!(run(0, 0, hash, 9_000), 27_000, "{hash:#x}");
            assert_eq!(run(0, 0, hash, 90_000), most, "{hash:#x}");
        }
        assert_eq!(run(0, 0, 0x1234_5678, 22_500), 22_500);
    }
}
