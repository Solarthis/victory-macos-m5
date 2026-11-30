//! The streaming request lists' time budget for Grand Theft Auto VI
//! 1.0.2.1 (`VICTORY_SRL_BUDGET_US=<microseconds>`, off without it).
//!
//! A streaming request list (SRL) is the recorded list of what a scripted
//! scene needs over its time line; the opening cutscene's is
//! `fbk_stry000_FBK_STRY000_INTRO_min`. Once a frame the title walks the
//! list's window and requests the assets of each entry one by one, reading
//! `QueryPerformanceCounter` between them and stopping once 500 us have gone
//! (image offsets):
//!
//! - +0x227c000 updates a list each frame; +0x227c081 loads the budget
//!   (`vmovss xmm6, [+0x615a2d4]`, 500.0) and three checks compare the
//!   microseconds spent (ticks times `1e6 / frequency`, +0x9e4f5c4) with it.
//! - +0x2287dc0, the request loop for one entry's assets (five callers),
//!   loads the same budget at +0x2287e0e.
//!
//! On a console at 30 frames a second that is 15 ms of requests a second.
//! Under Rosetta, at about a frame a second and with the work itself several
//! times slower, it is under 0.5 ms a second, and the opening's prestream
//! window fills a fraction as fast as designed. Here both loads read our
//! budget instead. `1` is not special: the value is in microseconds,
//! [`RANGE_US`].

use std::ops::RangeInclusive;

use crate::fixed_clock::{Site, replacement};

/// The budgets accepted, in microseconds: the title's own up to 0.2 s.
pub const RANGE_US: RangeInclusive<f32> = 500.0..=200_000.0;

/// `VICTORY_SRL_BUDGET_US`: unset, empty or `0` is off (`Ok(None)`), else
/// the budget in microseconds.
pub fn parse(value: Option<&str>) -> Result<Option<f32>, String> {
    let Some(value) = value.map(str::trim) else {
        return Ok(None);
    };
    match value {
        "" | "0" => Ok(None),
        _ => match value.parse::<f32>() {
            Ok(us) if RANGE_US.contains(&us) => Ok(Some(us)),
            _ => Err(format!(
                "VICTORY_SRL_BUDGET_US={value}: expected microseconds, {} to {}",
                RANGE_US.start(),
                RANGE_US.end()
            )),
        },
    }
}

/// The two loads of the 500 us budget (`vmovss xmm6, [+0x615a2d4]`).
pub const SITES: [Site; 2] = [
    Site {
        at: 0x227_c081,
        expect: &[0xc5, 0xfa, 0x10, 0x35, 0x4b, 0xe2, 0xed, 0x03],
        load: 0,
        opcode: [0xc5, 0xfa, 0x10, 0x35],
    },
    Site {
        at: 0x228_7e0e,
        expect: &[0xc5, 0xfa, 0x10, 0x35, 0xbe, 0x24, 0xed, 0x03],
        load: 0,
        opcode: [0xc5, 0xfa, 0x10, 0x35],
    },
];

/// Makes the image mapped at `base` (`size` bytes) give its streaming
/// request lists `budget` microseconds a frame, before any title thread
/// runs. Nothing changes unless every site has the bytes expected.
#[cfg(windows)]
pub fn apply(base: u64, size: usize, budget: f32) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_READONLY, VirtualFree, VirtualProtect};

    let holds = |site: &Site| {
        (site.at as usize + site.expect.len()) <= size
            // SAFETY: inside the mapped image.
            && unsafe {
                std::slice::from_raw_parts((base + u64::from(site.at)) as *const u8, site.expect.len())
            } == site.expect
    };
    if !SITES.iter().all(holds) {
        return Err("the title's code there is not what 1.0.2.1 has");
    }
    let page = crate::patch::page_near(base, 0x1000).ok_or("no memory near the image")?;
    // SAFETY: our own page, written, then read only.
    unsafe {
        page.cast::<f32>().write(budget);
        let mut old = 0;
        VirtualProtect(page.cast(), 0x1000, PAGE_READONLY, &mut old);
    }
    let patched: Option<Vec<_>> = SITES
        .iter()
        .map(|site| replacement(site, base, page as u64).map(|code| (site, code)))
        .collect();
    let Some(patched) = patched else {
        // SAFETY: our page, nothing reads it yet.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
        return Err("our budget is out of the title code's reach");
    };
    for (site, code) in patched {
        if !crate::patch_code(base, site.at, site.expect, &code) {
            return Err("the title's code could not be changed");
        }
    }
    Ok(())
}

/// [`apply`] as `VICTORY_SRL_BUDGET_US` asks, with a line saying what
/// happened.
#[cfg(windows)]
pub fn apply_asked(base: u64, size: usize) {
    match parse(std::env::var("VICTORY_SRL_BUDGET_US").ok().as_deref()) {
        Ok(None) => {}
        Ok(Some(us)) => match apply(base, size, us) {
            Ok(()) => println!("SRL budget     {us} us a frame for streaming request lists (the title's 500)"),
            Err(why) => println!("SRL budget     not changed: {why}"),
        },
        Err(why) => println!("SRL budget     not changed: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_microseconds_in_range_only() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some("0")), Ok(None));
        assert_eq!(parse(Some(" 20000 ")), Ok(Some(20_000.0)));
        assert!(parse(Some("100")).is_err());
        assert!(parse(Some("1e9")).is_err());
        assert!(parse(Some("fast")).is_err());
    }

    /// The patch on memory holding the title's bytes at both sites: each
    /// load then reads the budget, and other bytes stay.
    #[cfg(windows)]
    #[test]
    fn applied_both_loads_read_the_budget() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        let size = 0x230_0000usize;
        // SAFETY: a fresh allocation, ours alone.
        let base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let at = |rva: u32| (base as usize + rva as usize) as *mut u8;
        for site in &SITES {
            // SAFETY: inside the allocation.
            unsafe { std::ptr::copy_nonoverlapping(site.expect.as_ptr(), at(site.at), site.expect.len()) };
        }
        let mut old = 0;
        // SAFETY: as above; the image's code is not writable either.
        let protected = unsafe { VirtualProtect(base, size, PAGE_EXECUTE_READ, &mut old) };
        assert_ne!(protected, 0);
        assert_eq!(apply(base as u64, size, 20_000.0), Ok(()));
        for site in &SITES {
            // SAFETY: inside the allocation.
            let code = unsafe { std::slice::from_raw_parts(at(site.at), 8) };
            assert_eq!(&code[..4], &site.opcode);
            let disp = i32::from_le_bytes(code[4..8].try_into().unwrap());
            let budget = (at(site.at) as i64 + 8 + i64::from(disp)) as *const f32;
            // SAFETY: our budget page, mapped read only.
            assert_eq!(unsafe { budget.read() }, 20_000.0);
            // SAFETY: inside the allocation.
            assert_eq!(unsafe { at(site.at + 8).read() }, 0, "the next byte stays");
        }
        // Other bytes: nothing changes, and the call says so.
        assert!(apply(base as u64, size, 20_000.0).is_err());
        // SAFETY: our allocation.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }

    #[test]
    fn both_loads_reach_a_budget_placed_near_the_image() {
        let base = 0x1_4000_0000u64;
        for site in &SITES {
            let data = base - 0x10_0000;
            let code = replacement(site, base, data).unwrap();
            assert_eq!(&code[..4], &site.opcode);
            let disp = i32::from_le_bytes(code[4..8].try_into().unwrap());
            let next = base + u64::from(site.at) + 8;
            assert_eq!((next as i64 + i64::from(disp)) as u64, data);
            // Today's loads both read the title's 500.0 at +0x615a2d4.
            let old = i32::from_le_bytes(site.expect[4..8].try_into().unwrap());
            assert_eq!(next as i64 + i64::from(old), (base + 0x615_a2d4) as i64);
        }
    }
}
