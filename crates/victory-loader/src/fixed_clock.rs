//! A fixed frame clock for Grand Theft Auto VI 1.0.2.1
//! (`VICTORY_FIXED_CLOCK`, off without it): every frame moves each of the
//! title's timers one fixed step, 1/30 s by default, however long the frame
//! really took (slow motion at the frame rates under Rosetta).
//!
//! Why: the timers follow the wall clock. At about a frame a second the
//! game ones step 66.7 ms, twice a console frame, and the system ones the
//! whole second, so a delay the title sets in time runs out after a frame or
//! two, with the work that still uses the thing in flight.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets;
//! the places DoubleGhosty/cool_fox's frame rate switch reads):
//!
//! - +0x22264d0, once a frame, reads `QueryPerformanceCounter` and makes the
//!   seconds since the last frame in `xmm7` (+0x22266d4,
//!   `vmulss xmm7, xmm0, [1 / frequency]`). Each timer it then updates is
//!   stepped with that (+0x2226040; a timer is {+0 time in ms, +4 frames,
//!   +0xc the step in seconds, +0x10 in ms}).
//! - +0x2226040 clamps the step to [1 / rate, 1/15 s] for the game timers
//!   (`r9b` = 1), the rate being the settings' 30, and not at all for
//!   +0x74fa558 and +0xa943788 (`r9b` = 0). +0xa958358's step is made inline
//!   with the same clamps.
//!
//! Here +0x22266d4 loads the step instead (`vmovss xmm7, [step]`), so every
//! timer, clamped or not, moves by it. A step under the title's shortest one
//! also replaces the two loads of that minimum (+0x222605a, +0x2226854).
//! Code that reads the counter itself (the frame limiter, spin waits, the
//! timestamps in the title's crash log) keeps the wall clock.
//!
//! `VICTORY_CLOCK_LOG=<seconds>` logs how far the timers moved against the
//! wall clock, with the fixed clock on or off.

use std::ops::RangeInclusive;

/// A console frame at 30 a second: the step `VICTORY_FIXED_CLOCK=1` asks for.
pub const CONSOLE_STEP: f32 = 1.0 / 30.0;

/// The steps accepted, in milliseconds: 125 frames a second up to just
/// under the title's own longest step.
const RANGE_MS: RangeInclusive<f32> = 8.0..=66.6;

/// `VICTORY_FIXED_CLOCK`: unset, empty or `0` is off (`Ok(None)`), `1` is
/// [`CONSOLE_STEP`], anything else is the step in milliseconds. The step is
/// returned in seconds.
pub fn parse(value: Option<&str>) -> Result<Option<f32>, String> {
    let Some(value) = value.map(str::trim) else {
        return Ok(None);
    };
    match value {
        "" | "0" => Ok(None),
        "1" => Ok(Some(CONSOLE_STEP)),
        _ => match value.parse::<f32>() {
            Ok(ms) if RANGE_MS.contains(&ms) => Ok(Some(ms / 1000.0)),
            _ => Err(format!(
                "VICTORY_FIXED_CLOCK={value}: expected 1 (a 30 Hz frame) or a step of {} to {} ms",
                RANGE_MS.start(),
                RANGE_MS.end()
            )),
        },
    }
}

/// A load of a float, RIP-relative, to aim at our step: `expect` is what is
/// there from `at`, and the 8-byte instruction `load` bytes into it becomes
/// `opcode` with a displacement to the step.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub at: u32,
    pub expect: &'static [u8],
    pub load: usize,
    pub opcode: [u8; 4],
}

/// +0x22266c9: `sub rax, rcx; mov rcx, rsi; vcvtsi2ss xmm0, xmm10, rax;
/// vmulss xmm7, xmm0, [1 / frequency]`, whose last instruction becomes
/// `vmovss xmm7, [step]`.
pub const DELTA: Site = Site {
    at: 0x222_66c9,
    expect: &[
        0x48, 0x29, 0xc8, 0x48, 0x89, 0xf1, 0xc4, 0xe1, 0xaa, 0x2a, 0xc0, 0xc5, 0xfa, 0x59, 0x3d,
        0xe4, 0x8e, 0xc2, 0x07,
    ],
    load: 11,
    opcode: [0xc5, 0xfa, 0x10, 0x3d],
};

/// The two loads of the title's shortest step (`vmovss xmm4, [+0x6849844]`
/// in +0x2226040, `vmovss xmm1, [+0x6849844]` inline), for steps under it.
pub const SHORTEST: [Site; 2] = [
    Site {
        at: 0x222_605a,
        expect: &[0xc5, 0xfa, 0x10, 0x25, 0xe2, 0x37, 0x62, 0x04],
        load: 0,
        opcode: [0xc5, 0xfa, 0x10, 0x25],
    },
    Site {
        at: 0x222_6854,
        expect: &[0xc5, 0xfa, 0x10, 0x0d, 0xe8, 0x2f, 0x62, 0x04],
        load: 0,
        opcode: [0xc5, 0xfa, 0x10, 0x0d],
    },
];

/// The sites a step of `step` seconds needs.
pub fn sites(step: f32) -> Vec<Site> {
    let mut sites = vec![DELTA];
    if step < CONSOLE_STEP {
        sites.extend(SHORTEST);
    }
    sites
}

/// The bytes `site` gets in an image at `base` so that its load reads the
/// float at `data`. `None` if `data` is out of its reach.
pub fn replacement(site: &Site, base: u64, data: u64) -> Option<Vec<u8>> {
    let next = base + u64::from(site.at) + site.load as u64 + 8;
    let disp = i32::try_from(data as i64 - next as i64).ok()?;
    let mut code = site.expect.to_vec();
    let load = code.get_mut(site.load..site.load + 8)?;
    load[..4].copy_from_slice(&site.opcode);
    load[4..].copy_from_slice(&disp.to_le_bytes());
    Some(code)
}

/// Makes the image mapped at `base` (`size` bytes) step its timers `step`
/// seconds a frame, before any title thread runs. Nothing changes unless
/// every site has the bytes expected.
#[cfg(windows)]
pub fn apply(base: u64, size: usize, step: f32, sites: &[Site]) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, PAGE_READONLY, VirtualFree, VirtualProtect,
    };

    let holds = |site: &Site| {
        (site.at as usize + site.expect.len()) <= size
            // SAFETY: inside the mapped image.
            && unsafe {
                std::slice::from_raw_parts(
                    (base + u64::from(site.at)) as *const u8,
                    site.expect.len(),
                )
            } == site.expect
    };
    if !sites.iter().all(holds) {
        return Err("the title's code there is not what 1.0.2.1 has");
    }
    let page = crate::patch::page_near(base, 0x1000).ok_or("no memory near the image")?;
    // SAFETY: our own page, written, then read only.
    unsafe {
        page.cast::<f32>().write(step);
        let mut old = 0;
        VirtualProtect(page.cast(), 0x1000, PAGE_READONLY, &mut old);
    }
    let patched: Option<Vec<_>> = sites
        .iter()
        .map(|site| replacement(site, base, page as u64).map(|code| (site, code)))
        .collect();
    let Some(patched) = patched else {
        // SAFETY: our page, nothing reads it yet.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
        return Err("our step is out of the title code's reach");
    };
    for (site, code) in patched {
        if !crate::patch_code(base, site.at, site.expect, &code) {
            return Err("the title's code could not be changed");
        }
    }
    Ok(())
}

/// The timers the log follows: the one updated every frame, a game one, the
/// system one and the unclamped one.
pub const TIMERS: [(u32, &str); 4] = [
    (0xab5_d010, "main"),
    (0xabb_ef40, "game"),
    (0x74f_a558, "system"),
    (0xa94_3788, "unclamped"),
];

/// One timer's line: how far it moved between two reads of it, each
/// (milliseconds, frames).
pub fn moved(name: &str, before: (u32, u32), now: (u32, u32)) -> String {
    let ms = now.0.wrapping_sub(before.0);
    let frames = now.1.wrapping_sub(before.1);
    let each = f64::from(ms) / f64::from(frames.max(1));
    format!("{name} +{ms} ms in +{frames} frames ({each:.1} ms a frame)")
}

/// Logs the timers of the image at `base` every `every` seconds.
#[cfg(windows)]
fn log_timers(base: u64, size: usize, every: u64) -> bool {
    if TIMERS.iter().any(|&(at, _)| at as usize + 8 > size) {
        return false;
    }
    let read = move || {
        TIMERS.map(|(at, _)| {
            let at = (base + u64::from(at)) as *const u32;
            // SAFETY: title data inside the mapped image (checked above).
            unsafe { (at.read_volatile(), at.add(1).read_volatile()) }
        })
    };
    std::thread::spawn(move || {
        let mut before = read();
        let mut since = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(every));
            let now = read();
            let wall = since.elapsed();
            since = std::time::Instant::now();
            let timers: Vec<String> = TIMERS
                .iter()
                .zip(before.iter().zip(&now))
                .map(|(&(_, name), (&b, &n))| moved(name, b, n))
                .collect();
            println!(
                "title clock: {:.1} s of wall clock: {}",
                wall.as_secs_f64(),
                timers.join(", ")
            );
            before = now;
        }
    });
    true
}

/// Applies `VICTORY_FIXED_CLOCK` and `VICTORY_CLOCK_LOG` to the image mapped
/// at `base` (`size` bytes), before any title thread runs, and says what it
/// did.
#[cfg(windows)]
pub fn apply_asked(base: u64, size: usize) {
    match parse(std::env::var("VICTORY_FIXED_CLOCK").ok().as_deref()) {
        Ok(None) => {}
        Ok(Some(step)) => match apply(base, size, step, &sites(step)) {
            Ok(()) => println!(
                "fixed clock    the title's timers step {:.3} ms a frame",
                step * 1000.0
            ),
            Err(why) => println!("fixed clock    off: {why}"),
        },
        Err(why) => println!("fixed clock    off: {why}"),
    }
    if let Some(every) = std::env::var("VICTORY_CLOCK_LOG")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
        && !log_timers(base, size, every)
    {
        println!("title clock    not logged: the image is smaller than 1.0.2.1's");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_a_console_frame_or_milliseconds() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some(" 0 ")), Ok(None));
        assert_eq!(parse(Some("1")), Ok(Some(CONSOLE_STEP)));
        for (ms, step) in [("16.667", 0.016667), ("66.6", 0.0666)] {
            let parsed = parse(Some(ms)).unwrap().unwrap();
            assert!((parsed - step).abs() < 1e-7, "{ms}: {parsed}");
        }
        for bad in ["-1", "5", "100", "NaN", "inf", "slow"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn only_a_short_step_moves_the_titles_minimum() {
        assert_eq!(sites(CONSOLE_STEP).len(), 1);
        assert_eq!(sites(0.05).len(), 1);
        assert_eq!(sites(1.0 / 60.0).len(), 3);
    }

    #[test]
    fn the_sites_are_rip_relative_float_loads() {
        for site in sites(0.01) {
            let load = &site.expect[site.load..];
            assert_eq!(load.len(), 8, "{:#x}", site.at);
            // vex.128.f3.0f {10 movss, 59 mulss} xmm, [rip + disp32]
            assert_eq!(load[..2], [0xc5, 0xfa]);
            assert!(matches!(load[2], 0x10 | 0x59));
            assert_eq!(load[3] & 0xc7, 0x05, "rip-relative");
            assert_eq!(site.opcode[2], 0x10, "a load");
            assert_eq!(site.opcode[3], load[3], "the same register");
            // The original loads the title's own constant: 1 / frequency
            // (+0x9e4f5c0) or the shortest step (+0x6849844).
            let disp = i32::from_le_bytes(load[4..].try_into().unwrap());
            let next = i64::from(site.at) + site.load as i64 + 8;
            let at = next + i64::from(disp);
            assert!(at == 0x9e4_f5c0 || at == 0x684_9844, "{at:#x}");
        }
    }

    #[test]
    fn a_replacement_reaches_the_step() {
        let base = 0x6fff_ed3e_0000;
        let data = base - (64 << 20);
        let code = replacement(&DELTA, base, data).unwrap();
        assert_eq!(code[..DELTA.load], DELTA.expect[..DELTA.load]);
        assert_eq!(code[DELTA.load..DELTA.load + 4], [0xc5, 0xfa, 0x10, 0x3d]);
        let disp = i32::from_le_bytes(code[DELTA.load + 4..].try_into().unwrap());
        let next = base + u64::from(DELTA.at) + DELTA.load as u64 + 8;
        assert_eq!(next.wrapping_add_signed(i64::from(disp)), data);
        assert!(replacement(&DELTA, base, base - (3 << 30)).is_none());
    }

    #[test]
    fn a_log_line_counts_per_frame() {
        assert_eq!(
            moved("game", (1000, 30), (1400, 42)),
            "game +400 ms in +12 frames (33.3 ms a frame)"
        );
        assert_eq!(
            moved("main", (5, 1), (5, 1)),
            "main +0 ms in +0 frames (0.0 ms a frame)"
        );
    }

    #[cfg(windows)]
    #[test]
    fn the_patched_code_loads_the_step() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // The window before the multiply and the multiply itself, as at
        // +0x22266c9, between a save and restore of xmm7; the multiply's
        // constant here is at 0x800.
        let mut code = vec![0x48, 0x83, 0xec, 0x18, 0x0f, 0x11, 0x3c, 0x24];
        let at = code.len();
        let mut window = DELTA.expect.to_vec();
        let disp = 0x800 - (at + DELTA.load + 8) as i32;
        window[DELTA.load + 4..].copy_from_slice(&disp.to_le_bytes());
        code.extend_from_slice(&window);
        // vmovaps xmm0, xmm7; movups xmm7, [rsp]; add rsp, 0x18; ret
        code.extend_from_slice(&[
            0xc5, 0xf8, 0x28, 0xc7, 0x0f, 0x10, 0x3c, 0x24, 0x48, 0x83, 0xc4, 0x18, 0xc3,
        ]);
        let expect: &'static [u8] = Box::leak(window.into_boxed_slice());
        let site = Site {
            at: at as u32,
            expect,
            load: DELTA.load,
            opcode: DELTA.opcode,
        };
        // At 0x400, how the test calls it: the two counts the code takes in
        // rax and rcx are its arguments (mov rax, rcx; mov rcx, rdx; jmp 0).
        let mut entry = vec![0x48, 0x89, 0xc8, 0x48, 0x89, 0xd1, 0xe9];
        entry.extend_from_slice(&(-(0x400 + entry.len() as i32 + 4)).to_le_bytes());
        // SAFETY: a fresh page we write and run.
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
        // SAFETY: the page has room for the code, its caller and its
        // constant.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            std::ptr::copy_nonoverlapping(entry.as_ptr(), page.add(0x400), entry.len());
            page.add(0x800).cast::<f32>().write(2.0);
        }
        // SAFETY: the caller at 0x400 follows the system's convention.
        let run: extern "system" fn(u64, u64) -> f32 =
            unsafe { std::mem::transmute(page.add(0x400)) };
        // 21 counts, times the constant.
        assert_eq!(run(1021, 1000), 42.0);
        assert_eq!(apply(page as u64, 0x1000, CONSOLE_STEP, &[site]), Ok(()));
        assert_eq!(run(1021, 1000), CONSOLE_STEP);
        // Bytes that differ are left alone.
        assert!(apply(page as u64, 0x1000, 0.05, &[site]).is_err());
        assert_eq!(run(1021, 1000), CONSOLE_STEP);
        // SAFETY: our page, no longer run.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
    }
}
