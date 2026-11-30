//! A lane-mask operation's SCC read as data ([`SccData`]): where its value
//! comes from, and (on a GPU) that the console's value arrives.

use crate::structure::SccData;
use crate::{ir, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// `v_and_b32 v1, 3, v0`: a key four lanes in a row differ in.
const KEY: u32 = 0x3602_0083;

/// The FSR passes' spin loop: pass `s8` waits for a lane whose `v1` is above
/// it, or 16 passes; the wave leaves it together. `v2` is the pass count.
/// `high` shifts the key so only a later 32-lane half still waits at the end.
pub(super) fn spin(wave64: bool, high: bool) -> Vec<u32> {
    let key = if high {
        0x2C02_0084 // v_lshrrev_b32 v1, 4, v0
    } else {
        KEY
    };
    let mut w = vec![
        key,
        0xBE88_0380, // s_mov_b32 s8, 0
        0x7D82_0208, // L: v_cmp_lt_u32 vcc, s8, v1
    ];
    if wave64 {
        w.extend([
            0x878C_7E6A, // s_and_b64 s[12:13], vcc, exec
            0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
            0x8008_8108, // s_add_u32 s8, s8, 1
            0xBF09_9008, // s_cmp_ge_u32 s8, 16
            0x8596_80C1, // s_cselect_b64 s[22:23], -1, 0
            0x8B94_1416, // s_orn2_b64 s[20:21], s[22:23], s[20:21]
        ]);
    } else {
        w.extend([
            0x8709_7E6A, // s_and_b32 s9, vcc_lo, exec_lo
            0x850B_80C1, // s_cselect_b32 s11, -1, 0
            0x8008_8108, // s_add_u32 s8, s8, 1
            0xBF09_9008, // s_cmp_ge_u32 s8, 16
            0x850D_80C1, // s_cselect_b32 s13, -1, 0
            0x8B0D_0B0D, // s_orn2_b32 s13, s13, s11
        ]);
    }
    w.extend([
        0xBF84_FFF8, // s_cbranch_scc0 L
        0x7E04_0208, // v_mov_b32 v2, s8
    ]);
    w
}

/// The title's empty waterfall (`82a2ad6d07417d36`, `90a0692af4320129`):
/// lanes leave it key by key, and the SCC its last pass leaves (no lane
/// remains) selects `v2` and `v3`'s mask after it.
fn waterfall_exit() -> Vec<u32> {
    vec![
        KEY,
        0xBE86_037E, // s_mov_b32 s6, exec_lo
        0xBE83_037E, // s_mov_b32 s3, exec_lo
        0x7E0E_0501, // L: v_readfirstlane_b32 s7, v1
        0x7DA4_0207, // v_cmpx_eq_u32 exec_lo, s7, v1
        0xBE86_4706, // s_andn2_wrexec_b32 s6, s6
        0xBF89_FFFC, // s_cbranch_execnz L
        0xBEFE_0303, // s_mov_b32 exec_lo, s3
        0x850E_A291, // s_cselect_b32 s14, 17, 34
        0x850F_807E, // s_cselect_b32 s15, exec_lo, 0
        0x7E04_020E, // v_mov_b32 v2, s14
        0xD501_0003,
        0x003D_0280, // v_cndmask_b32 v3, 0, 1, s15
    ]
}

/// A loop lanes leave on their own compare, and the mask operation's SCC
/// read after it: the console's last value there is not known.
fn read_past_a_lane_loop() -> Vec<u32> {
    vec![
        KEY,
        0xBE88_0380, // s_mov_b32 s8, 0
        0x8008_8108, // L: s_add_u32 s8, s8, 1
        0x7D82_0208, // v_cmp_lt_u32 vcc, s8, v1
        0x8709_7E6A, // s_and_b32 s9, vcc_lo, exec_lo
        0xBF87_FFFC, // s_cbranch_vccnz L
        0x850E_A291, // s_cselect_b32 s14, 17, 34
        0x7E04_020E, // v_mov_b32 v2, s14
    ]
}

/// The lanes `l >= limit` (`above`) or `l < limit`, masked by EXEC:
/// `v1` and `v2` take the flag, `v3`/`v4` the mask itself and `v5` the
/// mask the flag selects, all as numbers.
pub(super) fn flags(wave64: bool, above: bool, limit: u32) -> Vec<u32> {
    let compare = if above {
        0x7D86_00FF // v_cmp_le_u32 vcc, limit, v0
    } else {
        0x7D88_00FF // v_cmp_gt_u32 vcc, limit, v0
    };
    let mut w = vec![compare, limit];
    if wave64 {
        w.extend([
            0x878C_7E6A, // s_and_b64 s[12:13], vcc, exec
            0x850E_A291, // s_cselect_b32 s14, 17, 34
            0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
            0xD501_0002,
            0x0051_0280, // v_cndmask_b32 v2, 0, 1, s[20:21]
            0x7E08_020D, // v_mov_b32 v4, s13
            0x7E0A_0215, // v_mov_b32 v5, s21
        ]);
    } else {
        w.extend([
            0x870C_7E6A, // s_and_b32 s12, vcc_lo, exec_lo
            0x850E_A291, // s_cselect_b32 s14, 17, 34
            0x850F_80C1, // s_cselect_b32 s15, -1, 0
            0xD501_0002,
            0x003D_0280, // v_cndmask_b32 v2, 0, 1, s15
            0x7E08_020F, // v_mov_b32 v4, s15
            0x7E0A_020E, // v_mov_b32 v5, s14
        ]);
    }
    w.extend([
        0x7E02_020E, // v_mov_b32 v1, s14
        0x7E06_020C, // v_mov_b32 v3, s12
    ]);
    w
}

/// Every [`SccData`] the program `words` has, and its instructions' text.
fn classified(words: &[u32], wave64: bool) -> (Vec<SccData>, Vec<String>) {
    let code: Vec<u8> = words
        .iter()
        .chain([&S_ENDPGM])
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let p = ir::build(&code, wave64, 32).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let text = crate::gfx10::decode(&code)
        .expect("decode")
        .iter()
        .map(|i| i.text(wave64))
        .collect();
    (st.scc_masks.values().copied().collect(), text)
}

#[test]
fn the_flag_read_in_its_own_loop_is_a_ballot() {
    for wave64 in [false, true] {
        let (data, text) = classified(&spin(wave64, false), wave64);
        assert!(
            matches!(data[..], [SccData::Any { high, .. }] if high.is_some() == wave64),
            "{data:?}\n{text:#?}"
        );
        let and = if wave64 {
            "s_and_b64 s[12:13]"
        } else {
            "s_and_b32 s9"
        };
        assert!(text.iter().any(|t| t.starts_with(and)), "{text:#?}");
        assert!(
            text.iter().any(|t| t.starts_with("s_cbranch_scc0")),
            "{text:#?}"
        );
    }
}

#[test]
fn the_flag_read_after_a_waterfall_is_the_waves_last() {
    let (data, text) = classified(&waterfall_exit(), false);
    assert_eq!(data, [SccData::Left(false)], "{text:#?}");
    for name in [
        "v_readfirstlane_b32 s7, v1",
        "s_andn2_wrexec_b32 s6, s6",
        "s_cbranch_execnz",
        "s_cselect_b32 s15, exec_lo, 0",
    ] {
        assert!(
            text.iter().any(|t| t.starts_with(name)),
            "{name}\n{text:#?}"
        );
    }
}

#[test]
fn the_flag_read_past_a_lane_loop_is_unknown() {
    let (data, text) = classified(&read_past_a_lane_loop(), false);
    assert_eq!(data, [SccData::AfterLoop], "{text:#?}");
}

/// The hand-encoded words of [`flags`] are what their comments name, and
/// their one flag is a ballot.
#[test]
fn the_flag_test_programs_are_what_their_comments_say() {
    for wave64 in [false, true] {
        for above in [false, true] {
            let (data, text) = classified(&flags(wave64, above, 40), wave64);
            assert!(
                matches!(data[..], [SccData::Any { .. }]),
                "{data:?}\n{text:#?}"
            );
            let compare = if above {
                "v_cmp_le_u32 vcc"
            } else {
                "v_cmp_gt_u32 vcc"
            };
            let names: &[&str] = if wave64 {
                &[
                    "s_and_b64 s[12:13], vcc, exec",
                    "s_cselect_b32 s14, 17, 34",
                    "s_cselect_b64 s[20:21], -1, 0",
                    "v_cndmask_b32 v2, 0, 1, s[20:21]",
                    "v_mov_b32 v4, s13",
                    "v_mov_b32 v5, s21",
                    "v_mov_b32 v1, s14",
                    "v_mov_b32 v3, s12",
                ]
            } else {
                &[
                    "s_and_b32 s12, vcc_lo, exec_lo",
                    "s_cselect_b32 s14, 17, 34",
                    "s_cselect_b32 s15, -1, 0",
                    "v_cndmask_b32 v2, 0, 1, s15",
                    "v_mov_b32 v4, s15",
                    "v_mov_b32 v5, s14",
                    "v_mov_b32 v1, s14",
                    "v_mov_b32 v3, s12",
                ]
            };
            assert!(text[0].starts_with(compare), "{text:#?}");
            for (got, want) in text[1..].iter().zip(names) {
                assert!(got.starts_with(want), "{want}\n{text:#?}");
            }
        }
    }
}

/// A flag only its own branch reads needs no ballot.
#[test]
fn a_branch_on_the_flag_reads_no_data() {
    let words = [
        KEY,
        0x7D82_0280, // v_cmp_lt_u32 vcc, 0, v1
        0x8709_7E6A, // s_and_b32 s9, vcc_lo, exec_lo
        0xBF84_0001, // s_cbranch_scc0 L
        0x7E04_0280, // v_mov_b32 v2, 0
    ];
    let (data, text) = classified(&words, false);
    assert!(data.is_empty(), "{data:?}\n{text:#?}");
}

#[cfg(windows)]
mod gpu {
    use super::super::halves_tests::{
        PROLOGUE, differences, differences_in, lowered, native, store,
    };
    use super::{S_ENDPGM, flags, read_past_a_lane_loop, spin, waterfall_exit};

    /// `words` after the prologue, then `v2..` stored for each of `stored`.
    fn program(words: &[u32], stored: &[u8]) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
        w.extend_from_slice(words);
        for (slot, &v) in stored.iter().enumerate() {
            w.extend(store(v, 4 * slot as u32));
        }
        w.push(S_ENDPGM);
        w
    }

    /// What the console gives [`flags`]' lanes in a group of `threads`.
    fn console_flags(wave: u32, above: bool, limit: u32, threads: u32) -> Vec<u32> {
        (0..threads)
            .flat_map(|l| {
                let base = l & !(wave - 1);
                let mask = (0..wave)
                    .filter(|&n| {
                        let t = base + n;
                        t < threads && if above { t >= limit } else { t < limit }
                    })
                    .fold(0u64, |m, n| m | 1 << n);
                let any = mask != 0;
                let flag = if any { 17 } else { 34 };
                let all = if any { u32::MAX } else { 0 };
                let (v4, v5) = if wave == 64 {
                    ((mask >> 32) as u32, all)
                } else {
                    (all, flag)
                };
                [flag, u32::from(any), mask as u32, v4, v5]
            })
            .collect()
    }

    #[test]
    fn a_wave32_flag_and_its_mask_match_the_console_on_every_gpu() {
        let mut failed = Vec::new();
        for (above, limit) in [(false, 0), (false, 5), (true, 31), (true, 32)] {
            let want = console_flags(32, above, limit, 32);
            failed.extend(differences_in(
                false,
                &program(&flags(false, above, limit), &[1, 2, 3, 4, 5]),
                32,
                5,
                &want,
                0,
                false,
            ));
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Lanes only in the upper half (40 on), and a second console wave with
    /// none (the first 5 lanes of 128).
    #[test]
    fn a_wave64_flag_passes_between_halves_on_every_gpu() {
        let mut failed = Vec::new();
        for (above, limit, threads) in [
            (true, 40, 64),
            (false, 0, 64),
            (false, 5, 128),
            (true, 100, 128),
        ] {
            let want = console_flags(64, above, limit, threads);
            let words = program(&flags(true, above, limit), &[1, 2, 3, 4, 5]);
            failed.extend(differences(&words, threads, 5, &want));
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// Every lane leaves the spin loop after the console wave's fourth pass,
    /// whatever its own key.
    #[test]
    fn a_wave32_spin_loop_leaves_with_its_wave_on_every_gpu() {
        let words = program(&spin(false, false), &[2]);
        let failed = differences_in(false, &words, 32, 1, &[4; 32], 0, false);
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// No lane remains after the waterfall: the flag is clear in every lane,
    /// the lanes that left on the first pass included.
    #[test]
    fn a_flag_read_after_a_waterfall_is_clear_on_every_gpu() {
        let words = program(&waterfall_exit(), &[2, 3]);
        let want: Vec<u32> = (0..32).flat_map(|_| [34, 0]).collect();
        let failed = differences_in(false, &words, 32, 2, &want, 0, false);
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    #[test]
    fn a_flag_read_past_a_lane_loop_is_refused() {
        let n = native(&program(&read_past_a_lane_loop(), &[2]), false, 32, 0);
        let why = lowered(&n, false).err().expect("refused").to_string();
        assert!(why.contains("past a loop lanes leave one by one"), "{why}");
    }
}
