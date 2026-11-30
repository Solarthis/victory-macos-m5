//! The ladder ([`super::wave32`]) on the class programs, and its parts: the
//! forms it lowers ([`crate::ir::forms`]) and the allocation-idiom analysis
//! (`lower::local`).

use super::class_programs::{append_in_a_region, classes, if_any, native, program_of, store};
use super::{HostShader, Options, Signatures, Wave32, host_shader, lower, parts, wave32};
use crate::native::{HwStage, NativeProgram};
use crate::{ShaderError, gfx10, io, ir, resource, structure};

fn options(wave32: Wave32) -> Options {
    Options {
        host_wave32: true,
        narrow_waves: true,
        wave32,
        ..Default::default()
    }
}

/// The first try of `native`'s translation, then the ladder where it is
/// refused: the translation and the rung that made it.
fn translated(
    native: &NativeProgram,
    mode: Wave32,
) -> Result<(HostShader, Option<wave32::Rung>), ShaderError> {
    let p = ir::build(&native.code, true, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let signatures = Signatures {
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    let options = options(mode);
    let finish = super::shader::Shader::finish;
    let first = lower::lower_pruned(
        &parts(native, &p, &st, &io, &res, &signatures, options),
        None,
        finish,
    );
    match first {
        Ok(l) => Ok((host_shader(HwStage::Cs, l, |d| d), None)),
        Err(e) if wave32::may_help(&e, native, options) => {
            let base = wave32::Base {
                native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
            };
            match wave32::ladder(base, &signatures, options, None, &finish) {
                Some((l, rung)) => Ok((host_shader(HwStage::Cs, l, |d| d), Some(rung))),
                None => Err(e),
            }
        }
        Err(e) => Err(e),
    }
}

fn built(words: &[u32]) -> ir::Program {
    let n = native(words, 0);
    ir::build(&n.code, true, n.vgprs).expect("ir")
}

fn branches(p: &ir::Program) -> usize {
    p.blocks
        .iter()
        .filter(|b| matches!(b.exit, ir::Exit::Branch { .. }))
        .count()
}

fn restored(p: &ir::Program) -> structure::Map<ir::Value, ir::Value> {
    structure::structure(p).expect("structure").restored
}

#[test]
fn the_forms_leave_out_what_only_skips() {
    // An outer skip to the end (an early-out) and an inner one.
    let p = built(&append_in_a_region());
    assert_eq!(branches(&p), 2);
    let early = ir::forms::without_early_outs(&p).expect("an early-out");
    assert_eq!(branches(&early), 1);
    let skips = ir::forms::without_skips(&p, false, &restored(&p)).expect("skips");
    assert_eq!(branches(&skips), 0);
    // Every instruction but the two branches is still there.
    let count = |p: &ir::Program| p.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
    assert_eq!(count(&skips) + 2, count(&p));
}

/// `v_cmpx_gt_u32 exec, 40, v0` over a lane write into v3, which is read
/// after the join.
fn lane_write_in_a_region() -> Vec<u32> {
    let mut body = vec![
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7DA8_00A8, // v_cmpx_gt_u32 exec, 40, v0
    ];
    if_any(
        &mut body,
        &[
            0xD761_0003,
            0x0001_0000, // v_writelane_b32 v3, s0, 0
        ],
    );
    body.push(0xBEFE_04C1); // s_mov_b64 exec, -1
    body.extend(store(3));
    program_of(body)
}

#[test]
fn a_skip_over_a_lane_write_read_later_stays() {
    let words = lane_write_in_a_region();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let text: Vec<String> = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect();
    assert!(
        text.iter().any(|t| t == "v_writelane_b32 v3, s0, 0"),
        "{text:#?}"
    );
    let p = built(&words);
    assert_eq!(branches(&p), 1);
    assert!(ir::forms::without_skips(&p, false, &restored(&p)).is_none());
    assert!(ir::forms::without_skips(&p, true, &restored(&p)).is_none());
}

#[test]
fn the_append_program_keeps_to_the_allocation_idiom() {
    let p = built(&append_in_a_region());
    let st = structure::structure(&p).expect("structure");
    lower::local::wave_local(&p, &st).unwrap_or_else(|(at, why)| panic!("{at:#x}: {why}"));
}

/// The first lane's count of the lanes stored by every lane: a result of the
/// whole wave used as data.
fn a_count_as_data() -> Vec<u32> {
    let mut body = vec![
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBE88_1004, // s_bcnt1_i32_b64 s8, s[4:5]
        0x7E02_0208, // v_mov_b32 v1, s8
    ];
    body.extend(store(1));
    program_of(body)
}

#[test]
fn a_count_used_as_data_is_not_the_idiom() {
    let p = built(&a_count_as_data());
    let st = structure::structure(&p).expect("structure");
    assert!(lower::local::wave_local(&p, &st).is_err());
}

#[test]
fn every_refused_class_climbs_an_exact_rung() {
    for (name, words, lds, refusal) in classes() {
        let n = native(&words, lds);
        let (_, rung) = translated(&n, Wave32::Exact).unwrap_or_else(|e| panic!("{name}: {e}"));
        match refusal {
            Some(why) => {
                let e = translated(&n, Wave32::Off).expect_err(name).to_string();
                assert!(e.contains(why), "{name}: {e}");
                let rung = rung.unwrap_or_else(|| panic!("{name}: no rung"));
                assert!(rung.exact(), "{name}: {rung}");
                println!("{name}: {rung}");
            }
            None => assert_eq!(rung, None, "{name}"),
        }
    }
}

#[test]
fn local_waves_take_the_append_idiom_without_barriers() {
    let n = native(&append_in_a_region(), 0);
    let p = ir::build(&n.code, true, n.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &n).expect("io");
    let signatures = Signatures {
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    let finish = super::shader::Shader::finish;
    let p = parts(&n, &p, &st, &io, &res, &signatures, options(Wave32::All));
    let lowered = lower::local::waves(false, || lower::lower_pruned(&p, None, finish))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lowered.wave_size, Some(32));
}

#[cfg(windows)]
#[test]
fn each_class_up_the_ladder_matches_the_console_model_on_every_gpu() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut wrong = Vec::new();
    for (adapter, host) in &super::host::Host::each_hardware() {
        for (name, words, lds, refusal) in classes() {
            if refusal.is_none() {
                continue;
            }
            let n = native(&words, lds);
            for mode in [Wave32::Exact, Wave32::All] {
                let (shader, rung) =
                    translated(&n, mode).unwrap_or_else(|e| panic!("{name}: {e}"));
                match super::lockstep_tests::check(host, &shader, &n) {
                    Ok(report) => println!("{name} ({rung:?}): {report}"),
                    Err(e) => wrong.push(format!("{name} ({rung:?}) on {adapter}: {e}")),
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
