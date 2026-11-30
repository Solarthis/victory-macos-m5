//! Native tests for `v_cvt_f32_f64` integer lowering and whole-wave sums of
//! f64 `1.0` (`lower::f64_sum`; halfwave50 `a22afa6`, `af98459`).

use super::bitcode::Module;
use super::lower;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, range, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const LITERAL: u32 = 255;
const V1: u32 = 256 + 1;
const CVT: u32 = 0x00f;

const fn s_mov(dst: u32, src: u32) -> u32 {
    0xBE80_0300 | dst << 16 | src
}

const fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}

const fn vop3(op: u32, dst: u32, src: u32, abs: bool, neg: bool) -> [u32; 2] {
    [
        0x35 << 26 | (0x180 + op) << 16 | (abs as u32) << 8 | dst,
        src | (neg as u32) << 29,
    ]
}

#[derive(Clone, Copy)]
enum Form {
    Vector(u64),
    Scalar(u64),
    Modified(u64, bool, bool),
    Operand(u32, Option<u32>),
}

fn words(form: Form) -> Vec<u32> {
    let pair = |x: u64| [x as u32, (x >> 32) as u32];
    match form {
        Form::Vector(x) | Form::Modified(x, ..) => {
            let [lo, hi] = pair(x);
            let mut w = vec![vop1(1, 1, LITERAL), lo, vop1(1, 2, LITERAL), hi];
            match form {
                Form::Modified(_, abs, neg) => w.extend(vop3(CVT, 0, V1, abs, neg)),
                _ => w.push(vop1(CVT, 0, V1)),
            }
            w
        }
        Form::Scalar(x) => {
            let [lo, hi] = pair(x);
            vec![
                s_mov(2, LITERAL),
                lo,
                s_mov(3, LITERAL),
                hi,
                vop1(CVT, 0, 2),
            ]
        }
        Form::Operand(code, literal) => {
            let mut w = vec![vop1(CVT, 0, code)];
            w.extend(literal);
            w
        }
    }
}

fn converted(forms: &[Form]) -> Vec<Option<u32>> {
    assert!(forms.len() <= 1024);
    let mut code = vec![
        s_mov(5, 128),
        0xF408_0202,
        0xFA00_0000,
    ];
    for (i, &form) in forms.iter().enumerate() {
        code.extend(words(form));
        code.extend([0xE070_0000 | (4 * i as u32), 0x8002_0000]);
    }
    code.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 1,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (p, st) = range::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = st.unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        rt_miss: false,
        mac: Default::default(),
    })
    .unwrap();
    assert_eq!(lowered.stored_constants.len(), forms.len());
    lowered.stored_constants
}

fn nearest(x: u64) -> u32 {
    let f = f64::from_bits(x);
    if f.is_nan() {
        let sign = ((x >> 63) as u32) << 31;
        return sign | 0x7FC0_0000 | (x >> 29) as u32 & 0x007F_FFFF;
    }
    (f as f32).to_bits()
}

fn check(values: &[u64], form: impl Fn(u64) -> Form, want: impl Fn(u64) -> u32) {
    for chunk in values.chunks(256) {
        let forms: Vec<Form> = chunk.iter().map(|&x| form(x)).collect();
        for (&x, got) in chunk.iter().zip(converted(&forms)) {
            let want = want(x);
            assert_eq!(
                got,
                Some(want),
                "v_cvt_f32_f64({x:#018x} = {:e}): want {want:#010x}",
                f64::from_bits(x),
            );
        }
    }
}

fn edges() -> Vec<u64> {
    let mut v: Vec<u64> = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.5,
        -123_456.75,
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 1.000_001,
        -f64::from(f32::MAX) * 1.000_001,
        1e300,
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        f64::from(f32::MIN_POSITIVE) * 0.75,
        f64::from(f32::from_bits(0x007F_FFFF)),
        f64::from(f32::from_bits(1)),
        1e-200,
        -1e-200,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]
    .iter()
    .map(|x: &f64| x.to_bits())
    .collect();
    v.extend([
        0x3FF0_0000_1000_0000,
        0x3FF0_0000_3000_0000,
        0x3FF0_0000_1000_0001,
        0x3FF0_0000_0FFF_FFFF,
        0x47EF_FFFF_F000_0000,
        0x47EF_FFFF_EFFF_FFFF,
        0x380F_FFFF_F000_0000,
        0x3690_0000_0000_0000,
        0x3690_0000_0000_0001,
        0xB690_0000_0000_0001,
        0x368F_FFFF_FFFF_FFFF,
        0x36A8_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x000F_FFFF_FFFF_FFFF,
        0x7FF8_0000_0000_0000,
        0x7FF0_0000_0000_0001,
        0xFFF0_0000_2000_0000,
        0xFFF4_5678_9ABC_DEF0,
        0x7FFF_FFFF_FFFF_FFFF,
    ]);
    v
}

fn spread(n: usize) -> Vec<u64> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let ranges = [
        (0u64, 2047u64),
        (870, 900),
        (1020, 1026),
        (1146, 1153),
        (0, 2),
        (2045, 2047),
    ];
    let mut out = Vec::new();
    for (low, high) in ranges {
        for i in 0..n {
            let r = next();
            let exponent = low + (r >> 52) % (high - low + 1);
            let mut fraction = next() & 0x000F_FFFF_FFFF_FFFF;
            match i % 4 {
                1 => fraction = fraction & !0x1FFF_FFFF | 0x1000_0000,
                2 => fraction = (fraction & !0x1FFF_FFFF | 0x1000_0000) + (r & 2) - 1,
                3 => fraction &= next() & next(),
                _ => {}
            }
            out.push(r & 1 << 63 | exponent << 52 | fraction);
        }
    }
    out
}

#[test]
fn v_cvt_f32_f64_gives_the_nearest_float_in_integer_steps() {
    let edges = edges();
    check(&edges, Form::Vector, nearest);
    check(&edges, Form::Scalar, nearest);
    check(&spread(2048), Form::Vector, nearest);
}

#[test]
fn v_cvt_f32_f64_takes_the_absolute_value_then_the_negative() {
    let mut values = edges();
    values.extend(spread(64));
    const SIGN: u64 = 1 << 63;
    check(&values, |x| Form::Modified(x, true, false), |x| nearest(x & !SIGN));
    check(&values, |x| Form::Modified(x, false, true), |x| nearest(x ^ SIGN));
    check(&values, |x| Form::Modified(x, true, true), |x| nearest(x | SIGN));
    check(&values, |x| Form::Modified(x, false, false), nearest);
}

#[test]
fn v_cvt_f32_f64_reads_inline_constants_and_a_literal_as_the_high_dword() {
    let inline = [
        (128, 0.0f32),
        (240, 0.5),
        (241, -0.5),
        (242, 1.0),
        (243, -1.0),
        (244, 2.0),
        (245, -2.0),
        (246, 4.0),
        (247, -4.0),
        (248, (1.0 / std::f64::consts::TAU) as f32),
    ];
    let mut forms: Vec<Form> = inline.iter().map(|&(c, _)| Form::Operand(c, None)).collect();
    let mut want: Vec<u32> = inline.iter().map(|&(_, f)| f.to_bits()).collect();
    for x in [100.0f64, -0.375, 65_536.0] {
        assert_eq!(x.to_bits() as u32, 0);
        forms.push(Form::Operand(LITERAL, Some((x.to_bits() >> 32) as u32)));
        want.push((x as f32).to_bits());
    }
    let got = converted(&forms);
    for (i, (got, want)) in got.into_iter().zip(want).enumerate() {
        assert_eq!(got, Some(want), "operand {i}");
    }
}

fn count_of_lanes(high: u32) -> Vec<u32> {
    const fn sop1(sdst: u32, op: u32, src: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | src
    }
    const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
        [0xD400_0000 | op << 16 | dst, src0 | src1 << 9 | src2 << 18]
    }
    const fn v(reg: u32) -> u32 {
        256 + reg
    }
    const K0: u32 = 128;
    const DPP8: u32 = 0xE9;
    const DPP16: u32 = 0xFA;
    const VCC: u32 = 106;
    let add = vop3(0x164, 2, v(4), v(2), 0);
    let mut w = vec![
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0A02,
        0xFA00_0040,
        0xBF8C_C07F,
        0x3420_0085,
        0x7D82_009D,
        vop1(1, 19, K0),
        vop1(1, 20, LITERAL),
        high,
        sop1(6, 0x25, 193),
        vop1(1, 2, K0),
        vop1(1, 3, K0),
        0x8788_066A,
    ];
    assert_eq!(w[13] & 0xFF, VCC);
    w.extend(vop3(0x101, 2, v(2), v(19), 8));
    w.extend(vop3(0x101, 3, v(3), v(20), 8));
    for lanes in [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 2, 0, 0, 6, 6, 4, 4],
        [4, 4, 4, 4, 0, 0, 0, 0],
    ] {
        let sel = (0..8).fold(0, |s, i| s | lanes[i] << (3 * i));
        w.extend([
            vop1(1, 4, DPP8),
            sel << 8 | 2,
            vop1(1, 5, DPP8),
            sel << 8 | 3,
        ]);
        w.extend(add);
    }
    let mirror = 0xFF00_0000 | 1 << 19 | 0x140 << 8;
    w.extend([vop1(1, 4, DPP16), mirror | 2, vop1(1, 5, DPP16), mirror | 3]);
    w.extend(add);
    w.extend(vop3(0x378, 4, v(2), K0, K0));
    w.extend(vop3(0x378, 5, v(3), K0, K0));
    w.extend(add);
    w.extend(vop3(0x360, 8, v(2), K0 + 32, 0));
    w.extend(vop3(0x360, 9, v(3), K0 + 32, 0));
    w.extend(vop3(0x164, 2, 8, v(2), 0));
    w.extend(vop3(0x360, 8, v(2), K0, 0));
    w.extend(vop3(0x360, 9, v(3), K0, 0));
    w.extend([
        sop1(12, 0x03, 8),
        sop1(13, 0x03, 9),
        sop1(126, 0x04, 6),
        vop1(CVT, 1, 12),
        0xE070_1000,
        0x800A_0110,
        S_ENDPGM,
    ]);
    w
}

fn lowered_wave64(words: &[u32], host_wave32: bool) -> Result<lower::Lowered, crate::ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32,
        narrow_waves: false,
        rt_miss: false,
        mac: Default::default(),
    })
}

#[test]
fn the_count_of_lanes_is_the_expansion_its_comments_say() {
    let code: Vec<u8> = count_of_lanes(0x3FF0_0000)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let all = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect::<Vec<_>>()
        .join("\n");
    for want in [
        "v_cmp_lt_u32 vcc, 29, v0",
        "v_mov_b32 v19, 0",
        "v_mov_b32 v20, lit(0x3ff00000)",
        "s_or_saveexec_b64 s[6:7], -1",
        "v_add_f64 v[2:3], v[4:5], v[2:3]",
        "v_cvt_f32_f64 v1, s[12:13]",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
}

#[test]
fn a_whole_wave_sum_of_the_64_bit_float_one_translates() {
    let words = count_of_lanes(0x3FF0_0000);
    let whole = lowered_wave64(&words, false).expect("one wave64");
    assert!(whole.wave_ops);
    assert_eq!(whole.wave_size, Some(64));
    assert_eq!(whole.stored_constants, [None]);
    // In-step block on wave32 host: exact cross-half reduction via reduce_across!
    let halves = lowered_wave64(&words, true).expect("in halves");
    assert!(halves.wave_ops);
    assert_eq!(halves.wave_size, Some(32));
}

#[test]
fn a_whole_wave_sum_of_other_64_bit_floats_is_refused() {
    for high in [0x3FF8_0000, 0x4000_0000, 0xBFF0_0000, 0] {
        let why = lowered_wave64(&count_of_lanes(high), false)
            .map(drop)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("a whole-wave sum of 64-bit floats other than of the constant 1.0"),
            "{high:#x}: {why}"
        );
    }
}

#[test]
fn a_count_becomes_a_64_bit_float_in_integer_steps() {
    let counts = (0..=4096u32)
        .chain((12..21).flat_map(|b| [(1 << b) - 1, 1 << b, (1 << b) + 1]))
        .chain([(1 << 21) - 1]);
    for n in counts {
        let mut m = Module::default();
        let block = m.new_block();
        let k = m.i32(n);
        let high = lower::count_f64_high(&mut m, block, k);
        let want = f64::from(n).to_bits();
        assert_eq!(want as u32, 0, "{n}");
        assert_eq!(m.constant_value(high), Some((want >> 32) as u32), "{n}");
    }
}
