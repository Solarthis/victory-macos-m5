//! A reference interpreter for one console wave64 compute group, for
//! checking translations on a host of 32-lane waves: the program as the
//! console runs it (one program counter, 64 lanes under EXEC, each
//! instruction finished by every lane before the next), over buffers,
//! constant buffers and LDS. A group of several console waves runs them in
//! turn, each up to its next `s_barrier` (or its end), over one LDS and one
//! set of resources; writes of two waves to one dword between the same
//! barriers race on the console too.
//!
//! It covers the instructions of the shaders it checks and stops on any
//! other, so an unchecked instruction cannot pass for a checked one.
//! Lanes take an instruction in ascending order, which is what decides the
//! results of atomics and of stores to one address from several lanes.

use std::collections::{BTreeSet, HashMap};

use crate::gfx10::{self, Dpp, Fields, Instruction, NULL, Operand, Valu};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, UsedResource};
use crate::{Container, FourCC};

const LANES: usize = 64;
const VCC: u8 = 106;
const M0: u8 = 124;
const EXEC: u8 = 126;
/// A descriptor as `s_load_dwordx4` from a table gives it here: this in the
/// first dword, the resource's number in the low bits.
const DESCRIPTOR: u32 = 0xD500_0000;
/// The low dword of the address of root parameter `slot`'s table.
const fn table_address(slot: u8) -> u32 {
    0x0100_0000 * (slot as u32 + 1)
}

/// A bound resource: a used-resource entry's data.
pub(super) struct Resource {
    pub used: UsedResource,
    pub data: Vec<u32>,
    /// Its elements' bytes as the host views it: 16 for a typed view, the
    /// stride of a structured one, 1 for a raw one.
    pub stride: u32,
    pub typed: bool,
    /// A texture's shape; `None` for a buffer.
    pub image: Option<Image>,
}

/// A bound texture: its GFX10 dimension (0 1D, 1 2D, 2 3D, 3 cube, 5 2D
/// array), size (the third: depth or slices), whether its texels are one
/// unsigned dword (atomics) rather than four floats, and whether it is
/// sampled, which then holds one colour everywhere, so that where and how a
/// sample reads does not matter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Image {
    pub dim: u8,
    pub size: [u32; 3],
    pub uint: bool,
    pub sampled: bool,
}

/// How the program accesses a resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// The element bytes of the view, and whether it is typed.
    Buffer(u32, bool),
    Image(Image),
}

/// The inputs of a run: the user-data dwords by SGPR, the resources, and
/// the group's id.
pub(super) struct Inputs {
    pub resources: Vec<Resource>,
    pub user: [u32; 32],
    pub group: [u32; 3],
}

/// What a run saw, to tell how much of the program it checked.
#[derive(Default)]
pub(super) struct Seen {
    pub instructions: usize,
    /// Branch and first-lane instructions run with EXEC holding some lanes
    /// but not all.
    pub divergent: usize,
    pub offsets: BTreeSet<usize>,
    /// Atomics returning the old value run by several lanes at once: which
    /// lane gets which depends on the order the lanes are served in, which a
    /// host need not share with the console.
    pub ordered: usize,
    /// By resource and dword, the last store there.
    pub stores: HashMap<(usize, usize), Store>,
}

/// The last store to a dword: the instruction, how many it was in the run,
/// the last lane, and every value its lanes stored there. Lanes of one
/// instruction storing different values to one address race on any GPU: the
/// console's hardware settles it by lane, a host may not.
pub(super) struct Store {
    pub offset: usize,
    pub step: usize,
    pub lane: usize,
    pub values: Vec<u32>,
    /// The console wave that stored last, and how many barriers it had
    /// passed.
    wave: (usize, usize),
}

struct Wave<'a> {
    s: [u32; 128],
    scc: bool,
    v: Vec<[u32; LANES]>,
    lds: Vec<u32>,
    inputs: &'a mut Inputs,
    /// The instruction being run: its offset and number.
    at: (usize, usize),
    stores: HashMap<(usize, usize), Store>,
    ordered: usize,
    /// The console wave running, and how many barriers it has passed.
    wave: (usize, usize),
    /// Whether the group holds several console waves.
    several: bool,
}

/// What each console wave of a group keeps to itself while another runs.
struct Registers {
    s: [u32; 128],
    scc: bool,
    v: Vec<[u32; LANES]>,
    pc: usize,
    barriers: usize,
    done: bool,
}

fn flush(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

fn f(x: u32) -> f32 {
    flush(f32::from_bits(x))
}

fn b(x: f32) -> u32 {
    flush(x).to_bits()
}

pub(super) fn f16_to_f32(h: u32) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (exp, man) = (h >> 10 & 31, h & 0x3FF);
    sign * match exp {
        0 => man as f32 * 2f32.powi(-24),
        31 if man == 0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// Round to nearest, ties to even.
pub(super) fn f32_to_f16(x: f32) -> u32 {
    let bits = x.to_bits();
    let sign = bits >> 16 & 0x8000;
    if x.is_nan() {
        return sign | 0x7E00;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    if a < 2f32.powi(-14) {
        let m = (a * 2f32.powi(24)).round_ties_even() as u32;
        return sign | m;
    }
    let e = (bits >> 23 & 0xFF) as i32 - 127;
    let m = bits & 0x7F_FFFF;
    let mut h = ((e + 15) as u32) << 10 | m >> 13;
    let rest = m & 0x1FFF;
    if rest > 0x1000 || rest == 0x1000 && h & 1 == 1 {
        h += 1;
    }
    sign | h
}

fn inline(code: u8) -> u32 {
    match code {
        128..=192 => u32::from(code - 128),
        193..=208 => (-(i32::from(code) - 192)) as u32,
        240 => 0.5f32.to_bits(),
        241 => (-0.5f32).to_bits(),
        242 => 1.0f32.to_bits(),
        243 => (-1.0f32).to_bits(),
        244 => 2.0f32.to_bits(),
        245 => (-2.0f32).to_bits(),
        246 => 4.0f32.to_bits(),
        247 => (-4.0f32).to_bits(),
        248 => 0x3E22_F983,
        _ => panic!("inline constant {code}"),
    }
}

impl Wave<'_> {
    fn sreg(&self, code: u8) -> u32 {
        match code {
            NULL => 0,
            c => self.s[c as usize],
        }
    }

    fn set_sreg(&mut self, code: u8, x: u32) {
        if code != NULL {
            self.s[code as usize] = x;
        }
    }

    fn pair(&self, code: u8) -> u64 {
        if code == NULL {
            return 0;
        }
        u64::from(self.s[code as usize]) | u64::from(self.s[code as usize + 1]) << 32
    }

    fn set_pair(&mut self, code: u8, x: u64) {
        if code != NULL {
            self.s[code as usize] = x as u32;
            self.s[code as usize + 1] = (x >> 32) as u32;
        }
    }

    fn exec(&self) -> u64 {
        self.pair(EXEC)
    }

    fn scalar(&self, op: Operand) -> u32 {
        match op {
            Operand::Scalar { code, .. } => self.sreg(code),
            Operand::Const(c) => inline(c),
            Operand::Literal(x) => x,
            _ => panic!("not a scalar operand: {op:?}"),
        }
    }

    fn scalar64(&self, op: Operand) -> u64 {
        match op {
            Operand::Scalar { code, .. } => self.pair(code),
            Operand::Const(c @ 128..=208) => i64::from(inline(c) as i32) as u64,
            Operand::Literal(x) => u64::from(x),
            _ => panic!("not a 64-bit operand: {op:?}"),
        }
    }

    /// Lane `l` of source `op` (dword `k` of a register range).
    fn lane(&self, op: Operand, l: usize, k: usize) -> u32 {
        match op {
            Operand::Vector { reg, .. } => self.v[reg as usize + k][l],
            other => self.scalar(other),
        }
    }

    fn resource(&self, op: Operand) -> usize {
        let Operand::Scalar { code, .. } = op else {
            panic!("a descriptor operand");
        };
        let word = self.sreg(code);
        assert_eq!(word & 0xFF00_0000, DESCRIPTOR, "not a loaded descriptor");
        (word & 0xFF_FFFF) as usize
    }

    /// `s_load_dwordx4` of a descriptor from a table.
    fn load_descriptor(&mut self, inst: &Instruction, fields: &Fields) {
        let Fields::Smem {
            data: Some(Operand::Scalar { code: d, dwords }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = *fields
        else {
            panic!("s_load: {}", inst.text(true));
        };
        assert!(
            dwords == 4 || dwords == 8,
            "only descriptors load from memory here"
        );
        assert_eq!(self.sreg(base + 1), 0, "a table address's high dword");
        let extra = self.scalar(soffset);
        let at = self
            .sreg(base)
            .wrapping_add(offset as u32)
            .wrapping_add(extra);
        let slot = (at >> 24) as u8 - 1;
        let dword = (at - table_address(slot)) / 4;
        let n = self
            .inputs
            .resources
            .iter()
            .position(|r| {
                r.used.root == RootType::Table
                    && r.used.slot == slot
                    && r.used.table_offset_dwords == dword
            })
            .unwrap_or_else(|| panic!("no resource at slot {slot} dword {dword}"));
        self.set_sreg(d, DESCRIPTOR | n as u32);
        for k in 1..dwords {
            self.set_sreg(d + k, 0);
        }
    }

    fn smem(&mut self, inst: &Instruction, fields: &Fields) {
        let name = inst.name().unwrap_or("");
        if name.starts_with("s_load_") {
            return self.load_descriptor(inst, fields);
        }
        assert!(name.starts_with("s_buffer_load_"), "{name}");
        let Fields::Smem {
            data: Some(Operand::Scalar { code: d, dwords }),
            base,
            offset,
            soffset,
            ..
        } = *fields
        else {
            panic!("{name}");
        };
        let r = self.resource(base);
        let at = (offset as u32).wrapping_add(self.scalar(soffset)) / 4;
        let values: Vec<u32> = (0..u32::from(dwords))
            .map(|k| {
                self.inputs.resources[r]
                    .data
                    .get(at.wrapping_add(k) as usize)
                    .copied()
                    .unwrap_or(0)
            })
            .collect();
        for (k, x) in (0..).zip(values) {
            self.set_sreg(d + k, x);
        }
    }

    fn salu(&mut self, inst: &Instruction, fields: &Fields) {
        let name = inst.name().unwrap_or("");
        let Fields::Sop { dst, src, imm } = fields else {
            panic!("{name}");
        };
        if name.starts_with("s_setreg") || name.starts_with("s_waitcnt") {
            return;
        }
        let d = match dst {
            Some(Operand::Scalar { code, .. }) => *code,
            _ => NULL,
        };
        if name == "s_addk_i32" {
            let (r, o) = (self.sreg(d) as i32).overflowing_add(i32::from(imm.unwrap() as i16));
            self.scc = o;
            return self.set_sreg(d, r as u32);
        }
        if name == "s_movk_i32" {
            return self.set_sreg(d, imm.unwrap() as i16 as i32 as u32);
        }
        if name == "s_mulk_i32" {
            let r = self.sreg(d).wrapping_mul(imm.unwrap() as i16 as i32 as u32);
            return self.set_sreg(d, r);
        }
        if let Some(test) = name.strip_prefix("s_cmpk_") {
            let (op, ty) = test.split_once('_').unwrap();
            let a = self.scalar(src[0]);
            let order = if ty == "i32" {
                (a as i32).cmp(&i32::from(imm.unwrap() as i16))
            } else {
                a.cmp(&u32::from(imm.unwrap()))
            };
            self.scc = ordered(op, order);
            return;
        }
        if name == "s_andn2_wrexec_b64" {
            let new = self.scalar64(src[0]) & !self.exec();
            self.set_pair(EXEC, new);
            self.set_pair(d, new);
            self.scc = new != 0;
            return;
        }
        if name == "s_lshl_b64" || name == "s_lshr_b64" {
            let (a, c) = (self.scalar64(src[0]), self.scalar(src[1]) & 63);
            let r = if name == "s_lshl_b64" { a << c } else { a >> c };
            self.scc = r != 0;
            return self.set_pair(d, r);
        }
        if let Some(op) = name
            .strip_suffix("_saveexec_b64")
            .and_then(|n| n.strip_prefix("s_"))
        {
            let a = self.scalar64(src[0]);
            let e = self.exec();
            let new = match op {
                "and" => a & e,
                "or" => a | e,
                "xor" => a ^ e,
                "andn2" => a & !e,
                _ => panic!("{name}"),
            };
            self.set_pair(d, e);
            self.set_pair(EXEC, new);
            self.scc = new != 0;
            return;
        }
        if name.ends_with("_b64") || name.ends_with("_i32_b64") {
            let a = self.scalar64(src[0]);
            match name {
                "s_mov_b64" => return self.set_pair(d, a),
                "s_bcnt1_i32_b64" => {
                    self.scc = a != 0;
                    return self.set_sreg(d, a.count_ones());
                }
                "s_ff1_i32_b64" => {
                    let r = if a == 0 { u32::MAX } else { a.trailing_zeros() };
                    return self.set_sreg(d, r);
                }
                "s_not_b64" => {
                    self.scc = !a != 0;
                    return self.set_pair(d, !a);
                }
                "s_wqm_b64" => {
                    let r = (0..16).fold(0u64, |r, q| {
                        r | if a >> (4 * q) & 15 != 0 {
                            15 << (4 * q)
                        } else {
                            0
                        }
                    });
                    self.scc = r != 0;
                    return self.set_pair(d, r);
                }
                _ => {}
            }
            let c = self.scalar64(src[1]);
            if name == "s_cselect_b64" {
                let r = if self.scc { a } else { c };
                return self.set_pair(d, r);
            }
            if name == "s_cmp_eq_u64" || name == "s_cmp_lg_u64" {
                self.scc = (a == c) == (name == "s_cmp_eq_u64");
                return;
            }
            let r = match name {
                "s_and_b64" => a & c,
                "s_or_b64" => a | c,
                "s_xor_b64" => a ^ c,
                "s_andn2_b64" => a & !c,
                "s_orn2_b64" => a | !c,
                "s_nand_b64" => !(a & c),
                "s_nor_b64" => !(a | c),
                "s_xnor_b64" => !(a ^ c),
                _ => panic!("{name}"),
            };
            self.scc = r != 0;
            return self.set_pair(d, r);
        }
        let a = self.scalar(src[0]);
        match name {
            "s_mov_b32" => return self.set_sreg(d, a),
            "s_bitset1_b32" => {
                let r = self.sreg(d) | 1 << (a & 31);
                return self.set_sreg(d, r);
            }
            "s_flbit_i32_b32" => {
                let r = if a == 0 { u32::MAX } else { a.leading_zeros() };
                return self.set_sreg(d, r);
            }
            "s_brev_b32" => return self.set_sreg(d, a.reverse_bits()),
            "s_not_b32" => {
                self.scc = !a != 0;
                return self.set_sreg(d, !a);
            }
            "s_bcnt1_i32_b32" => {
                self.scc = a != 0;
                return self.set_sreg(d, a.count_ones());
            }
            "s_ff1_i32_b32" => {
                let r = if a == 0 { u32::MAX } else { a.trailing_zeros() };
                return self.set_sreg(d, r);
            }
            _ => {}
        }
        let c = self.scalar(src[1]);
        if let Some(test) = name.strip_prefix("s_cmp_") {
            let (op, ty) = test.split_once('_').unwrap();
            let order = if ty == "i32" {
                (a as i32).cmp(&(c as i32))
            } else {
                a.cmp(&c)
            };
            self.scc = ordered(op, order);
            return;
        }
        if name == "s_bfm_b32" {
            let r = ((1u32 << (a & 31)) - 1) << (c & 31);
            return self.set_sreg(d, r);
        }
        let scc = |r: u32| Some(r != 0);
        let (r, flag) = match name {
            "s_add_u32" => {
                let (r, o) = a.overflowing_add(c);
                (r, Some(o))
            }
            "s_addc_u32" => {
                let t = u64::from(a) + u64::from(c) + u64::from(self.scc);
                (t as u32, Some(t >> 32 != 0))
            }
            "s_sub_u32" => {
                let (r, o) = a.overflowing_sub(c);
                (r, Some(o))
            }
            "s_add_i32" => {
                let (r, o) = (a as i32).overflowing_add(c as i32);
                (r as u32, Some(o))
            }
            "s_sub_i32" => {
                let (r, o) = (a as i32).overflowing_sub(c as i32);
                (r as u32, Some(o))
            }
            "s_mul_i32" => (a.wrapping_mul(c), None),
            "s_mul_hi_u32" => (((u64::from(a) * u64::from(c)) >> 32) as u32, None),
            "s_and_b32" => (a & c, scc(a & c)),
            "s_or_b32" => (a | c, scc(a | c)),
            "s_xor_b32" => (a ^ c, scc(a ^ c)),
            "s_andn2_b32" => (a & !c, scc(a & !c)),
            "s_lshl_b32" => (a << (c & 31), scc(a << (c & 31))),
            "s_lshr_b32" => (a >> (c & 31), scc(a >> (c & 31))),
            "s_ashr_i32" => {
                let r = ((a as i32) >> (c & 31)) as u32;
                (r, scc(r))
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                let r = bfe(a, c & 31, c >> 16 & 0x7F, name == "s_bfe_i32");
                (r, scc(r))
            }
            "s_min_u32" => (a.min(c), Some(a < c)),
            "s_max_u32" => (a.max(c), Some(a > c)),
            "s_min_i32" => (
                (a as i32).min(c as i32) as u32,
                Some((a as i32) < (c as i32)),
            ),
            "s_max_i32" => (
                (a as i32).max(c as i32) as u32,
                Some((a as i32) > (c as i32)),
            ),
            "s_cselect_b32" => (if self.scc { a } else { c }, None),
            _ => panic!("the model has no {name}"),
        };
        if let Some(x) = flag {
            self.scc = x;
        }
        self.set_sreg(d, r);
    }

    /// The source lane a DPP instruction's lane `l` reads, if it lies in
    /// the group the pattern permutes.
    fn dpp_source(dpp: Dpp, l: usize) -> Option<usize> {
        Some(match dpp {
            Dpp::Lanes { sel, .. } => l & !7 | (sel >> (3 * (l & 7)) & 7) as usize,
            Dpp::Row { ctrl, .. } => {
                let (row, pos) = (l & !15, l & 15);
                let n = usize::from(ctrl & 15);
                match ctrl {
                    0..=0xFF => l & !3 | usize::from(ctrl) >> (2 * (l & 3)) & 3,
                    0x101..=0x10F => return (pos + n < 16).then(|| l + n),
                    0x111..=0x11F => return (pos >= n).then(|| l - n),
                    0x121..=0x12F => row | (pos + 16 - n) & 15,
                    0x140 => l ^ 15,
                    0x141 => l ^ 7,
                    0x150..=0x15F => row | n,
                    0x160..=0x16F => l ^ n,
                    _ => panic!("DPP control {ctrl:#x}"),
                }
            }
        })
    }

    #[allow(clippy::needless_range_loop)]
    fn valu(&mut self, inst: &Instruction, v: &Valu, seen: &mut Seen) {
        let name = inst.name().unwrap_or("");
        let exec = self.exec();
        let active: Vec<usize> = (0..LANES).filter(|l| exec >> l & 1 != 0).collect();
        let dv = match v.dst {
            Some(Operand::Vector { reg, .. }) => Some(reg as usize),
            _ => None,
        };
        let ds = match v.dst {
            Some(Operand::Scalar { code, .. }) => Some(code),
            _ => None,
        };
        match name {
            "v_nop" => return,
            "v_readfirstlane_b32" => {
                if exec != 0 && exec != u64::MAX {
                    seen.divergent += 1;
                }
                let l = if exec == 0 {
                    0
                } else {
                    exec.trailing_zeros() as usize
                };
                let x = self.lane(v.src[0], l, 0);
                return self.set_sreg(ds.expect("an SGPR"), x);
            }
            "v_readlane_b32" => {
                let l = self.scalar(v.src[1]) as usize & 63;
                let x = self.lane(v.src[0], l, 0);
                return self.set_sreg(ds.expect("an SGPR"), x);
            }
            "v_writelane_b32" => {
                let x = self.scalar(v.src[0]);
                let l = self.scalar(v.src[1]) as usize & 63;
                self.v[dv.expect("a VGPR")][l] = x;
                return;
            }
            "v_permlanex16_b32" => {
                let (lo, hi) = (self.scalar(v.src[1]), self.scalar(v.src[2]));
                let from: [u32; LANES] = std::array::from_fn(|l| self.lane(v.src[0], l, 0));
                let (fi, bc) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
                let d = dv.expect("a VGPR");
                for &l in &active {
                    let sel = if l & 15 < 8 { lo } else { hi };
                    let pick = (sel >> (4 * (l & 7)) & 15) as usize;
                    let src = (l & !15 ^ 16) | pick;
                    if fi || exec >> src & 1 != 0 {
                        self.v[d][l] = from[src];
                    } else if bc {
                        self.v[d][l] = 0;
                    }
                }
                return;
            }
            _ => {}
        }
        // Sources, each lane's, after DPP and before modifiers.
        let n = v.src.len();
        let mut src: Vec<[u32; LANES]> = (0..n)
            .map(|k| std::array::from_fn(|l| self.lane(v.src[k], l, 0)))
            .collect();
        // Lanes that write: EXEC, but for DPP's masks and invalid sources.
        let mut writes = exec;
        if let Some(d) = v.dpp {
            let from = src[0];
            for l in 0..LANES {
                let (fi, zero, masks) = match d {
                    Dpp::Lanes { fi, .. } => (fi, true, None),
                    Dpp::Row {
                        fi,
                        bound_ctrl,
                        row_mask,
                        bank_mask,
                        ..
                    } => (fi, bound_ctrl, Some((row_mask, bank_mask))),
                };
                let source = Self::dpp_source(d, l).filter(|&s| fi || exec >> s & 1 != 0);
                match source {
                    Some(s) => src[0][l] = from[s],
                    None if zero => src[0][l] = 0,
                    None => writes &= !(1 << l),
                }
                if let Some((rows, banks)) = masks
                    && (rows >> (l / 16) & 1 == 0 || banks >> ((l / 4) & 3) & 1 == 0)
                {
                    writes &= !(1 << l);
                }
            }
        }
        if let Some(s) = v.sdwa {
            for k in 0..n.min(2) {
                for l in 0..LANES {
                    let x = src[k][l];
                    let (shift, width) = match s.src_sel[k] {
                        b @ 0..=3 => (8 * u32::from(b), 8),
                        4 => (0, 16),
                        5 => (16, 16),
                        _ => (0, 32),
                    };
                    src[k][l] = bfe(x, shift, width, s.sext >> k & 1 != 0);
                }
            }
        }
        if name.starts_with("v_cmp") && name.ends_with("64") {
            let wide = |w: &Self, k: usize, l: usize| -> u64 {
                match v.src[k] {
                    Operand::Vector { .. } => {
                        u64::from(w.lane(v.src[k], l, 0)) | u64::from(w.lane(v.src[k], l, 1)) << 32
                    }
                    other => w.scalar64(other),
                }
            };
            let test = name
                .trim_start_matches("v_cmpx_")
                .trim_start_matches("v_cmp_");
            let (op, ty) = test.rsplit_once('_').unwrap();
            let mut bits = 0u64;
            for &l in &active {
                let (a, c) = (wide(self, 0, l), wide(self, 1, l));
                let order = if ty == "i64" {
                    (a as i64).cmp(&(c as i64))
                } else {
                    a.cmp(&c)
                };
                bits |= u64::from(ordered(op, order)) << l;
            }
            let to = if name.starts_with("v_cmpx") {
                EXEC
            } else {
                ds.expect("a compare's mask")
            };
            return self.set_pair(to, bits);
        }
        if name.starts_with("v_cmp") && name.ends_with("_f16") {
            let test = name
                .trim_start_matches("v_cmpx_")
                .trim_start_matches("v_cmp_");
            let (op, _) = test.rsplit_once('_').unwrap();
            let mut bits = 0u64;
            for &l in &active {
                let x = |k: usize| {
                    let raw = src[k][l];
                    let h = if v.opsel >> k & 1 != 0 {
                        raw >> 16
                    } else {
                        raw & 0xFFFF
                    };
                    let y = f16_to_f32(h);
                    f32::from_bits(self.modified(v, k, y.to_bits()))
                };
                bits |= u64::from(float_test(op, x(0).partial_cmp(&x(1)))) << l;
            }
            let to = if name.starts_with("v_cmpx") {
                EXEC
            } else {
                ds.expect("a compare's mask")
            };
            return self.set_pair(to, bits);
        }
        if name.starts_with("v_cmp") {
            let mut bits = 0u64;
            for &l in &active {
                let (a, c) = (src[0][l], src[1][l]);
                let test = name
                    .trim_start_matches("v_cmpx_")
                    .trim_start_matches("v_cmp_");
                let r = if test == "class_f32" {
                    class(self.modified(v, 0, a), c)
                } else {
                    let (op, ty) = test.rsplit_once('_').unwrap();
                    let order = match ty {
                        "f32" => f32::from_bits(self.modified(v, 0, a))
                            .partial_cmp(&f32::from_bits(self.modified(v, 1, c))),
                        "i32" => Some((a as i32).cmp(&(c as i32))),
                        "u32" => Some(a.cmp(&c)),
                        _ => panic!("{name}"),
                    };
                    if ty == "f32" {
                        float_test(op, order)
                    } else {
                        ordered(op, order.expect("integers compare"))
                    }
                };
                bits |= u64::from(r) << l;
            }
            let to = if name.starts_with("v_cmpx") {
                EXEC
            } else {
                ds.expect("a compare's mask")
            };
            return self.set_pair(to, bits);
        }
        let d = dv.unwrap_or_else(|| panic!("{name} without a VGPR result"));
        if name == "v_lshlrev_b64" {
            let Operand::Vector { .. } = v.src[1] else {
                panic!("{name} of a scalar");
            };
            for &l in &active {
                let x = u64::from(self.lane(v.src[1], l, 0))
                    | u64::from(self.lane(v.src[1], l, 1)) << 32;
                let r = x << (src[0][l] & 63);
                self.v[d][l] = r as u32;
                self.v[d + 1][l] = (r >> 32) as u32;
            }
            return;
        }
        if name.contains("_co_") {
            let carry_in = v.src.get(2).map(|&o| match o {
                Operand::Scalar { code, .. } => self.pair(code),
                _ => panic!("a carry-in"),
            });
            let mut out = 0u64;
            for &l in &active {
                let (mut a, mut c) = (src[0][l], src[1][l]);
                if name.starts_with("v_subrev") {
                    std::mem::swap(&mut a, &mut c);
                }
                let i = carry_in
                    .filter(|_| name.contains("_ci_"))
                    .map_or(0, |m| (m >> l & 1) as u32);
                let (r, over) = if name.starts_with("v_add") {
                    let t = u64::from(a) + u64::from(c) + u64::from(i);
                    (t as u32, t >> 32 != 0)
                } else {
                    let t = i64::from(a) - i64::from(c) - i64::from(i);
                    (t as u32, t < 0)
                };
                self.v[d][l] = r;
                out |= u64::from(over) << l;
            }
            if let Some(Operand::Scalar { code, .. }) = v.carry {
                self.set_pair(code, out);
            }
            return;
        }
        if name.starts_with("v_pk_") {
            for &l in &active {
                let half = |k: usize, high: bool| -> f32 {
                    let sel = if high { v.opsel_hi } else { v.opsel };
                    let raw = src[k][l];
                    let h = if sel >> k & 1 != 0 {
                        raw >> 16
                    } else {
                        raw & 0xFFFF
                    };
                    let x = f16_to_f32(h);
                    let neg = if high { v.neg_hi } else { v.neg };
                    if neg >> k & 1 != 0 { -x } else { x }
                };
                let mut r = [0; 2];
                for (i, high) in [false, true].into_iter().enumerate() {
                    let mut x = match name {
                        "v_pk_add_f16" => half(0, high) + half(1, high),
                        "v_pk_mul_f16" => half(0, high) * half(1, high),
                        "v_pk_fma_f16" => half(0, high).mul_add(half(1, high), half(2, high)),
                        "v_pk_max_f16" => half(0, high).max(half(1, high)),
                        "v_pk_min_f16" => half(0, high).min(half(1, high)),
                        _ => panic!("the model has no {name}"),
                    };
                    if v.clamp {
                        x = clamp(x);
                    }
                    r[i] = f32_to_f16(x);
                }
                self.v[d][l] = r[0] | r[1] << 16;
            }
            return;
        }
        if name.ends_with("_f16")
            && !name.starts_with("v_cvt")
            && !name.starts_with("v_pack")
            && !name.contains("mix")
        {
            for &l in &active {
                let x = |k: usize| -> f32 {
                    let raw = src[k][l];
                    let h = if v.opsel >> k & 1 != 0 {
                        raw >> 16
                    } else {
                        raw & 0xFFFF
                    };
                    let mut x = f16_to_f32(h);
                    if v.abs >> k & 1 != 0 {
                        x = x.abs();
                    }
                    if v.neg >> k & 1 != 0 { -x } else { x }
                };
                let high = v.opsel & 8 != 0;
                let old = self.v[d][l];
                let own = f16_to_f32(if high { old >> 16 } else { old & 0xFFFF });
                let mut r = match name {
                    "v_add_f16" => x(0) + x(1),
                    "v_sub_f16" => x(0) - x(1),
                    "v_subrev_f16" => x(1) - x(0),
                    "v_mul_f16" => x(0) * x(1),
                    "v_max_f16" => x(0).max(x(1)),
                    "v_min_f16" => x(0).min(x(1)),
                    "v_rcp_f16" => 1.0 / x(0),
                    "v_fma_f16" => x(0).mul_add(x(1), x(2)),
                    "v_fmac_f16" => x(0).mul_add(x(1), own),
                    _ => panic!("the model has no {name}"),
                };
                if v.clamp {
                    r = clamp(r);
                }
                let r = f32_to_f16(r);
                self.v[d][l] = if high {
                    old & 0xFFFF | r << 16
                } else {
                    old & 0xFFFF_0000 | r
                };
            }
            return;
        }
        if name.starts_with("v_fma_mix") {
            for &l in &active {
                let x: Vec<f32> = (0..3)
                    .map(|k| {
                        let raw = src[k][l];
                        let mut y = if v.opsel_hi >> k & 1 != 0 {
                            let half = if v.opsel >> k & 1 != 0 {
                                raw >> 16
                            } else {
                                raw
                            };
                            f16_to_f32(half & 0xFFFF)
                        } else {
                            f(raw)
                        };
                        if v.neg_hi >> k & 1 != 0 || v.abs >> k & 1 != 0 {
                            y = y.abs();
                        }
                        if v.neg >> k & 1 != 0 {
                            y = -y;
                        }
                        y
                    })
                    .collect();
                let mut r = x[0].mul_add(x[1], x[2]);
                if v.clamp {
                    r = clamp(r);
                }
                self.v[d][l] = match name {
                    "v_fma_mix_f32" => b(r),
                    "v_fma_mixlo_f16" => self.v[d][l] & 0xFFFF_0000 | f32_to_f16(r),
                    "v_fma_mixhi_f16" => self.v[d][l] & 0xFFFF | f32_to_f16(r) << 16,
                    _ => panic!("{name}"),
                };
            }
            return;
        }
        let mask = v.src.get(2).and_then(|&o| match o {
            Operand::Scalar { code, .. } if name.starts_with("v_cndmask") => Some(self.pair(code)),
            _ => None,
        });
        let mbcnt = matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")
            .then(|| self.scalar_or(v.src[0]));
        let old = self.v[d];
        for l in 0..LANES {
            if writes >> l & 1 == 0 {
                continue;
            }
            let raw = |k: usize| src.get(k).map_or(0, |s| s[l]);
            let x = |k: usize| f(self.modified(v, k, raw(k)));
            let (a, c) = (raw(0), if n > 1 { raw(1) } else { 0 });
            let e = if n > 2 { raw(2) } else { 0 };
            let float = |r: f32| {
                let r = match v.omod {
                    1 => r * 2.0,
                    2 => r * 4.0,
                    3 => r * 0.5,
                    _ => r,
                };
                b(if v.clamp { clamp(r) } else { r })
            };
            let legacy = |p: f32, q: f32| if p == 0.0 || q == 0.0 { 0.0 } else { p * q };
            let r = match name {
                "v_mov_b32" => self.modified(v, 0, a),
                "v_add_f32" => float(x(0) + x(1)),
                "v_sub_f32" => float(x(0) - x(1)),
                "v_subrev_f32" => float(x(1) - x(0)),
                "v_mul_f32" => float(x(0) * x(1)),
                "v_mul_legacy_f32" => float(legacy(x(0), x(1))),
                "v_fmac_f32" => float(x(0).mul_add(x(1), f(old[l]))),
                "v_fma_f32" => float(x(0).mul_add(x(1), x(2))),
                "v_max_f32" => float(x(0).max(x(1))),
                "v_min_f32" => float(x(0).min(x(1))),
                "v_max3_f32" => float(x(0).max(x(1)).max(x(2))),
                "v_min3_f32" => float(x(0).min(x(1)).min(x(2))),
                "v_rcp_f32" | "v_rcp_iflag_f32" => float(1.0 / x(0)),
                "v_rsq_f32" => float(1.0 / x(0).sqrt()),
                "v_sqrt_f32" => float(x(0).sqrt()),
                "v_sin_f32" => float(turns(x(0)).sin()),
                "v_cos_f32" => float(turns(x(0)).cos()),
                "v_log_f32" => float(x(0).log2()),
                "v_exp_f32" => float(x(0).exp2()),
                "v_fract_f32" => float((x(0) - x(0).floor()).min(f32::from_bits(0x3F7F_FFFF))),
                "v_trunc_f32" => float(x(0).trunc()),
                "v_ceil_f32" => float(x(0).ceil()),
                "v_floor_f32" => float(x(0).floor()),
                "v_rndne_f32" => float(x(0).round_ties_even()),
                "v_cvt_f32_i32" => float(a as i32 as f32),
                "v_cvt_f32_u32" => float(a as f32),
                "v_cvt_i32_f32" => x(0) as i32 as u32,
                "v_cvt_u32_f32" => x(0) as u32,
                "v_cvt_f32_ubyte0" => float((a & 0xFF) as f32),
                "v_cvt_f32_ubyte1" => float((a >> 8 & 0xFF) as f32),
                "v_cvt_f32_ubyte2" => float((a >> 16 & 0xFF) as f32),
                "v_cvt_f32_ubyte3" => float((a >> 24) as f32),
                "v_cvt_pk_u8_f32" => {
                    let shift = 8 * (c & 3);
                    let byte = x(0).round_ties_even().clamp(0.0, 255.0) as u32;
                    e & !(0xFF << shift) | byte << shift
                }
                "v_cvt_f16_f32" => f32_to_f16(x(0)),
                "v_cvt_f32_f16" => float(f16_to_f32(a & 0xFFFF)),
                "v_cndmask_b32" => {
                    let on = mask.expect("a select's mask") >> l & 1 != 0;
                    self.modified(v, usize::from(on), raw(usize::from(on)))
                }
                "v_add_nc_u32" => a.wrapping_add(c),
                "v_sub_nc_u32" => a.wrapping_sub(c),
                "v_subrev_nc_u32" => c.wrapping_sub(a),
                "v_and_b32" => a & c,
                "v_or_b32" => a | c,
                "v_xor_b32" => a ^ c,
                "v_xnor_b32" => !(a ^ c),
                "v_not_b32" => !a,
                "v_lshlrev_b32" => c << (a & 31),
                "v_lshrrev_b32" => c >> (a & 31),
                "v_ashrrev_i32" => ((c as i32) >> (a & 31)) as u32,
                "v_mul_lo_u32" => a.wrapping_mul(c),
                "v_mul_hi_u32" => ((u64::from(a) * u64::from(c)) >> 32) as u32,
                "v_mul_u32_u24" => (a & 0xFF_FFFF).wrapping_mul(c & 0xFF_FFFF),
                "v_mad_u32_u24" => (a & 0xFF_FFFF).wrapping_mul(c & 0xFF_FFFF).wrapping_add(e),
                "v_add3_u32" => a.wrapping_add(c).wrapping_add(e),
                "v_lshl_add_u32" => (a << (c & 31)).wrapping_add(e),
                "v_add_lshl_u32" => a.wrapping_add(c) << (e & 31),
                "v_lshl_or_b32" => a << (c & 31) | e,
                "v_and_or_b32" => a & c | e,
                "v_or3_b32" => a | c | e,
                "v_xad_u32" => (a ^ c).wrapping_add(e),
                "v_min_u32" => a.min(c),
                "v_max_u32" => a.max(c),
                "v_min_i32" => (a as i32).min(c as i32) as u32,
                "v_max_i32" => (a as i32).max(c as i32) as u32,
                "v_med3_u32" => a.min(c).max(a.max(c).min(e)),
                "v_med3_i32" => {
                    let (a, c, e) = (a as i32, c as i32, e as i32);
                    a.min(c).max(a.max(c).min(e)) as u32
                }
                "v_med3_f32" => float(x(0).min(x(1)).max(x(0).max(x(1)).min(x(2)))),
                "v_max3_u32" => a.max(c).max(e),
                "v_min3_u32" => a.min(c).min(e),
                "v_mac_f32" => float(flush(x(0) * x(1)) + f(old[l])),
                "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" => float(flush(x(0) * x(1)) + x(2)),
                "v_mad_legacy_f32" => float(flush(legacy(x(0), x(1))) + x(2)),
                "v_fmaak_f32" | "v_fmamk_f32" => float(x(0).mul_add(x(1), x(2))),
                "v_cubeid_f32" => float(cube(x(0), x(1), x(2)).0),
                "v_cubesc_f32" => float(cube(x(0), x(1), x(2)).1),
                "v_cubetc_f32" => float(cube(x(0), x(1), x(2)).2),
                "v_cubema_f32" => float(cube(x(0), x(1), x(2)).3),
                "v_bcnt_u32_b32" => a.count_ones().wrapping_add(c),
                "v_ffbl_b32" => {
                    if a == 0 {
                        u32::MAX
                    } else {
                        a.trailing_zeros()
                    }
                }
                "v_bfm_b32" => ((1u32 << (a & 31)) - 1) << (c & 31),
                "v_alignbit_b32" => ((u64::from(a) << 32 | u64::from(c)) >> (e & 31)) as u32,
                "v_alignbyte_b32" => ((u64::from(a) << 32 | u64::from(c)) >> (8 * (e & 3))) as u32,
                "v_perm_b32" => (0..4).fold(0, |r, k| {
                    let both = u64::from(a) << 32 | u64::from(c);
                    let sel = e >> (8 * k) & 0xFF;
                    let byte = match sel {
                        0..=7 => (both >> (8 * sel)) as u32 & 0xFF,
                        8..=11 => {
                            let at = 16 * (sel - 8) + 15;
                            if both >> at & 1 != 0 { 0xFF } else { 0 }
                        }
                        12 => 0,
                        _ => 0xFF,
                    };
                    r | byte << (8 * k)
                }),
                "v_mul_i32_i24" => {
                    let wide = |x: u32| (x << 8) as i32 >> 8;
                    wide(a).wrapping_mul(wide(c)) as u32
                }
                "v_pack_b32_f16" => {
                    let pick = |k: usize, x: u32| {
                        if v.opsel >> k & 1 != 0 {
                            x >> 16
                        } else {
                            x & 0xFFFF
                        }
                    };
                    pick(0, a) | pick(1, c) << 16
                }
                "v_bfe_u32" => bfe(a, c & 31, e & 31, false),
                "v_bfe_i32" => bfe(a, c & 31, e & 31, true),
                "v_bfi_b32" => a & c | !a & e,
                "v_mbcnt_lo_u32_b32" => {
                    let below = if l >= 32 { u32::MAX } else { (1u32 << l) - 1 };
                    c.wrapping_add((mbcnt.unwrap() & below).count_ones())
                }
                "v_mbcnt_hi_u32_b32" => {
                    let below = if l <= 32 { 0 } else { (1u32 << (l - 32)) - 1 };
                    c.wrapping_add((mbcnt.unwrap() & below).count_ones())
                }
                _ => panic!("the model has no {name}"),
            };
            self.v[d][l] = match v.sdwa {
                Some(s) if s.dst_sel < 6 => {
                    let (shift, width) = match s.dst_sel {
                        k @ 0..=3 => (8 * u32::from(k), 8),
                        4 => (0, 16),
                        _ => (16, 16),
                    };
                    let field = (1u32 << width) - 1;
                    let placed = (r & field) << shift;
                    match s.dst_unused {
                        // Preserve, sign-extend, or zero what is not selected.
                        2 => old[l] & !(field << shift) | placed,
                        1 if r >> (width - 1) & 1 != 0 => {
                            placed | !((1u64 << (shift + width)) - 1) as u32
                        }
                        _ => placed,
                    }
                }
                _ => r,
            };
        }
    }

    /// A scalar operand where one is, 0 for a VGPR (unused there).
    fn scalar_or(&self, op: Operand) -> u32 {
        match op {
            Operand::Vector { .. } => panic!("a mask from a VGPR"),
            other => self.scalar(other),
        }
    }

    /// Source `k` with its input modifiers.
    fn modified(&self, v: &Valu, k: usize, x: u32) -> u32 {
        let mut x = x;
        if v.abs >> k & 1 != 0 {
            x &= 0x7FFF_FFFF;
        }
        if v.neg >> k & 1 != 0 {
            x ^= 0x8000_0000;
        }
        x
    }

    /// Lane `lane` stores `x` at dword `at` of resource `r`.
    fn store(&mut self, r: usize, at: usize, x: u32, lane: usize) {
        self.inputs.resources[r].data[at] = x;
        let (offset, step) = self.at;
        let wave = self.wave;
        let s = self.stores.entry((r, at)).or_insert(Store {
            offset,
            step,
            lane,
            values: Vec::new(),
            wave,
        });
        // Another wave's store between the same barriers: either value.
        let races = s.wave.0 != wave.0 && s.wave.1 == wave.1;
        if s.step != step && !races {
            s.values.clear();
        }
        (s.offset, s.step, s.lane, s.wave) = (offset, step, lane, wave);
        if !s.values.contains(&x) {
            s.values.push(x);
        }
    }

    fn buffer(&mut self, inst: &Instruction, fields: &Fields) {
        let name = inst.name().unwrap_or("");
        let Fields::Buffer {
            data: Some(Operand::Vector { reg: data, .. }),
            addr: Operand::Vector { reg: addr, .. },
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            cache,
            ..
        } = *fields
        else {
            panic!("{name}");
        };
        let r = self.resource(rsrc);
        let so = self.scalar(soffset);
        let exec = self.exec();
        if cache.glc
            && name.starts_with("buffer_atomic_")
            && (exec.count_ones() > 1 || self.several && exec != 0)
        {
            self.ordered += 1;
        }
        for l in (0..LANES).filter(|l| exec >> l & 1 != 0) {
            let index = if idxen { self.v[addr as usize][l] } else { 0 };
            let off = if offen {
                self.v[addr as usize + usize::from(idxen)][l]
            } else {
                0
            };
            let res = &self.inputs.resources[r];
            let (stride, typed) = (res.stride, res.typed);
            let format = name.contains("_format_");
            let byte = (u64::from(index) * u64::from(if idxen { stride } else { 0 }))
                + u64::from(off)
                + u64::from(offset)
                + u64::from(so);
            if format && idxen {
                assert!(typed && !offen && offset == 0, "{}", inst.text(true));
            } else if format {
                assert!(!typed && name.ends_with("_x"), "{}", inst.text(true));
            } else {
                assert!(
                    !typed,
                    "an untyped access of a typed view: {}",
                    inst.text(true)
                );
            }
            let at = (byte / 4) as usize;
            let len = res.data.len();
            if let Some(op) = name.strip_prefix("buffer_atomic_") {
                if at < len {
                    let x = self.v[data as usize][l];
                    let old = self.inputs.resources[r].data[at];
                    self.inputs.resources[r].data[at] = atomic(op, old, x);
                    if cache.glc {
                        self.v[data as usize][l] = old;
                    }
                } else if cache.glc {
                    self.v[data as usize][l] = 0;
                }
                continue;
            }
            let count = match name.rsplit('_').next().unwrap_or("") {
                "dword" | "x" => 1,
                "dwordx2" | "xy" => 2,
                "dwordx3" | "xyz" => 3,
                "dwordx4" | "xyzw" => 4,
                _ => panic!("{name}"),
            };
            let load = name.contains("load");
            assert!(load || name.contains("store"), "{name}");
            // A typed access beyond the view reads or writes nothing; an
            // untyped one is checked dword by dword.
            for k in 0..count {
                let inside = at + k < len && (!(format && idxen) || at + 4 <= len);
                if load {
                    self.v[data as usize + k][l] = if inside {
                        self.inputs.resources[r].data[at + k]
                    } else {
                        0
                    };
                } else if inside {
                    let x = self.v[data as usize + k][l];
                    self.store(r, at + k, x, l);
                }
            }
        }
    }

    fn image(&mut self, inst: &Instruction, fields: &Fields) {
        let name = inst.name().unwrap_or("");
        let Fields::Image {
            data: Operand::Vector { reg: data, .. },
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } = fields
        else {
            panic!("{name}");
        };
        assert!(!tfe && !lwe, "the model has no {name} with a status");
        let r = self.resource(*rsrc);
        let image = self.inputs.resources[r].image.expect("a texture");
        let regs: Vec<usize> = addr
            .iter()
            .flat_map(|o| match *o {
                Operand::Vector { reg, dwords } => {
                    (usize::from(reg)..usize::from(reg) + usize::from(dwords)).collect::<Vec<_>>()
                }
                _ => panic!("an image address"),
            })
            .collect();
        let exec = self.exec();
        let data = usize::from(*data);
        let channels: Vec<usize> = (0..4).filter(|c| dmask >> c & 1 != 0).collect();
        let sample = name.starts_with("image_sample") || name.starts_with("image_gather4");
        if sample {
            assert!(
                matches!(
                    name,
                    "image_sample" | "image_sample_l" | "image_sample_lz" | "image_gather4_lz"
                ),
                "the model has no {name}"
            );
            assert!(image.sampled && !image.uint);
        }
        let per = if image.uint { 1 } else { 4 };
        for l in (0..LANES).filter(|l| exec >> l & 1 != 0) {
            if sample {
                let texel: [u32; 4] = std::array::from_fn(|c| self.inputs.resources[r].data[c]);
                let values: Vec<u32> = if name.starts_with("image_gather4") {
                    vec![texel[channels[0]]; 4]
                } else {
                    channels.iter().map(|&c| texel[c]).collect()
                };
                if *d16 {
                    for (k, pair) in values.chunks(2).enumerate() {
                        let lo = f32_to_f16(f32::from_bits(pair[0]));
                        let hi = pair.get(1).map_or(0, |&x| f32_to_f16(f32::from_bits(x)));
                        self.v[data + k][l] = lo | hi << 16;
                    }
                } else {
                    for (k, x) in values.into_iter().enumerate() {
                        self.v[data + k][l] = x;
                    }
                }
                continue;
            }
            assert!(!d16, "the model has no {name} d16");
            let coord = |w: &Self, k: usize| -> u32 {
                if *a16 {
                    w.v[regs[k / 2]][l] >> (16 * (k % 2)) & 0xFFFF
                } else {
                    w.v[regs[k]][l]
                }
            };
            let dims = match image.dim {
                0 => 1,
                1 => 2,
                _ => 3,
            };
            let mut index = 0u64;
            let mut inside = true;
            for k in (0..dims).rev() {
                let x = coord(self, k);
                inside &= x < image.size[k];
                index = index * u64::from(image.size[k]) + u64::from(x);
            }
            if name.ends_with("_mip") {
                inside &= coord(self, dims) == 0;
            }
            let at = index as usize * per;
            if name == "image_load" || name == "image_load_mip" {
                for (k, &c) in channels.iter().enumerate() {
                    // A one-channel view reads 0, 0, 1 past it.
                    self.v[data + k][l] = match (inside, c < per) {
                        (false, _) => 0,
                        (true, true) => self.inputs.resources[r].data[at + c],
                        (true, false) => u32::from(c == 3),
                    };
                }
            } else if name == "image_store" {
                if inside {
                    let mut next = data;
                    for c in 0..4 {
                        let x = if dmask >> c & 1 != 0 {
                            next += 1;
                            self.v[next - 1][l]
                        } else {
                            0
                        };
                        if c < per {
                            self.store(r, at + c, x, l);
                        }
                    }
                }
            } else if let Some(op) = name.strip_prefix("image_atomic_") {
                assert!(image.uint, "an atomic on a float view");
                let x = self.v[data][l];
                let old = if inside {
                    let old = self.inputs.resources[r].data[at];
                    self.inputs.resources[r].data[at] = atomic(op, old, x);
                    old
                } else {
                    0
                };
                if cache.glc {
                    self.v[data][l] = old;
                }
            } else {
                panic!("the model has no {name}");
            }
        }
    }

    fn ds(&mut self, inst: &Instruction, fields: &Fields) {
        let name = inst.name().unwrap_or("");
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = fields
        else {
            panic!("{name}");
        };
        assert!(!gds, "GDS");
        let exec = self.exec();
        let lanes: Vec<usize> = (0..LANES).filter(|l| exec >> l & 1 != 0).collect();
        let reg = |o: &Operand| match *o {
            Operand::Vector { reg, .. } => reg as usize,
            _ => panic!("a DS register"),
        };
        if name == "ds_swizzle_b32" {
            let from = self.v[reg(addr.as_ref().unwrap())];
            let d = reg(dst.as_ref().unwrap());
            let o = u32::from(*offset0) | u32::from(*offset1) << 8;
            for &l in &lanes {
                let s = if o & 0x8000 != 0 {
                    l & !3 | (o >> (2 * (l & 3)) & 3) as usize
                } else {
                    let x = (l as u32 & 31) & (o & 31) | (o >> 5 & 31);
                    l & !31 | (x ^ (o >> 10 & 31)) as usize
                };
                self.v[d][l] = if exec >> s & 1 != 0 { from[s] } else { 0 };
            }
            return;
        }
        let a = self.v[reg(addr.as_ref().expect("an LDS address"))];
        if name.contains("_rtn") && (lanes.len() > 1 || self.several && !lanes.is_empty()) {
            self.ordered += 1;
        }
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let index = |bytes: u32| (bytes / 4) as usize;
        // Every lane writes before any reads on: ascending, one at a time.
        match name {
            "ds_read_b32" => {
                let d = reg(dst.as_ref().unwrap());
                for &l in &lanes {
                    let at = index(a[l].wrapping_add(offset));
                    self.v[d][l] = self.lds.get(at).copied().unwrap_or(0);
                }
            }
            "ds_write_b32" => {
                let x = self.v[reg(&data[0])];
                for &l in &lanes {
                    let at = index(a[l].wrapping_add(offset));
                    if let Some(w) = self.lds.get_mut(at) {
                        *w = x[l];
                    }
                }
            }
            "ds_read2_b32" | "ds_read2st64_b32" => {
                let step = if name.contains("st64") { 256 } else { 4 };
                let d = reg(dst.as_ref().unwrap());
                for &l in &lanes {
                    for (k, o) in [*offset0, *offset1].into_iter().enumerate() {
                        let at = index(a[l].wrapping_add(step * u32::from(o)));
                        self.v[d + k][l] = self.lds.get(at).copied().unwrap_or(0);
                    }
                }
            }
            "ds_write2_b32" | "ds_write2st64_b32" => {
                let step = if name.contains("st64") { 256 } else { 4 };
                let x = [self.v[reg(&data[0])], self.v[reg(&data[1])]];
                for &l in &lanes {
                    for (k, o) in [*offset0, *offset1].into_iter().enumerate() {
                        let at = index(a[l].wrapping_add(step * u32::from(o)));
                        if let Some(w) = self.lds.get_mut(at) {
                            *w = x[k][l];
                        }
                    }
                }
            }
            _ => {
                let op = name
                    .strip_prefix("ds_")
                    .unwrap_or("")
                    .trim_end_matches("_u32")
                    .trim_end_matches("_i32")
                    .trim_end_matches("_b32");
                let (op, returns) = match op.strip_suffix("_rtn") {
                    Some(o) => (o, true),
                    None => (op, false),
                };
                let op = match (op, name.ends_with("_i32")) {
                    ("min", true) => "smin",
                    ("max", true) => "smax",
                    ("min", false) => "umin",
                    ("max", false) => "umax",
                    (o, _) => o,
                };
                let x = self.v[reg(&data[0])];
                for &l in &lanes {
                    let at = index(a[l].wrapping_add(offset));
                    let mut old = 0;
                    if let Some(w) = self.lds.get_mut(at) {
                        old = *w;
                        *w = atomic(op, old, x[l]);
                    }
                    if returns {
                        self.v[reg(dst.as_ref().unwrap())][l] = old;
                    }
                }
            }
        }
    }
}

fn ordered(op: &str, order: std::cmp::Ordering) -> bool {
    match op {
        "eq" => order.is_eq(),
        "lg" | "ne" => order.is_ne(),
        "gt" => order.is_gt(),
        "ge" => order.is_ge(),
        "lt" => order.is_lt(),
        "le" => order.is_le(),
        _ => panic!("the model has no comparison {op}"),
    }
}

/// The cube face of a direction: its id, face coordinates s and t, and twice
/// the major axis.
fn cube(x: f32, y: f32, z: f32) -> (f32, f32, f32, f32) {
    if z.abs() >= x.abs() && z.abs() >= y.abs() {
        let back = z < 0.0;
        (
            4.0 + f32::from(u8::from(back)),
            if back { -x } else { x },
            -y,
            2.0 * z,
        )
    } else if y.abs() >= x.abs() {
        let back = y < 0.0;
        (
            2.0 + f32::from(u8::from(back)),
            x,
            if back { -z } else { z },
            2.0 * y,
        )
    } else {
        let back = x < 0.0;
        (
            f32::from(u8::from(back)),
            if back { z } else { -z },
            -y,
            2.0 * x,
        )
    }
}

/// A float compare, `order` `None` for unordered operands.
fn float_test(op: &str, order: Option<std::cmp::Ordering>) -> bool {
    match op {
        "eq" => order.is_some_and(|o| o.is_eq()),
        "lg" => order.is_some_and(|o| o.is_ne()),
        "ne" | "neq" => order.is_none_or(|o| o.is_ne()),
        "gt" => order.is_some_and(|o| o.is_gt()),
        "ge" => order.is_some_and(|o| o.is_ge()),
        "lt" => order.is_some_and(|o| o.is_lt()),
        "le" => order.is_some_and(|o| o.is_le()),
        "ngt" => !order.is_some_and(|o| o.is_gt()),
        "nge" => !order.is_some_and(|o| o.is_ge()),
        "nlt" => !order.is_some_and(|o| o.is_lt()),
        "nle" => !order.is_some_and(|o| o.is_le()),
        _ => panic!("the model has no comparison {op}"),
    }
}

fn bfe(x: u32, shift: u32, width: u32, signed: bool) -> u32 {
    if width == 0 {
        return 0;
    }
    if shift + width < 32 {
        let r = x >> shift & ((1u32 << width) - 1);
        if signed && r >> (width - 1) & 1 != 0 {
            r | !((1u32 << width) - 1)
        } else {
            r
        }
    } else if signed {
        ((x as i32) >> shift) as u32
    } else {
        x >> shift
    }
}

fn clamp(r: f32) -> f32 {
    if r.is_nan() { 0.0 } else { r.clamp(0.0, 1.0) }
}

/// The console's trigonometry takes turns.
fn turns(x: f32) -> f32 {
    (x - x.floor()) * std::f32::consts::TAU
}

fn class(x: u32, mask: u32) -> bool {
    let v = f32::from_bits(x);
    let negative = x >> 31 != 0;
    let kind = if v.is_nan() {
        if x & 0x40_0000 != 0 { 1 } else { 0 }
    } else if v.is_infinite() {
        if negative { 2 } else { 9 }
    } else if v == 0.0 {
        if negative { 5 } else { 6 }
    } else if v.is_subnormal() {
        if negative { 4 } else { 7 }
    } else if negative {
        3
    } else {
        8
    };
    mask >> kind & 1 != 0
}

fn atomic(op: &str, old: u32, x: u32) -> u32 {
    match op {
        "swap" => x,
        "add" => old.wrapping_add(x),
        "sub" => old.wrapping_sub(x),
        "and" => old & x,
        "or" => old | x,
        "xor" => old ^ x,
        "umin" => old.min(x),
        "umax" => old.max(x),
        "smin" => (old as i32).min(x as i32) as u32,
        "smax" => (old as i32).max(x as i32) as u32,
        _ => panic!("the model has no atomic {op}"),
    }
}

/// Runs the program's one group as the console does, leaving the results in
/// `inputs`' resources. `Err` where it runs more than `limit` instructions a
/// console wave.
#[allow(clippy::needless_range_loop)]
pub(super) fn run(
    native: &NativeProgram,
    inputs: &mut Inputs,
    limit: usize,
) -> Result<Seen, String> {
    let StageIo::Cs(cs) = &native.io else {
        return Err("not a compute program".into());
    };
    assert!(native.wave64);
    let threads = cs.threads.iter().product::<u32>() as usize;
    let waves = threads.div_ceil(LANES).max(1);
    let limit = limit * waves;
    let code = native.patched_code();
    let insts = gfx10::decode(&code).map_err(|e| e.to_string())?;
    let fields: Vec<Fields> = insts.iter().map(|i| i.fields(true)).collect();
    let at: HashMap<usize, usize> = insts
        .iter()
        .enumerate()
        .map(|(n, i)| (i.offset, n))
        .collect();
    let user = inputs.user;
    let group = inputs.group;
    let mut w = Wave {
        at: (0, 0),
        stores: HashMap::new(),
        ordered: 0,
        wave: (0, 0),
        several: waves > 1,
        s: [0; 128],
        scc: false,
        v: vec![[0; LANES]; 256],
        lds: vec![0; (cs.lds_bytes() / 4) as usize],
        inputs,
    };
    for p in &native.layout {
        if matches!(p.root, RootType::Table | RootType::Constants) {
            for k in 0..p.sgprs {
                let sgpr = usize::from(p.user_data) + k as usize;
                w.s[sgpr] = if p.root == RootType::Table {
                    table_address(p.slot)
                } else {
                    user[sgpr]
                };
            }
        }
    }
    let (ids, _) = cs.system_sgprs();
    for (k, sgpr) in ids.into_iter().enumerate() {
        if let Some(s) = sgpr {
            w.s[usize::from(s)] = group[k];
        }
    }
    w.set_sreg(M0, u32::MAX);
    let _ = (VCC, ResourceType::Srv);
    let [tx, ty, _] = cs.threads;
    // Console wave `n` holds the group's flat thread ids 64n and up.
    let mut each: Vec<Registers> = (0..waves)
        .map(|n| {
            let mut v = vec![[0; LANES]; 256];
            for l in 0..LANES as u32 {
                let t = n as u32 * LANES as u32 + l;
                v[0][l as usize] = t % tx;
                v[1][l as usize] = t / tx % ty;
                v[2][l as usize] = t / (tx * ty);
            }
            let mut s = w.s;
            let there = threads.saturating_sub(n * LANES).min(LANES);
            let exec = if there == LANES { u64::MAX } else { (1 << there) - 1 };
            s[usize::from(EXEC)] = exec as u32;
            s[usize::from(EXEC) + 1] = (exec >> 32) as u32;
            Registers {
                s,
                scc: false,
                v,
                pc: 0,
                barriers: 0,
                done: false,
            }
        })
        .collect();
    let mut seen = Seen::default();
    while each.iter().any(|r| !r.done) {
        for n in 0..waves {
            if each[n].done {
                continue;
            }
            let full = {
                let there = threads.saturating_sub(n * LANES).min(LANES);
                if there == LANES { u64::MAX } else { (1 << there) - 1 }
            };
            let r = &mut each[n];
            std::mem::swap(&mut w.s, &mut r.s);
            std::mem::swap(&mut w.scc, &mut r.scc);
            std::mem::swap(&mut w.v, &mut r.v);
            w.wave = (n, r.barriers);
            let mut pc = r.pc;
            let ended = loop {
                let inst = &insts[pc];
                let name = inst.name().unwrap_or("");
                seen.instructions += 1;
                w.at = (inst.offset, seen.instructions);
                seen.offsets.insert(inst.offset);
                if seen.instructions > limit {
                    return Err(format!("more than {limit} instructions"));
                }
                let next = inst.offset + 4 * inst.words.len();
                if name == "s_endpgm" {
                    break true;
                }
                if name == "s_branch" || name.starts_with("s_cbranch_") {
                    let (exec, vcc) = (w.exec(), w.pair(VCC));
                    if exec != 0 && exec != full {
                        seen.divergent += 1;
                    }
                    let taken = match name {
                        "s_branch" => true,
                        "s_cbranch_scc0" => !w.scc,
                        "s_cbranch_scc1" => w.scc,
                        "s_cbranch_vccz" => vcc == 0,
                        "s_cbranch_vccnz" => vcc != 0,
                        "s_cbranch_execz" => exec == 0,
                        "s_cbranch_execnz" => exec != 0,
                        _ => return Err(format!("the model has no {name}")),
                    };
                    let target = if taken {
                        (next as i64 + 4 * i64::from(inst.words[0] as u16 as i16)) as usize
                    } else {
                        next
                    };
                    pc = at[&target];
                    continue;
                }
                match &fields[pc] {
                    Fields::Sop { .. } => w.salu(inst, &fields[pc]),
                    Fields::Sopp { .. } => {
                        assert!(
                            matches!(
                                name,
                                "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_barrier"
                            ),
                            "the model has no {name}"
                        );
                        if name == "s_barrier" {
                            pc = at[&next];
                            break false;
                        }
                    }
                    Fields::Smem { .. } => w.smem(inst, &fields[pc]),
                    Fields::Valu(v) => w.valu(inst, v, &mut seen),
                    Fields::Buffer { .. } => w.buffer(inst, &fields[pc]),
                    Fields::Ds { .. } => w.ds(inst, &fields[pc]),
                    Fields::Image { .. } => w.image(inst, &fields[pc]),
                    _ => return Err(format!("the model has no {name}")),
                }
                pc = at[&next];
            };
            std::mem::swap(&mut w.s, &mut r.s);
            std::mem::swap(&mut w.scc, &mut r.scc);
            std::mem::swap(&mut w.v, &mut r.v);
            r.pc = pc;
            r.barriers += 1;
            r.done = ended;
        }
    }
    seen.stores = w.stores;
    seen.ordered = w.ordered;
    Ok(seen)
}

/// Dwords of each bound buffer.
pub(super) const BUFFER: usize = 4096;
/// Input sets per program.
pub(super) const SEEDS: u32 = 24;
/// Instructions the model runs before a seed is left unchecked.
pub(super) const LIMIT: usize = 60_000;

/// The generator, and whether it keeps to [`Random::calm`] values.
struct Random(u64, bool);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() >> 16) as u32 % n
    }

    /// A small integer, or a float whose products and sums with others of
    /// its kind are exact: inputs on which the host's arithmetic cannot
    /// differ from the console's by rounding, flushing or contraction.
    fn calm(&mut self) -> u32 {
        match self.below(8) {
            0 => 0,
            1 => self.below(8),
            2 => 64,
            k => [0.25f32, 0.5, 1.0, 2.0, 4.0][(k - 3) as usize].to_bits(),
        }
    }

    /// A dword a program may read as a count, an index or a float: seeds
    /// differ in which they favour, so that tests on them go either way.
    fn dword(&mut self, flavour: u32) -> u32 {
        if self.1 {
            return self.calm();
        }
        let small = [2, 8, 64, 1024][(flavour % 4) as usize];
        match self.below(10) {
            0 => 0,
            1 => 1,
            2..=4 if !(flavour / 4).is_multiple_of(3) => self.below(small),
            5 => u32::MAX,
            _ if flavour / 4 % 3 == 2 => self.below(small),
            _ => {
                let scale = [1.0, 4.0, 300.0][(flavour / 4 % 3) as usize];
                ((self.below(4001) as f32 - 2000.0) / 2000.0 * scale).to_bits()
            }
        }
    }
}

pub(super) fn program(container: &[u8]) -> Option<NativeProgram> {
    let c = Container::parse(container).ok()?;
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    crate::native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
}

/// How the program accesses each used resource, as the translation declares
/// it: typed for `*_format_*` through an index, structured where indexed,
/// else raw. By a walk in program order following descriptors from the
/// table loads.
pub(super) fn view_kinds(native: &NativeProgram) -> Result<Vec<Kind>, String> {
    let insts = gfx10::decode(&native.patched_code()).map_err(|e| e.to_string())?;
    let mut tables = [None::<u8>; 128];
    for p in &native.layout {
        if p.root == RootType::Table {
            tables[usize::from(p.user_data)] = Some(p.slot);
        }
    }
    let mut descriptors = [None::<usize>; 128];
    let mut kinds: Vec<Option<Kind>> = vec![None; native.used.len()];
    for inst in &insts {
        let name = inst.name().unwrap_or("");
        match inst.fields(true) {
            Fields::Sop {
                dst: Some(Operand::Scalar { code: d, .. }),
                src,
                ..
            } if name == "s_mov_b32" => {
                if let Some(&Operand::Scalar { code, .. }) = src.first()
                    && code != NULL
                {
                    tables[usize::from(d)] = tables[usize::from(code)];
                }
            }
            Fields::Smem {
                data: Some(Operand::Scalar { code: d, .. }),
                base: Operand::Scalar { code: base, .. },
                offset,
                ..
            } if name.starts_with("s_load_") => {
                let slot = tables[usize::from(base)]
                    .ok_or_else(|| format!("a load from no table: {}", inst.text(true)))?;
                descriptors[usize::from(d)] = native.used.iter().position(|u| {
                    u.root == RootType::Table
                        && u.slot == slot
                        && u.table_offset_dwords == offset as u32 / 4
                });
            }
            Fields::Buffer {
                rsrc: Operand::Scalar { code, .. },
                idxen,
                ..
            } => {
                let n = descriptors[usize::from(code)]
                    .ok_or_else(|| format!("an untraced descriptor at {:#x}", inst.offset))?;
                let kind = match (name.contains("_format_"), idxen) {
                    (true, true) => Kind::Buffer(16, true),
                    (false, true) => Kind::Buffer(native.used[n].stride.max(4), false),
                    (false, false) => Kind::Buffer(1, false),
                    // Its format is the descriptor's: R32 here.
                    (true, false) => Kind::Buffer(1, false),
                };
                if kinds[n].is_some_and(|k| k != kind) {
                    return Err("a resource viewed two ways".into());
                }
                kinds[n] = Some(kind);
            }
            Fields::Image {
                rsrc: Operand::Scalar { code, .. },
                dim,
                ..
            } => {
                let n = descriptors[usize::from(code)]
                    .ok_or_else(|| format!("an untraced image at {:#x}", inst.offset))?;
                let sampled = name.starts_with("image_sample") || name.starts_with("image_gather4");
                let atomic = name.starts_with("image_atomic");
                let size = match dim {
                    0 => [16, 1, 1],
                    1 => [16, 16, 1],
                    2 => [8, 8, 4],
                    3 => [8, 8, 6],
                    5 => [8, 8, 4],
                    d => return Err(format!("a texture of dimension {d}")),
                };
                let mut image = Image {
                    dim,
                    size,
                    uint: atomic,
                    sampled,
                };
                if let Some(Kind::Image(old)) = kinds[n] {
                    if old.dim != dim {
                        return Err("a texture viewed two ways".into());
                    }
                    image.uint |= old.uint;
                    image.sampled |= old.sampled;
                } else if kinds[n].is_some() {
                    return Err("a resource viewed two ways".into());
                }
                kinds[n] = Some(Kind::Image(image));
            }
            _ => {}
        }
    }
    Ok(kinds
        .into_iter()
        .map(|k| k.unwrap_or(Kind::Buffer(1, false)))
        .collect())
}

pub(super) fn inputs(native: &NativeProgram, kinds: &[Kind], seed: u32, black: bool) -> Inputs {
    // `VICTORY_SHADER_CALM=1`: only calm values.
    let calm = std::env::var_os("VICTORY_SHADER_CALM").is_some();
    let mut r = Random(0x9E37_79B9_7F4A_7C15 ^ u64::from(seed + 1) << 20, calm);
    for _ in 0..8 {
        r.next();
    }
    let flavour = seed;
    let resources = native
        .used
        .iter()
        .zip(kinds)
        .map(|(&used, &kind)| {
            let (stride, typed, image, len) = match kind {
                Kind::Buffer(stride, typed) => (stride, typed, None, BUFFER),
                Kind::Image(i) => {
                    let texels: u32 = i.size.iter().product();
                    let words = if i.uint { 1 } else { 4 };
                    (0, false, Some(i), (texels * words) as usize)
                }
            };
            // Texels are plain floats: bits the host keeps as they are.
            let mut texel = || {
                if calm {
                    return [0.0f32, 0.25, 0.5, 1.0, 2.0][r.below(5) as usize].to_bits();
                }
                let scale = [4096.0, 512.0, 16.0][(flavour % 3) as usize];
                (r.below(4097) as f32 / scale).to_bits()
            };
            let data = match image {
                Some(i) if i.sampled => {
                    let one = if black {
                        [0; 4]
                    } else {
                        [texel(), texel(), texel(), texel()]
                    };
                    (0..len).map(|k| one[k % 4]).collect()
                }
                Some(i) if !i.uint => (0..len)
                    .map(|_| match used.kind {
                        ResourceType::Uav if seed.is_multiple_of(3) => 0,
                        _ => texel(),
                    })
                    .collect(),
                _ => (0..len)
                    .map(|_| match used.kind {
                        // Unordered access starts zeroed on some seeds, as
                        // counters do.
                        ResourceType::Uav if seed.is_multiple_of(3) => 0,
                        _ => r.dword(flavour),
                    })
                    .collect(),
            };
            Resource {
                used,
                data,
                stride,
                typed,
                image,
            }
        })
        .collect();
    let user = std::array::from_fn(|_| match seed % 4 {
        0 => 64,
        1 => 1 + r.below(8),
        2 => r.below(128),
        _ => r.dword(flavour),
    });
    Inputs {
        resources,
        user,
        group: [0, 0, 0],
    }
}

#[test]
fn the_model_halves_precision() {
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(-2.0), 0xC000);
    assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
}

/// The model alone over a folder of containers (`VICTORY_SHADER_CORPUS`):
/// which programs it runs, and what stops it on the others.
#[test]
fn the_model_runs_corpus_programs() {
    let Some(dir) = std::env::var_os("VICTORY_SHADER_CORPUS") else {
        eprintln!("VICTORY_SHADER_CORPUS is not set; skipped");
        return;
    };
    std::panic::set_hook(Box::new(|p| {
        eprintln!("  at {:?}", p.location().map(|l| l.line()))
    }));
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("the corpus folder")
        .map(|e| e.expect("an entry").path())
        .collect();
    files.sort();
    for file in files {
        let name = file
            .file_stem()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        let Some(native) = program(&std::fs::read(&file).expect("a container")) else {
            continue;
        };
        let result = std::panic::catch_unwind(|| {
            let kinds = view_kinds(&native)?;
            let (mut ran, mut divergent, mut why) = (0, 0, String::new());
            for seed in 0..SEEDS {
                let mut i = inputs(&native, &kinds, seed, false);
                match run(&native, &mut i, LIMIT) {
                    Ok(seen) => {
                        ran += 1;
                        divergent += seen.divergent;
                    }
                    Err(e) => why = e,
                }
            }
            Ok::<_, String>(format!("{ran} seeds ran, {divergent} divergent {why}"))
        });
        let line = match result {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => format!("unchecked: {e}"),
            Err(p) => format!(
                "unchecked: {}",
                p.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_default()
            ),
        };
        println!("{name}\t{line}");
    }
    let _ = std::panic::take_hook();
}
