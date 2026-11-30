//! The console compiler's idioms as the refused wave64 programs have them,
//! hand-encoded and reduced to what each class needs, for the tests of the
//! lockstep form (`lockstep_tests`) and of the ladder (`wave32_tests`).

use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

pub(super) const S_ENDPGM: u32 = 0xBF81_0000;

/// `s[40:43]`: the raw UAV at table dword 16 (s0 is the table's address).
pub(super) const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
];

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen`.
pub(super) const fn store(vdata: u32) -> [u32; 2] {
    [0xE070_1000, 0x800A_0010 | vdata << 8]
}

/// `s_cbranch_execz` over `skip` (appended after it), with the whole of
/// `skip` the region a wave with no lane in EXEC jumps past.
pub(super) fn if_any(words: &mut Vec<u32>, skip: &[u32]) {
    words.push(0xBF88_0000 | skip.len() as u32);
    words.extend(skip);
}

pub(super) fn program_of(body: Vec<u32>) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    w.extend(body);
    w.push(S_ENDPGM);
    w
}

/// A compaction in a region only lanes 0..40 enter: the first of them adds
/// their count to a counter (dword 512) for all, and each takes its place
/// from the first lane's reading (`s_ff1`, `s_bcnt1`, `v_mbcnt`).
pub(super) fn append_in_a_region() -> Vec<u32> {
    let mut region = vec![
        0xD765_0002,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBE88_147E, // s_ff1_i32_b64 s8, exec
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0xD766_0003,
        0x0002_04C1, // v_mbcnt_hi_u32_b32 v3, -1, v2
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D24_0608, // v_cmpx_eq_i32 exec, s8, v3
    ];
    if_any(
        &mut region,
        &[
            0xBE84_1004, // s_bcnt1_i32_b64 s4, s[4:5]
            0x7E04_0204, // v_mov_b32 v2, s4
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE0C8_4800,
            0x800A_0200, // buffer_atomic_add v2, v0, s[40:43], 0 offset:2048 glc
        ],
    );
    region.extend([
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD765_0003,
        0x0001_007E, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E08_0502, // v_readfirstlane_b32 s4, v2
        0xD766_0002,
        0x0002_067F, // v_mbcnt_hi_u32_b32 v2, exec_hi, v3
        0x4A04_0404, // v_add_nc_u32 v2, s4, v2
    ]);
    region.extend(store(2));
    let mut body = vec![0x7DA8_00A8]; // v_cmpx_gt_u32 exec, 40, v0
    if_any(&mut body, &region);
    program_of(body)
}

/// A first-lane read in a region lane 0 does not enter (lanes 20 on): the
/// first lane in EXEC, 20.
pub(super) fn first_lane_in_a_region() -> Vec<u32> {
    let mut region = vec![
        0x7E18_0500, // v_readfirstlane_b32 s12, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x4A02_020C, // v_add_nc_u32 v1, s12, v1
    ];
    region.extend(store(1));
    let mut body = vec![0x7DA2_0093]; // v_cmpx_lt_u32 exec, 19, v0
    if_any(&mut body, &region);
    program_of(body)
}

/// Lanes 3 on write their lane number to LDS and read the lane 32 away's,
/// inside one region: what the console's lockstep orders.
pub(super) fn lds_in_a_region() -> Vec<u32> {
    let mut region = vec![
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000,
        0x0300_0004, // ds_read_b32 v3, v4
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    region.extend(store(3));
    let mut body = vec![
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x3A08_00A0, // v_xor_b32 v4, 32, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD834_0000,
        0x0000_0502, // ds_write_b32 v2, v5
        0x7DA2_0082, // v_cmpx_lt_u32 exec, 2, v0
    ];
    if_any(&mut body, &region);
    program_of(body)
}

/// A loop each lane leaves on its own (while its thread id is above the
/// scalar count): the console's one program counter counts until the last
/// lane leaves, so every lane reads 63 or so after it, not its own count.
pub(super) fn loop_left_lane_by_lane() -> Vec<u32> {
    let body = vec![
        0xBE94_0380, // s_mov_b32 s20, 0
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7DA2_0014, // v_cmpx_lt_u32 exec, s20, v0
        0x8014_8114, // s_add_u32 s20, s20, 1
        0xBF89_FFFD, // s_cbranch_execnz (back to the v_cmpx)
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7E02_0214, // v_mov_b32 v1, s20
    ];
    let mut body = body;
    body.extend(store(1));
    program_of(body)
}

/// The programs, their names, LDS bytes and what the console's per-lane
/// reading of them is refused for.
pub(super) fn classes() -> Vec<(&'static str, Vec<u32>, u32, Option<&'static str>)> {
    vec![
        (
            "append in a region",
            append_in_a_region(),
            0,
            Some("lane mask read as data"),
        ),
        (
            "first lane in a region",
            first_lane_in_a_region(),
            0,
            Some("first-lane read"),
        ),
        (
            "LDS in a region",
            lds_in_a_region(),
            256,
            Some("LDS one console wave64"),
        ),
        ("loop left lane by lane", loop_left_lane_by_lane(), 0, None),
    ]
}

pub(super) fn native(words: &[u32], lds_bytes: u32) -> NativeProgram {
    let range = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    NativeProgram {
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
        used: vec![range(ResourceType::Uav, 16)],
        io: StageIo::Cs(ComputeIo {
            // One user-data SGPR; LDS in blocks of 512 bytes (bits 15-23).
            rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

