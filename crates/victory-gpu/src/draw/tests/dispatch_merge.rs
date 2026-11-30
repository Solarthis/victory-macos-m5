//! `VICTORY_DISPATCH_MERGE` ([`State::bind_dispatch`]): a dispatch right
//! after one of the same state in its host list reuses what that one bound,
//! one with other root constants its tables; one after another command, a
//! GPU write, a rewritten table slot or a lost host state binds afresh; and
//! every one of them still runs with its own group count and constants.

use super::*;
use crate::dispatch_census::Reused;

/// A compute program adding its root constant (root parameter 1, `s1`) to
/// dword 0 of the raw UAV at entry 0 of its table (root parameter 0, `s0`),
/// one lane per group.
fn adder() -> HostPipeline {
    use victory_shader::emit::{Options, emit_with};
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, StageIo};
    use victory_shader::{Container, io, ir, resource, structure};
    let code: &[u32] = &[
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0402,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[4:5], 0x0
        0x7E04_0201, // v_mov_b32 v2, s1
        0x7E06_0280, // v_mov_b32 v3, 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE0C8_5000,
        0x8004_0203, // buffer_atomic_add v2, v3, s[16:19], 0 offen glc
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBF81_0000, // s_endpgm
    ];
    let used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    let param = |root, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![param(RootType::Table, 0, 0), param(RootType::Constants, 1, 1)],
        used: used.clone(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let raised = io::raise(&p, &native).unwrap();
    let host = emit_with(&Container { parts: Vec::new() }, &native, &p, &st, &raised, &res, Options::default())
        .expect("the adder translates");
    let compute = match native.io {
        StageIo::Cs(io) => Some(io),
        _ => None,
    };
    let shader = crate::pipeline::Shader::for_test("compute", crate::pipeline::Translated { host, used, compute });
    HostPipeline::new(&[shader], None).expect("compute host pipeline")
}

#[test]
fn dispatches_of_the_same_state_reuse_what_the_last_bound_and_each_runs() {
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let _ = host.log_messages();
    let hp = adder();
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
    let mut heap = null;
    let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), S_OK);
    let title_heap = crate::descriptor::heap(heap);
    // Raw views of the output from dword 0, and from dword 16.
    let from_0: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
    let from_16: [u32; 10] = [39, 1, 16, 0, 48, 0, 0, 0, 1, 0];
    let mut totals = Vec::new();
    for merge in [false, true] {
        MERGE_HERE.with(|m| m.set(Some(merge)));
        let dst = buffer(256);
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        crate::descriptor::create_uav(null, dst, null, &from_0, title_heap.start);
        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_table(true, 0, title_heap.start);
        state.set_constants(true, 1, &[1], 0);
        let mut reused = Vec::new();
        let mut run = |state: &mut State, groups: u32| {
            reused.push(state.dispatch_on(&list, &hp, groups, 1, 1).expect("the dispatch runs"));
        };
        run(&mut state, 1); // + 1
        run(&mut state, 2); // the same state, two groups: + 2
        state.set_constants(true, 1, &[10], 0);
        run(&mut state, 1); // other constants: + 10
        list.note_command(); // a barrier, say
        run(&mut state, 1); // + 10
        run(&mut state, 1); // + 10
        list.note_unknown_gpu_write();
        run(&mut state, 1); // + 10
        // The title rewrites the table's slot (the GPU reads it when the
        // list runs: every dispatch then reads the new view).
        crate::descriptor::create_uav(null, dst, null, &from_16, title_heap.start);
        run(&mut state, 1); // + 10
        state.host_state_lost();
        run(&mut state, 1); // + 10
        drop(run);
        list.close();
        host.execute(&[&list]);
        let want = if merge {
            use Reused::{Full, None, Tables};
            vec![None, Full, Tables, None, Full, None, None, None]
        } else {
            vec![Reused::None; 8]
        };
        assert_eq!(reused, want, "merge {merge}");
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output's host copy");
        let words = out.read_host(dst_bytes as u64, 64);
        let total: u64 = words.iter().map(|&w| u64::from(w)).sum();
        assert_eq!(total, 1 + 2 + 10 * 6, "every dispatch ran, with its groups and constants (merge {merge}): {words:?}");
        totals.push(words);
        type Release = extern "system" fn(This) -> u32;
        let _ = crate::object::slot::<Release>(dst, 0x10)(dst);
    }
    MERGE_HERE.with(|m| m.set(None));
    assert_eq!(totals[0], totals[1], "the same writes with and without merging");
    assert_eq!(host.log_messages(), None, "D3D12 debug layer messages");
    type Release = extern "system" fn(This) -> u32;
    let _ = crate::object::slot::<Release>(heap, 0x10)(heap);
}
