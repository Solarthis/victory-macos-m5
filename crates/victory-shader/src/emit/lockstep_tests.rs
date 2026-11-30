//! A title's own wave64 compute programs, translated for a host of 32-lane
//! waves and run on the GPU, against the reference model
//! ([`super::wave_model`]) on the same inputs.
//!
//! Needs `VICTORY_SHADER_CORPUS`, a folder of shader containers (the
//! title's, so outside the repository); skipped without it.
//! `VICTORY_SHADER_ONLY` (comma-separated name prefixes) narrows the run.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_SAMPLER_DESC, D3D12_TEXTURE_ADDRESS_MODE_BORDER, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    ID3D12PipelineState,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_UINT;

use super::corpus_tests::host_options;
use super::host::{Dispatch, Host, Root, Stride, View, view_strides};
use super::wave_model::{self, Inputs, LIMIT, SEEDS, inputs, program, view_kinds};
use super::class_programs::{PROLOGUE, S_ENDPGM, classes, native, store};
use super::{HostShader, Options, lower, translate_with, translate_with_rung};
use crate::native::{
    HwStage, NativeProgram, ResourceType, RootType, StageIo,
};
use crate::{ShaderError, gfx10, io, ir, resource, structure};

fn options() -> Options {
    Options {
        // Write marks and atomic locks bind buffers of their own and change
        // nothing a program computes.
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        ..host_options()
    }
}

/// Where the translation expects each resource: the heap index of each, and
/// each table's first, by root parameter.
fn heap(native: &NativeProgram) -> (Vec<usize>, [usize; 64]) {
    let mut base = [0; 64];
    let mut next = 0;
    for slot in 0..64u8 {
        let end = native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table && u.slot == slot && u.kind != ResourceType::Sampler
            })
            .map(|u| u.table_offset_dwords as usize / 8 + 1)
            .max();
        if let Some(end) = end {
            base[usize::from(slot)] = next;
            next += end;
        }
    }
    // Root-constant buffers take no table slot.
    let at = native
        .used
        .iter()
        .map(|u| match u.root {
            RootType::Table if u.kind != ResourceType::Sampler => {
                base[usize::from(u.slot)] + u.table_offset_dwords as usize / 8
            }
            _ => usize::MAX,
        })
        .collect();
    (at, base)
}

/// Runs the translation on `input`: each resource's contents after.
fn on_gpu(
    host: &Host,
    root: &windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    shader: &HostShader,
    native: &NativeProgram,
    input: &Inputs,
) -> Result<Vec<Vec<u32>>, String> {
    let (at, base) = heap(native);
    let slots = at
        .iter()
        .filter(|&&a| a != usize::MAX)
        .max()
        .map_or(0, |&a| a + 1);
    let spare = [0u32; 4];
    let mut views: Vec<View> = (0..slots)
        .map(|_| View::Buffer {
            data: &spare,
            stride: Stride::Raw,
        })
        .collect();
    for (n, res) in input.resources.iter().enumerate() {
        if at[n] == usize::MAX {
            continue;
        }
        if let Some(i) = res.image {
            views[at[n]] = View::Image {
                dim: i.dim,
                uav: res.used.kind == ResourceType::Uav,
                uint: i.uint,
                size: i.size,
                data: &res.data,
            };
            continue;
        }
        let stride = match (res.typed, res.stride) {
            // An integer view, as the title's index buffers are: the host
            // keeps every bit, where a float view may flush a small number.
            (true, _) => Stride::Format(DXGI_FORMAT_R32G32B32A32_UINT, 16),
            (false, 1) => Stride::Raw,
            (false, s) => Stride::Structured(s),
        };
        // A structured view holds whole elements.
        let whole = match stride {
            Stride::Structured(s) => res.data.len() * 4 / s as usize * s as usize / 4,
            _ => res.data.len(),
        };
        views[at[n]] = match res.used.kind {
            // A constant buffer in a table is read through a raw view of it
            // (`emit`, "Constant buffers in the heap").
            ResourceType::Cbv => View::Buffer {
                data: &res.data,
                stride: Stride::Raw,
            },
            ResourceType::Uav => View::Uav {
                data: &res.data[..whole],
                stride,
            },
            ResourceType::Srv => View::Buffer {
                data: &res.data[..whole],
                stride,
            },
            k => return Err(format!("a {k:?} resource")),
        };
    }
    let mut user = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        user[u.index as usize] = match u.root {
            RootType::Table => base[usize::from(u.slot)] as u32 * 32,
            RootType::Constants => input.user[u.index as usize],
            r => return Err(format!("user data of {r:?}")),
        };
    }
    if shader.memory || !shader.root_cbvs.is_empty() || !shader.root_uavs.is_empty() {
        return Err("title memory or root views".into());
    }
    let mut roots = vec![(0, Root::Constants(user))];
    match shader.root_srvs[..] {
        [] => {}
        [super::VIEW_STRIDES] => roots.push((
            1,
            Root::View {
                srv: true,
                data: view_strides(&views),
            },
        )),
        _ => return Err("root views".into()),
    }
    // Constant textures sample alike through any sampler.
    let point = D3D12_SAMPLER_DESC {
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    let samplers = [point; 64];
    for u in &shader.user_data {
        if u.root == RootType::Table
            && native
                .used
                .iter()
                .any(|r| r.slot == u.slot && r.kind == ResourceType::Sampler)
            && native
                .used
                .iter()
                .any(|r| r.slot == u.slot && r.kind != ResourceType::Sampler)
        {
            return Err("a table of samplers and views".into());
        }
    }
    let out = host.dispatch(
        root,
        pso,
        &Dispatch {
            roots,
            views: &views,
            samplers: &samplers,
            groups: [1, 1, 1],
        },
    )?;
    // The UAVs come back in heap order.
    let mut order: Vec<usize> = (0..input.resources.len())
        .filter(|&n| at[n] != usize::MAX && input.resources[n].used.kind == ResourceType::Uav)
        .collect();
    order.sort_by_key(|&n| at[n]);
    let mut after: Vec<Vec<u32>> = input.resources.iter().map(|r| r.data.clone()).collect();
    for (n, got) in order.into_iter().zip(out) {
        after[n][..got.len()].copy_from_slice(&got);
    }
    Ok(after)
}

/// Whether two dwords are one result: equal, or floats (or packed f16 pairs)
/// within the rounding the host's arithmetic may differ by.
fn same(a: u32, b: u32) -> bool {
    if a == b {
        return true;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x.is_nan() && y.is_nan() {
        return true;
    }
    // Only values that are plainly floats: a large exponent range apart from
    // small integers and bit patterns.
    let float = |v: f32, bits: u32| bits >> 23 & 0xFF >= 0x60 && v.is_finite();
    if float(x, a) && float(y, b) {
        return a >> 31 == b >> 31 && a.abs_diff(b) <= 16;
    }
    false
}

/// The model's and the GPU's results, and what differs.
pub(super) fn check(
    host: &Host,
    shader: &HostShader,
    native: &NativeProgram,
) -> Result<String, String> {
    let kinds = view_kinds(native)?;
    // A sampler that reads a border outside the texture (transparent black
    // in these programs) gives one colour everywhere only over black texels.
    let black = shader.static_samplers.iter().any(|s| {
        s.address
            .contains(&(D3D12_TEXTURE_ADDRESS_MODE_BORDER.0 as u32))
    });
    let (root, pso) = host
        .compute_pipeline(shader)
        .map_err(|e| format!("pipeline: {e}"))?;
    let (mut compared, mut left, mut divergent, mut changed) = (0, 0, 0, 0);
    let (mut raced, mut reordered) = (0, 0);
    let mut covered = std::collections::BTreeSet::new();
    let insts = gfx10::decode(&native.patched_code()).map_err(|e| e.to_string())?;
    let total = insts.len();
    let mut why = String::new();
    // `VICTORY_SHADER_SEED` runs one input set.
    let one: Option<u32> = std::env::var("VICTORY_SHADER_SEED")
        .ok()
        .and_then(|s| s.parse().ok());
    for seed in (0..SEEDS).filter(|&s| one.is_none_or(|o| o == s)) {
        let before = inputs(native, &kinds, seed, black);
        let mut model = inputs(native, &kinds, seed, black);
        // The model first: a seed whose loops run long never reaches the GPU.
        let seen = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wave_model::run(native, &mut model, LIMIT)
        })) {
            Ok(Ok(seen)) => seen,
            Ok(Err(e)) => {
                left += 1;
                why = e;
                continue;
            }
            Err(p) => {
                let m = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_default();
                return Err(format!("model: {m}"));
            }
        };
        let gpu = on_gpu(host, &root, &pso, shader, native, &before)?;
        compared += 1;
        divergent += seen.divergent;
        covered.extend(seen.offsets.iter().copied());
        for (n, (got, want)) in gpu.iter().zip(&model.resources).enumerate() {
            if want.used.kind != ResourceType::Uav {
                continue;
            }
            changed += want
                .data
                .iter()
                .zip(&before.resources[n].data)
                .filter(|(a, b)| a != b)
                .count();
            let mut wrong = Vec::new();
            for i in (0..got.len()).filter(|&i| !same(got[i], want.data[i])) {
                // Lanes of one instruction stored different values here: any
                // of them is a result.
                match seen.stores.get(&(n, i)) {
                    Some(s) if s.values.len() > 1 && s.values.iter().any(|&v| same(got[i], v)) => {
                        raced += 1;
                    }
                    _ => wrong.push(i),
                }
            }
            // Where several lanes took old values from one atomic, which
            // lane got which is the host's order: the elements may come out
            // in another order, each whole.
            if !wrong.is_empty() && seen.ordered > 0 {
                let element = (want.used.stride as usize / 4).max(1);
                let sorted = |d: &[u32]| {
                    let mut e: Vec<Vec<u32>> = d.chunks(element).map(<[u32]>::to_vec).collect();
                    e.sort_unstable();
                    e
                };
                if sorted(got) == sorted(&want.data) {
                    reordered += wrong.len();
                    wrong.clear();
                }
            }
            if !wrong.is_empty() {
                let each: Vec<String> = wrong
                    .iter()
                    .take(6)
                    .map(|&i| {
                        let by = seen.stores.get(&(n, i)).map_or_else(
                            || "nothing".to_owned(),
                            |s| {
                                let text = insts
                                    .iter()
                                    .find(|x| x.offset == s.offset)
                                    .map_or_else(String::new, |x| x.text(true));
                                format!(
                                    "lane {} at {:#x} `{text}`, step {}, values {:x?}",
                                    s.lane, s.offset, s.step, s.values
                                )
                            },
                        );
                        format!(
                            "  [{i}] GPU {:#010x}, console {:#010x}, before {:#010x}; stored by {by}",
                            got[i], want.data[i], before.resources[n].data[i]
                        )
                    })
                    .collect();
                return Err(format!(
                    "seed {seed}: resource {n} (u{}, {:?}): {} dwords differ\n{}",
                    want.used.lower_bound,
                    kinds[n],
                    wrong.len(),
                    each.join("\n")
                ));
            }
        }
    }
    if compared == 0 {
        return Err(format!("model: no seed ran to the end ({why})"));
    }
    Ok(format!(
        "{compared} seeds equal ({left} not run), {} of {total} instructions reached, \
         {divergent} divergent decisions, {changed} dwords written, {raced} dwords raced, {reordered} reordered",
        covered.len()
    ))
}

/// The ladder's other translations of a program that differs, until one
/// matches the console model (`VICTORY_WAVE32_OTHER_RUNGS=1`).
fn other_rungs(
    host: &Host,
    container: &[u8],
    native: &NativeProgram,
    name: &str,
    differing: &HostShader,
) {
    let mut seen = vec![differing.dxil.clone()];
    for rung in super::wave32::Rung::all() {
        let (made, _) =
            super::wave32::forced(rung, || translate_with_rung(container, options()));
        let Ok(shader) = made else {
            continue;
        };
        if seen.contains(&shader.dxil) {
            continue;
        }
        seen.push(shader.dxil.clone());
        match check(host, &shader, native) {
            Ok(report) => {
                println!("{name}\tother equal\t{report}\t[{rung}]");
                return;
            }
            Err(e) => println!(
                "{name}\tother differs\t[{rung}]\t{}",
                e.lines().next().unwrap_or("")
            ),
        }
    }
}

#[test]
fn corpus_programs_match_the_console_model_on_every_gpu() {
    let Some(dir) = std::env::var_os("VICTORY_SHADER_CORPUS") else {
        eprintln!("VICTORY_SHADER_CORPUS is not set; skipped");
        return;
    };
    let only: Vec<String> = std::env::var("VICTORY_SHADER_ONLY")
        .map(|v| v.split(',').map(str::to_owned).collect())
        .unwrap_or_default();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let hosts = Host::each_hardware();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("the corpus folder")
        .map(|e| e.expect("an entry").path())
        .collect();
    files.sort();
    let mut wrong = Vec::new();
    let (mut equal, mut unchecked) = (0, 0);
    std::panic::set_hook(Box::new(|_| {}));
    for file in files {
        let name = file
            .file_stem()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        if !only.is_empty() && !only.iter().any(|o| name.starts_with(o.as_str())) {
            continue;
        }
        let container = std::fs::read(&file).expect("a container");
        let (made, rung) = translate_with_rung(&container, options());
        let Ok(shader) = made else {
            continue;
        };
        let rung = rung.map_or_else(|| "first try".to_owned(), |r| r.to_string());
        let native = program(&container).expect("a compute program");
        if !matches!(native.io, StageIo::Cs(_)) || !native.wave64 {
            println!("{name}\tunchecked\tnot a wave64 compute program\t[{rung}]");
            unchecked += 1;
            continue;
        }
        for (adapter, host) in &hosts {
            match check(host, &shader, &native) {
                Ok(report) => {
                    println!("{name}\tequal\t{report}\t[{rung}]");
                    equal += 1;
                }
                Err(e) if e.starts_with("seed ") || e.starts_with("pipeline") => {
                    println!("{name}\tDIFFERS\t[{rung}]\t{e}");
                    wrong.push(format!("{name} on {adapter}: {e}"));
                    if std::env::var_os("VICTORY_WAVE32_OTHER_RUNGS").is_some() {
                        other_rungs(host, &container, &native, &name, &shader);
                    }
                }
                Err(e) => {
                    println!("{name}\tunchecked\t{e}\t[{rung}]");
                    unchecked += 1;
                }
            }
        }
    }
    let _ = std::panic::take_hook();
    println!(
        "{equal} equal, {unchecked} unchecked, {} differ",
        wrong.len()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn the_class_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        gfx10::decode(&code)
            .expect("decodes")
            .iter()
            .map(|i| i.text(true))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let expected: [&[&str]; 4] = [
        &[
            "v_cmpx_gt_u32 exec, 40, v0",
            "v_cmpx_eq_i32 exec, s8, v3",
            "buffer_atomic_add v2, v0, s[40:43], 0 offset:2048 glc",
            "v_mbcnt_hi_u32_b32 v2, exec_hi, v3",
        ],
        &["v_cmpx_lt_u32 exec, 19, v0", "v_readfirstlane_b32 s12, v0"],
        &[
            "v_cmpx_lt_u32 exec, 2, v0",
            "ds_write_b32 v2, v1",
            "ds_read_b32 v3, v4",
        ],
        &["v_cmpx_lt_u32 exec, s20, v0", "s_cbranch_execnz"],
    ];
    for ((name, words, _, _), want) in classes().iter().zip(expected) {
        let all = text(words);
        for want in want {
            assert!(all.contains(want), "{name}: {want:?} not in:\n{all}");
        }
    }
}

/// The translation for a host of 32-lane waves, in the per-lane form or in
/// lockstep.
fn lowered(native: &NativeProgram, lockstep: bool) -> Result<HostShader, ShaderError> {
    let p = ir::build(&native.code, true, native.vgprs)?;
    let st = if lockstep {
        structure::lockstep(&p)?
    } else {
        structure::structure(&p)?
    };
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let l = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: true,
        rt_miss: false,
        host_wave32: true,
        mac: Default::default(),
    })?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: Vec::new(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_srv_bytes: l.root_srv_bytes,
        memory: l.memory,
        memory_writes: l.memory_writes,
        view_addresses: l.view_addresses,
        heap: l.heap,
        heap_writes: l.heap_writes,
        view_marks: l.view_marks,
    })
}

#[test]
fn each_class_is_refused_per_lane_and_translates_in_lockstep() {
    for (name, words, lds, refusal) in classes() {
        let n = native(&words, lds);
        if let Some(why) = refusal {
            let e = lowered(&n, false)
                .err()
                .unwrap_or_else(|| panic!("{name} translated"));
            assert!(e.to_string().contains(why), "{name}: {e}");
        }
        lowered(&n, true).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn each_class_in_lockstep_matches_the_console_model_on_every_gpu() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut wrong = Vec::new();
    for (adapter, host) in &Host::each_hardware() {
        for (name, words, lds, _) in classes() {
            let n = native(&words, lds);
            let shader = lowered(&n, true).unwrap_or_else(|e| panic!("{name}: {e}"));
            match check(host, &shader, &n) {
                Ok(report) => println!("{name}: {report}"),
                Err(e) => wrong.push(format!("{name} on {adapter}: {e}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// One of the title's programs of each refused class, by container hash:
/// translated, and equal to the console model on the GPU.
fn the_titles(class: &str, hash: &str) {
    let Some(dir) = std::env::var_os("VICTORY_SHADER_CORPUS") else {
        eprintln!("VICTORY_SHADER_CORPUS is not set; skipped");
        return;
    };
    let file = std::path::Path::new(&dir).join(format!("{hash}.bin"));
    let Ok(container) = std::fs::read(&file) else {
        eprintln!("no {hash} in the corpus; skipped");
        return;
    };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // Refused without lockstep, for the class's reason.
    let per_lane = crate::emit::translate_per_lane(&container, options());
    let e = per_lane.expect_err("refused per lane").to_string();
    assert!(e.contains(class), "{hash}: {e}");
    let shader = translate_with(&container, options()).expect("translates in lockstep");
    let native = program(&container).expect("a compute program");
    for (adapter, host) in &Host::each_hardware() {
        let report =
            check(host, &shader, &native).unwrap_or_else(|e| panic!("{hash} on {adapter}: {e}"));
        println!("{hash}: {report}");
    }
}

#[test]
fn the_titles_ballot_program_matches_the_console() {
    the_titles("lane mask read as data", "14264103296aa43a");
}

#[test]
fn the_titles_atomic_waterfall_matches_the_console() {
    the_titles("lane mask read as data", "058b0f6379a8e312");
}

#[test]
fn the_titles_group_shared_program_matches_the_console() {
    the_titles("LDS one console wave64", "647443e8b7b68415");
}

#[test]
fn the_titles_first_lane_program_matches_the_console() {
    the_titles("first-lane read", "1a61a99e8379f7d6");
}

#[test]
fn the_titles_reduction_program_matches_the_console() {
    the_titles("wave reduction", "bfad8c6743ac5977");
}

#[test]
fn the_titles_lane_read_program_matches_the_console() {
    the_titles("lane read that may cross", "9bdd33d77fb8ca0f");
}

/// Debugging a difference: `VICTORY_SHADER_PROBE` lists programs with words
/// patched into their code (`hash:seed:offset=word,...`, hex, several split
/// by `|`), say a register moved aside where the program waits and then
/// stored in place of a result, so that the model and the GPU show it.
#[test]
fn probe_patched_programs() {
    let (Some(dir), Ok(probes)) = (
        std::env::var_os("VICTORY_SHADER_CORPUS"),
        std::env::var("VICTORY_SHADER_PROBE"),
    ) else {
        return;
    };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let hosts = Host::each_hardware();
    for probe in probes.split('|') {
        let mut parts = probe.split(':');
        let hash = parts.next().expect("a hash");
        let seed: u32 = parts.next().expect("a seed").parse().expect("a number");
        let file = std::path::Path::new(&dir).join(format!("{hash}.bin"));
        let container = std::fs::read(file).expect("the program");
        let mut native = program(&container).expect("a compute program");
        for patch in parts
            .next()
            .unwrap_or("")
            .split(',')
            .filter(|p| !p.is_empty())
        {
            let (at, word) = patch.split_once('=').expect("offset=word");
            let at = usize::from_str_radix(at, 16).expect("hex");
            let word = u32::from_str_radix(word, 16).expect("hex");
            native.code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        native.vgprs = 256;
        let c = crate::Container::parse(&container).expect("a container");
        let (p, st) = crate::range::build(&native.patched_code(), true, native.vgprs).expect("ir");
        let st = st.expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io");
        let shader = super::emit_with(&c, &native, &p, &st, &io, &res, options()).expect("emit");
        for (_, host) in &hosts {
            // SAFETY: one GPU test at a time reads the environment.
            unsafe { std::env::set_var("VICTORY_SHADER_SEED", seed.to_string()) };
            let report = check(host, &shader, &native).unwrap_or_else(|e| e);
            println!("== {probe}\n{report}");
        }
    }
}

// ---- Lane masks read as data, and a reduction read at lane 63 ----

/// `s_or_saveexec_b64 s[8:9], -1` over an OR of the thread ids across the
/// wave, as the console compiler writes `WaveActiveBitOr`, read by
/// `v_readlane_b32 s22, v62, 63` after EXEC is back (the FSR passes).
const OR_READ_AT_63: [u32; 24] = [
    0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
    0xD501_003E,
    0x0022_0080, // v_cndmask_b32 v62, 0, v0, s[8:9]
    0x387C_7CFA,
    0xFF04_B13E, // v_or_b32 v62, v62, v62 quad_perm:[1,0,3,2] fi:1
    0x387C_7CFA,
    0xFF04_4E3E, // v_or_b32 v62, v62, v62 quad_perm:[2,3,0,1] fi:1
    0x387C_7CFA,
    0xFF05_413E, // v_or_b32 v62, v62, v62 row_half_mirror fi:1
    0x387C_7CFA,
    0xFF05_403E, // v_or_b32 v62, v62, v62 row_mirror fi:1
    0xD778_003F,
    0x0201_013E, // v_permlanex16_b32 v63, v62, 0, 0
    0x387C_7F3E, // v_or_b32 v62, v62, v63
    0xD760_0016,
    0x0001_013E, // v_readlane_b32 s22, v62, 0
    0x387C_7C16, // v_or_b32 v62, s22, v62
    0xBEFE_0408, // s_mov_b64 exec, s[8:9]
    0xD760_0016,
    0x0001_7F3E, // v_readlane_b32 s22, v62, 63
    0x7E04_0216, // v_mov_b32 v2, s22
    0xBF80_0000,
    0xBF80_0000,
    0xBF80_0000,
];

/// In lockstep every lane gets the console's value: the spin loop's fourth
/// pass (only lanes 48 on still wait at the third), the flag and mask of the
/// lanes from 40 on, and the OR of all 64 thread ids.
#[test]
#[allow(clippy::type_complexity)]
fn lane_masks_as_data_in_lockstep_match_the_console_on_every_gpu() {
    use super::mask_scc_tests::{flags, spin};
    let high = u32::MAX << 8;
    let programs: [(&str, Vec<u32>, &[u32], Vec<u32>); 3] = [
        ("spin loop", spin(true, true), &[2], vec![4]),
        (
            "flag and mask",
            flags(true, true, 40),
            &[1, 2, 3, 4, 5],
            vec![17, 1, 0, high, u32::MAX],
        ),
        (
            "reduction at lane 63",
            OR_READ_AT_63.to_vec(),
            &[2],
            vec![63],
        ),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut wrong = Vec::new();
    for (adapter, host) in &Host::each_hardware() {
        for (name, body, stored, want) in &programs {
            let mut w = PROLOGUE.to_vec();
            w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
            w.extend_from_slice(body);
            for (slot, &v) in stored.iter().enumerate() {
                let [lo, hi] = store(v);
                w.extend([lo | (4 * slot as u32), hi]);
            }
            w.push(S_ENDPGM);
            let mut n = native(&w, 0);
            n.vgprs = 64;
            let shader = lowered(&n, true).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{name} on {adapter}: {e}"));
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[
                            View::Texture(1, 1, &[[0.0; 4]]),
                            View::Buffer {
                                data: &[0; 4],
                                stride: Stride::Structured(16),
                            },
                            View::RawUav(64 * 8),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{name} on {adapter}: {e}"));
            let bad: Vec<_> = out[0]
                .chunks(8)
                .take(64)
                .enumerate()
                .filter(|(_, got)| got[..want.len()] != want[..])
                .map(|(l, got)| format!("lane {l}: {:?}", &got[..want.len()]))
                .collect();
            println!(
                "{name} on {adapter}: {} of 64 lanes differ from {want:?}",
                bad.len()
            );
            wrong.extend(bad.into_iter().take(4).map(|b| format!("{name}: {b}")));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
