//! What the host charges for the commands a translated frame puts between
//! its draws (`crate::drawcost`): a list of small draws into four 1280x720
//! render targets and a depth target, the way a G-buffer pass draws, run
//! plain and with one extra command after every draw — the compute
//! dispatch of an inline indirect clamp between two UAV barriers, a UAV
//! barrier alone, a pipeline change — and as indirect draws, each list
//! recorded, submitted and waited for as a frame's are.
//!
//! `tools/macos/test-wine.sh --release -p victory-gpu --lib pass_breaks --
//! --ignored --nocapture` (`PASS_BREAKS_DRAWS`, `PASS_BREAKS_ROUNDS`). The
//! numbers are this machine's: compare variants of one run.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::compute::Param;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const TARGETS: usize = 4;

const SOURCE: &str = r#"
cbuffer draw : register(b0) { uint index; };
static const float2 CORNERS[6] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 0), float2(1, 1), float2(0, 1) };
float4 vs(uint v : SV_VertexID) : SV_Position {
    // A 32x32 pixel square per draw, walking over the picture.
    uint i = index % 880;
    float2 p = (float2(i % 40, i / 40) + CORNERS[v % 6]) * 32.0;
    return float4(p.x / 640.0 - 1.0, 1.0 - p.y / 360.0, 0.5, 1.0);
}
struct Out { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; };
Out ps(float4 at : SV_Position) {
    Out o;
    float k = (index & 255) / 255.0;
    o.a = float4(k, at.x / 1280.0, at.y / 720.0, 1.0);
    o.b = o.a.yzxw;
    o.c = o.a.zxyw;
    o.d = o.a.wzyx;
    return o;
}
Out ps_plain(float4 at : SV_Position) {
    Out o;
    o.a = float4(at.x / 1280.0, at.y / 720.0, 0.5, 1.0);
    o.b = o.a.yzxw;
    o.c = o.a.zxyw;
    o.d = o.a.wzyx;
    return o;
}
float4 ps_one(float4 at : SV_Position) : SV_Target0 { return float4(at.x / 1280.0, at.y / 720.0, 0.5, 1.0); }
"#;

const CLAMP: &str = r#"
RWByteAddressBuffer marks : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 i : SV_DispatchThreadID) { marks.Store(i.x * 4, i.x); }
"#;

/// The clamp as a draw: a vertex shader writing through a root UAV, no
/// pixel shader and every vertex at one point, so nothing is rasterized and
/// the render pass goes on.
const VS_CLAMP: &str = r#"
RWByteAddressBuffer marks : register(u0);
float4 main(uint v : SV_VertexID) : SV_Position {
    marks.Store(v * 4, v);
    return float4(2.0, 2.0, 0.5, 1.0);
}
"#;

fn env(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Bench {
    host: &'static crate::host::Host,
    root: ID3D12RootSignature,
    pso: [ID3D12PipelineState; 2],
    clamp: (ID3D12RootSignature, ID3D12PipelineState),
    /// [`VS_CLAMP`]'s root signature and pipeline, if the host makes it.
    vs_clamp: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    signature: ID3D12CommandSignature,
    targets: Vec<ID3D12Resource>,
    depth: ID3D12Resource,
    scratch: ID3D12Resource,
    scratch_data: *mut u8,
    arguments: ID3D12Resource,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Variant {
    Plain,
    Clamp,
    UavBarrier,
    PsoChange,
    Indirect,
    IndirectClamp,
    VsClamp,
    IndirectVsClamp,
    /// The draws split over this many lists run in one submission (what
    /// cutting a host list costs).
    Lists(u32),
    /// Indirect draws after a prelude list clamping every record, one
    /// dispatch each between UAV barriers (hoisted clamps).
    PreludeClamp,
}

impl Bench {
    fn new(draws: u32) -> Self {
        let host = crate::host::host().expect("a host GPU");
        let blob = |source: &str, entry: windows::core::PCSTR, target: windows::core::PCSTR| {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names outlive the call.
            unsafe { D3DCompile(source.as_ptr().cast(), source.len(), s!("bench"), None, None, entry, target, 0, 0, &mut code, None) }
                .unwrap();
            code.unwrap()
        };
        let vs = blob(SOURCE, s!("vs"), s!("vs_5_1"));
        let pixel = [
            (blob(SOURCE, s!("ps"), s!("ps_5_1")), TARGETS, "4 targets, constants in both stages"),
            (blob(SOURCE, s!("ps_plain"), s!("ps_5_1")), TARGETS, "4 targets"),
            (blob(SOURCE, s!("ps_one"), s!("ps_5_1")), 1, "1 target"),
        ];
        // SAFETY: the blobs' own bytes.
        let bytes = |b: &ID3DBlob| unsafe {
            D3D12_SHADER_BYTECODE { pShaderBytecode: b.GetBufferPointer(), BytecodeLength: b.GetBufferSize() }
        };
        let root = crate::compute::root_signature(&host.device, &[Param::Constants { register: 0, count: 1 }]).unwrap();
        let pso = |ps: &ID3DBlob, targets: usize, depth_func| {
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed for the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: bytes(&vs),
                PS: bytes(ps),
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: targets as u32,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.BlendState.IndependentBlendEnable = true.into();
            for i in 0..targets {
                desc.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
                let rt = &mut desc.BlendState.RenderTarget[i];
                rt.RenderTargetWriteMask = 0xf;
                rt.SrcBlend = D3D12_BLEND_ONE;
                rt.DestBlend = D3D12_BLEND_ZERO;
                rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_ONE;
                rt.DestBlendAlpha = D3D12_BLEND_ZERO;
                rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                rt.LogicOp = D3D12_LOGIC_OP_NOOP;
            }
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = true.into();
            desc.DepthStencilState.DepthEnable = true.into();
            desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            desc.DepthStencilState.DepthFunc = depth_func;
            desc.DepthStencilState.FrontFace = D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: D3D12_STENCIL_OP_KEEP,
                StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                StencilPassOp: D3D12_STENCIL_OP_KEEP,
                StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
            };
            desc.DepthStencilState.BackFace = desc.DepthStencilState.FrontFace;
            // SAFETY: a complete description.
            unsafe { host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc) }
        };
        let mut chosen = None;
        for (ps, targets, what) in &pixel {
            match (pso(ps, *targets, D3D12_COMPARISON_FUNC_ALWAYS), pso(ps, *targets, D3D12_COMPARISON_FUNC_LESS_EQUAL)) {
                (Ok(a), Ok(b)) => {
                    println!("pass_breaks: pipelines with {what}");
                    chosen = Some(([a, b], *targets));
                    break;
                }
                (a, b) => println!("pass_breaks: no pipeline with {what}: {:?} {:?}", a.err(), b.err()),
            }
        }
        let (pso, targets) = chosen.expect("a graphics pipeline");
        let clamp = crate::compute::pipeline(CLAMP, s!("clamp"), 0, &[Param::Uav { register: 0 }]).unwrap();
        let vs_clamp = (|| {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names outlive the call.
            unsafe {
                D3DCompile(VS_CLAMP.as_ptr().cast(), VS_CLAMP.len(), s!("vsclamp"), None, None, s!("main"), s!("vs_5_1"), 0, 0, &mut code, None)
            }
            .map_err(|e| println!("pass_breaks: no vertex clamp shader: {e:?}"))
            .ok()?;
            let code = code?;
            let root = crate::compute::root_signature(&host.device, &[Param::Uav { register: 0 }]).ok()?;
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed for the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: bytes(&code),
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
                NumRenderTargets: targets as u32,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.BlendState.IndependentBlendEnable = true.into();
            for i in 0..targets {
                desc.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
                let rt = &mut desc.BlendState.RenderTarget[i];
                rt.RenderTargetWriteMask = 0;
                rt.SrcBlend = D3D12_BLEND_ONE;
                rt.DestBlend = D3D12_BLEND_ZERO;
                rt.BlendOp = D3D12_BLEND_OP_ADD;
                rt.SrcBlendAlpha = D3D12_BLEND_ONE;
                rt.DestBlendAlpha = D3D12_BLEND_ZERO;
                rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                rt.LogicOp = D3D12_LOGIC_OP_NOOP;
            }
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = true.into();
            desc.DepthStencilState.DepthEnable = false.into();
            desc.DepthStencilState.FrontFace = D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: D3D12_STENCIL_OP_KEEP,
                StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
                StencilPassOp: D3D12_STENCIL_OP_KEEP,
                StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
            };
            desc.DepthStencilState.BackFace = desc.DepthStencilState.FrontFace;
            // SAFETY: a complete description.
            match unsafe { host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc) } {
                Ok(pso) => Some((root, pso)),
                Err(e) => {
                    println!("pass_breaks: no vertex clamp pipeline: {e:?}");
                    None
                }
            }
        })();
        let texture = |format, flags, state, clear: Option<D3D12_CLEAR_VALUE>| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(WIDTH),
                Height: HEIGHT,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, clear.as_ref().map(std::ptr::from_ref), &mut made)
            }
            .unwrap();
            made.unwrap()
        };
        let targets = (0..targets)
            .map(|_| texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, None))
            .collect();
        let depth = texture(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            Some(D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 } },
            }),
        );
        let (scratch, scratch_data) = host.shared_buffer(1 << 16).unwrap();
        // One draw record (6 vertices, 1 instance) per draw, 16 bytes apart.
        let (arguments, data) = host.shared_buffer(u64::from(draws) * 16).unwrap();
        for i in 0..draws as usize {
            // SAFETY: inside the mapped buffer of `draws` records.
            unsafe { (data as *mut [u32; 4]).add(i).write([6, 1, 0, 0]) };
        }
        let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, ..Default::default() };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: a one-argument description, no root signature needed.
        unsafe {
            host.device.CreateCommandSignature(
                &D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 16, NumArgumentDescs: 1, pArgumentDescs: &argument, NodeMask: 0 },
                None,
                &mut signature,
            )
        }
        .unwrap();
        Bench { host, root, pso, clamp, vs_clamp, signature: signature.unwrap(), targets, depth, scratch, scratch_data, arguments }
    }

    /// Records, submits and waits for one list of `draws`: (record, run) ms.
    fn frame(&self, variant: Variant, draws: u32) -> (f64, f64) {
        let started = std::time::Instant::now();
        let lists = match variant {
            Variant::Lists(n) => n.max(1),
            _ => 1,
        };
        let mut recorded_lists = Vec::new();
        if variant == Variant::PreludeClamp {
            let prelude = self.host.new_list().unwrap();
            // SAFETY: an open list; our live buffers.
            unsafe {
                let l = &prelude.list;
                l.SetComputeRootSignature(&self.clamp.0);
                l.SetPipelineState(&self.clamp.1);
                l.SetComputeRootUnorderedAccessView(0, self.scratch.GetGPUVirtualAddress());
                for _ in 0..draws {
                    l.Dispatch(1, 1, 1);
                    l.ResourceBarrier(&[crate::host::uav_barrier()]);
                }
            }
            prelude.close();
            recorded_lists.push(prelude);
        }
        for part in 0..lists {
            let share = draws / lists + u32::from(part < draws % lists);
            recorded_lists.push(self.record(variant, share));
        }
        let recorded = started.elapsed();
        let runs: Vec<&crate::host::HostList> = recorded_lists.iter().collect();
        self.host.execute(&runs);
        (recorded.as_secs_f64() * 1e3, (started.elapsed() - recorded).as_secs_f64() * 1e3)
    }

    /// One closed list of `draws` as `variant` asks.
    fn record(&self, variant: Variant, draws: u32) -> crate::host::HostList {
        let list = self.host.new_list().unwrap();
        let rtvs: Vec<_> = self.targets.iter().map(|t| self.host.rtv(t, None)).collect();
        let dsv = self.host.dsv(&self.depth, None);
        // SAFETY: an open list; our live resources in the states they were made in.
        unsafe {
            let l = &list.list;
            for rtv in &rtvs {
                l.ClearRenderTargetView(*rtv, &[0.0; 4], None);
            }
            l.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            l.OMSetRenderTargets(rtvs.len() as u32, Some(rtvs.as_ptr()), false, Some(std::ptr::from_ref(&dsv)));
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: WIDTH as f32, Height: HEIGHT as f32, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: WIDTH as i32, bottom: HEIGHT as i32, ..Default::default() }]);
            l.SetGraphicsRootSignature(&self.root);
            l.SetPipelineState(&self.pso[0]);
            l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            let scratch = self.scratch.GetGPUVirtualAddress();
            for i in 0..draws {
                l.SetGraphicsRoot32BitConstants(0, 1, std::ptr::from_ref(&i).cast(), 0);
                if matches!(variant, Variant::Clamp | Variant::IndirectClamp) {
                    l.ResourceBarrier(&[crate::host::uav_barrier()]);
                    l.SetComputeRootSignature(&self.clamp.0);
                    l.SetPipelineState(&self.clamp.1);
                    l.SetComputeRootUnorderedAccessView(0, scratch);
                    l.Dispatch(1, 1, 1);
                    l.ResourceBarrier(&[crate::host::uav_barrier()]);
                    l.SetPipelineState(&self.pso[0]);
                }
                if let (Variant::VsClamp | Variant::IndirectVsClamp, Some((root, pso))) = (variant, &self.vs_clamp) {
                    l.SetGraphicsRootSignature(root);
                    l.SetPipelineState(pso);
                    l.SetGraphicsRootUnorderedAccessView(0, scratch);
                    l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
                    l.DrawInstanced(64, 1, 0, 0);
                    l.ResourceBarrier(&[crate::host::uav_barrier()]);
                    l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    l.SetGraphicsRootSignature(&self.root);
                    l.SetPipelineState(&self.pso[0]);
                    l.SetGraphicsRoot32BitConstants(0, 1, std::ptr::from_ref(&i).cast(), 0);
                }
                match variant {
                    Variant::Indirect | Variant::IndirectClamp | Variant::IndirectVsClamp | Variant::PreludeClamp => {
                        l.ExecuteIndirect(&self.signature, 1, &self.arguments, u64::from(i) * 16, None, 0)
                    }
                    _ => l.DrawInstanced(6, 1, 0, 0),
                }
                match variant {
                    Variant::UavBarrier => l.ResourceBarrier(&[crate::host::uav_barrier()]),
                    Variant::PsoChange => l.SetPipelineState(&self.pso[(i as usize + 1) % 2]),
                    _ => {}
                }
            }
        }
        list.close();
        list
    }
}

#[test]
#[ignore = "a benchmark: run alone, in release"]
fn pass_breaks() {
    let draws = env("PASS_BREAKS_DRAWS", 2000);
    let rounds = env("PASS_BREAKS_ROUNDS", 7);
    let bench = Bench::new(draws);
    let variants = [
        Variant::Plain,
        Variant::Clamp,
        Variant::UavBarrier,
        Variant::PsoChange,
        Variant::Indirect,
        Variant::IndirectClamp,
        Variant::VsClamp,
        Variant::IndirectVsClamp,
        Variant::Lists(4),
        Variant::Lists(16),
        Variant::Lists(64),
        Variant::PreludeClamp,
    ];
    // Warm-up: pipelines compiled, memory resident.
    for &v in &variants {
        bench.frame(v, draws);
    }
    // Whether the vertex clamp's writes land (the words it stores).
    if bench.vs_clamp.is_some() {
        // SAFETY: the first 64 words of our mapped scratch buffer.
        let words = unsafe { std::slice::from_raw_parts_mut(bench.scratch_data.cast::<u32>(), 64) };
        words.fill(0xdead);
        bench.frame(Variant::VsClamp, 4);
        let right = words.iter().enumerate().filter(|&(i, &w)| w == i as u32).count();
        println!("pass_breaks: vertex clamp wrote {right} of 64 words as asked");
    }
    let mut times: Vec<Vec<(f64, f64)>> = vec![Vec::new(); variants.len()];
    for round in 0..rounds {
        // Rotated so no variant always follows the same one.
        for k in 0..variants.len() {
            let i = (k + round as usize) % variants.len();
            times[i].push(bench.frame(variants[i], draws));
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let plain = median(times[0].iter().map(|t| t.0 + t.1).collect());
    println!("pass_breaks: {draws} draws into {} {WIDTH}x{HEIGHT} RGBA8 targets + D32, {rounds} rounds (medians)", bench.targets.len());
    for (v, t) in variants.iter().zip(&times) {
        let record = median(t.iter().map(|t| t.0).collect());
        let run = median(t.iter().map(|t| t.1).collect());
        let total = record + run;
        println!(
            "  {v:?}: record {record:.2} ms, submit+run {run:.2} ms, total {total:.2} ms ({:.1} us/draw; {:+.1} us/draw vs plain)",
            total * 1e3 / f64::from(draws),
            (total - plain) * 1e3 / f64::from(draws)
        );
    }
}

/// What one view costs to make on this host (CPU only, no list): each kind
/// the draw path makes (`crate::drawcost`'s mirrors, fresh tables, root
/// views, target views) written `VIEW_COSTS_ROUNDS` times into slots of a
/// shader-visible heap (render and depth targets into their own heaps),
/// and descriptor copies between heaps.
///
/// `tools/macos/test-wine.sh --release -p victory-gpu --lib view_costs --
/// --ignored --nocapture`.
#[test]
#[ignore = "a benchmark: run alone, in release"]
fn view_costs() {
    let host = crate::host::host().expect("a host GPU");
    let device = &host.device;
    let rounds = env("VIEW_COSTS_ROUNDS", 20_000);
    let slots = 4096u32;
    let heap = |kind, visible: bool| -> ID3D12DescriptorHeap {
        // SAFETY: plain creation.
        unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: slots,
                Flags: if visible { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE },
                NodeMask: 0,
            })
        }
        .unwrap()
    };
    let views = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, true);
    let staging = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, false);
    let rtvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, false);
    let dsvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, false);
    // SAFETY: plain queries.
    let (size, rtv_size, dsv_size) = unsafe {
        (
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize,
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize,
        )
    };
    let slot = |h: &ID3D12DescriptorHeap, step: usize, i: u32| {
        // SAFETY: a live heap.
        let mut handle = unsafe { h.GetCPUDescriptorHandleForHeapStart() };
        handle.ptr += (i % slots) as usize * step;
        handle
    };
    let texture = |format, flags, state| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.unwrap();
        made.unwrap()
    };
    let color = texture(
        DXGI_FORMAT_R8G8B8A8_TYPELESS,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let depth = texture(DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let (buffer, _) = host.shared_buffer(1 << 20).unwrap();
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let srv_tex = |format, mip: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: 4 - mip, ..Default::default() },
        },
    };
    let srv_buf = |format, stride: u32, flags| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4096, StructureByteStride: stride, Flags: flags },
        },
    };
    type Case<'a> = (&'a str, Box<dyn Fn(u32) + 'a>);
    let cases: Vec<Case> = vec![
        ("SRV texture, same format", Box::new(|i| {
            let d = srv_tex(DXGI_FORMAT_R8G8B8A8_UNORM, 0);
            // SAFETY: live objects, a slot of our heap.
            unsafe { device.CreateShaderResourceView(&color, Some(&d), slot(&views, size, i)) }
        })),
        ("SRV texture, sRGB, one mip in", Box::new(|i| {
            let d = srv_tex(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1);
            // SAFETY: as above.
            unsafe { device.CreateShaderResourceView(&color, Some(&d), slot(&views, size, i)) }
        })),
        ("SRV buffer, typed", Box::new(|i| {
            let d = srv_buf(DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D12_BUFFER_SRV_FLAG_NONE);
            // SAFETY: as above.
            unsafe { device.CreateShaderResourceView(&buffer, Some(&d), slot(&views, size, i)) }
        })),
        ("SRV buffer, raw", Box::new(|i| {
            let d = srv_buf(DXGI_FORMAT_R32_TYPELESS, 0, D3D12_BUFFER_SRV_FLAG_RAW);
            // SAFETY: as above.
            unsafe { device.CreateShaderResourceView(&buffer, Some(&d), slot(&views, size, i)) }
        })),
        ("SRV buffer, structured", Box::new(|i| {
            let d = srv_buf(DXGI_FORMAT_UNKNOWN, 16, D3D12_BUFFER_SRV_FLAG_NONE);
            // SAFETY: as above.
            unsafe { device.CreateShaderResourceView(&buffer, Some(&d), slot(&views, size, i)) }
        })),
        ("CBV", Box::new(|i| {
            let d = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: gpu + u64::from(i % 256) * 256, SizeInBytes: 256 };
            // SAFETY: as above.
            unsafe { device.CreateConstantBufferView(Some(&d), slot(&views, size, i)) }
        })),
        ("UAV texture", Box::new(|i| {
            let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: i % 4, PlaneSlice: 0 } },
            };
            // SAFETY: as above.
            unsafe { device.CreateUnorderedAccessView(&color, None, Some(&d), slot(&views, size, i)) }
        })),
        ("UAV buffer, raw", Box::new(|i| {
            let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { NumElements: 4096, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            // SAFETY: as above.
            unsafe { device.CreateUnorderedAccessView(&buffer, None, Some(&d), slot(&views, size, i)) }
        })),
        ("RTV", Box::new(|i| {
            let d = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_RTV { MipSlice: i % 4, PlaneSlice: 0 } },
            };
            // SAFETY: as above.
            unsafe { device.CreateRenderTargetView(&color, Some(&d), slot(&rtvs, rtv_size, i)) }
        })),
        ("DSV", Box::new(|i| {
            let d = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                Flags: D3D12_DSV_FLAG_NONE,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: i % 4 } },
            };
            // SAFETY: as above.
            unsafe { device.CreateDepthStencilView(&depth, Some(&d), slot(&dsvs, dsv_size, i)) }
        })),
        ("copy one descriptor (staging to visible)", Box::new(|i| {
            // SAFETY: slots of our heaps.
            unsafe {
                device.CopyDescriptorsSimple(1, slot(&views, size, i), slot(&staging, size, i), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            }
        })),
    ];
    // The staging heap's slots hold views to copy.
    for i in 0..slots {
        let d = srv_tex(DXGI_FORMAT_R8G8B8A8_UNORM, i % 4);
        // SAFETY: live objects, a slot of our heap.
        unsafe { device.CreateShaderResourceView(&color, Some(&d), slot(&staging, size, i)) };
    }
    println!("view_costs: {rounds} of each (median of 5 runs)");
    for (what, make) in &cases {
        let mut runs: Vec<f64> = (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                for i in 0..rounds {
                    make(i);
                }
                t.elapsed().as_secs_f64() * 1e6 / f64::from(rounds)
            })
            .collect();
        runs.sort_by(f64::total_cmp);
        println!("  {what}: {:.2} us", runs[2]);
    }
}
