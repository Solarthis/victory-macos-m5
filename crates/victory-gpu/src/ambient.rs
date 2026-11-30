//! A sky-following stand-in for the title's ray-traced indirect light.
//!
//! Ported from Belobug's `VIctory-Belobug-AMD` (`origin/main`: commits
//! `0603123`, `4f45ab8`, `4ffc476`, `cd9f78c`, `44dcd43`, `c3bd561`,
//! `705a2d0`, `e48eb83`, `4f62c2a`, GPL-3.0-or-later).
//!
//! Without ray tracing, the title's indirect diffuse resolve pass
//! (`CS_ScreenProbes_TemporalResolve_*`) leaves near-zero or uninitialized
//! probe memory, making characters and shadowed surfaces very dark or flat
//! purple/magenta. Right after that pass, this shader replaces its R9G9B9E5
//! (packed in `R32_UINT`) diffuse light output with a sky-coloured stand-in
//! derived from the title's reflection sky dome (`ps_sky_paraboloid_reflection`,
//! `R16G16B16A16_FLOAT`), attenuated in creases and under objects using the
//! scene's depth buffer. It also clamps the final reflection pass
//! (`CS_UpdateHistory`) to a fraction of the stand-in level so unoccluded sky
//! reflections do not whitewash glossy indoor surfaces.
//!
//! Gated by `LEONIDA_STANDIN_LIGHT` (`1` / default on; `0` / `off` disables).
//! Belobug's tuning variables also apply when enabled:
//! - `VICTORY_AMBIENT`: `off` disables; `<level>` sets the fallback constant
//!   level (default `0.6`).
//! - `VICTORY_AMBIENT_SKY`: `off` keeps the constant; `gain,least,power` sets
//!   sky tracking (default `0.36,0.05,0.4`).
//! - `VICTORY_AMBIENT_TINT`: `r,g,b` fallback constant colour (default
//!   `1.0,0.98,0.94`).
//! - `VICTORY_AMBIENT_SHADE`: `strength,radius,near,tan_y` crease AO shading
//!   from scene depth (default `1.0,0.6,0.1,0.45`).
//! - `VICTORY_AMBIENT_REFLECT`: reflection cap as a fraction of the stand-in
//!   (default `0.5`; `0` leaves reflections untouched).
//! - `VICTORY_AMBIENT_FILE`: live tuning file path (diagnostics builds).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::compute::{Param, srv, uav};
use crate::host::{HostList, host};
use crate::object::This;
use crate::resource::HostTexture;

/// The diffuse resolve programs this pass follows, by name prefix.
pub(crate) const PROGRAM: &[u8] = b"CS_ScreenProbes_TemporalResolve";
/// Where the resolve writes indirect diffuse light (R9G9B9E5 as `R32_UINT`):
/// root parameter and dword offset in its descriptor table.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
/// Where the resolve reads scene depth (reversed depth): root parameter and
/// dword offset in its descriptor table.
pub(crate) const DEPTH: (u8, u32) = (0, 464);

/// The program that writes reflections for the last time in a frame, and where
/// it writes them (R9G9B9E5 as `R32_UINT`).
pub(crate) const REFLECTED: &[u8] = b"CS_UpdateHistory";
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);

/// The program that draws the sky dome as the title reflects it.
pub(crate) const SKY: &[u8] = b"ps_sky_paraboloid_reflection";

/// Fallback constant level when sky tracking is off or before the sky is drawn.
const DEFAULT_LEVEL: f32 = 0.6;

fn parse_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim),
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
    )
}

fn parse_level(standin_on: bool, ambient_var: Option<&str>) -> Option<f32> {
    if !standin_on {
        return None;
    }
    let set = ambient_var.unwrap_or("").trim();
    if set.eq_ignore_ascii_case("off") {
        return None;
    }
    let level = set
        .parse::<f32>()
        .ok()
        .filter(|l| l.is_finite() && *l >= 0.0)
        .unwrap_or(DEFAULT_LEVEL);
    Some(level)
}

/// Whether the constant / sky-following stand-in light is active
/// (`LEONIDA_STANDIN_LIGHT=1` by default, `=0` off; `VICTORY_AMBIENT=off`
/// disables it; `VICTORY_AMBIENT=estimate` hands off to `crate::ambient_estimate`
/// so the two never double-write the resolve or reflection targets).
pub(crate) fn enabled() -> bool {
    !crate::ambient_estimate::on() && level().is_some()
}

/// The constant / sky-following stand-in's current parameters and last drawn
/// sky dome, reused by `crate::ambient_estimate` for `VICTORY_AMBIENT_FLOOR`.
#[allow(clippy::type_complexity)]
pub(crate) fn light_now() -> (f32, [f32; 3], Option<[f32; 3]>, Option<Arc<HostTexture>>) {
    let base = live_level()
        .or_else(level)
        .unwrap_or(DEFAULT_LEVEL);
    let dome = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    (base, tint(), follow(), dome)
}

/// Fallback constant level, or `None` when disabled.
pub(crate) fn level() -> Option<f32> {
    static LEVEL: OnceLock<Option<f32>> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let standin = parse_enabled(std::env::var("LEONIDA_STANDIN_LIGHT").ok().as_deref());
        let ambient = std::env::var("VICTORY_AMBIENT").ok();
        let out = parse_level(standin, ambient.as_deref());
        if !standin {
            tracing::info!("stand-in indirect light disabled (LEONIDA_STANDIN_LIGHT=0)");
        }
        out
    })
}

/// Live level and tint from `VICTORY_AMBIENT_FILE`, if any.
static LIVE: Mutex<Option<(f32, [f32; 3])>> = Mutex::new(None);
/// Live reflection cap from `VICTORY_AMBIENT_FILE`, if any.
static KEEP: Mutex<Option<f32>> = Mutex::new(None);
/// Live reflection floor from `VICTORY_AMBIENT_FILE`, if any.
static LEAST: Mutex<f32> = Mutex::new(0.0);
/// Live sky-follow override from `VICTORY_AMBIENT_FILE`, if any.
static FOLLOW: Mutex<Option<Option<[f32; 3]>>> = Mutex::new(None);
/// Live crease-shading override from `VICTORY_AMBIENT_FILE`, if any.
static SHADE: Mutex<Option<[f32; 4]>> = Mutex::new(None);

/// The sky dome `ps_sky_paraboloid_reflection` last drew into (`R16G16B16A16_FLOAT`).
/// Held as an `Arc<HostTexture>` so the host texture outlives any title release.
static SKY_IMAGE: Mutex<Option<Arc<HostTexture>>> = Mutex::new(None);

/// Records the sky dome render target when `ps_sky_paraboloid_reflection` draws.
/// The sky program draws twice a frame (into the `R16G16B16A16_FLOAT` dome and
/// into a brighter `R11G11B10` image); only the `R16G16B16A16_FLOAT` dome is
/// followed so the light does not jump between frames.
pub(crate) fn sky_drawn(image: usize) {
    let Some(copy) = crate::resource::host_copy(image as This) else {
        return;
    };
    // SAFETY: a live resource.
    let d = unsafe { copy.texture.GetDesc() };
    if d.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
    {
        return;
    }
    let mut held = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner());
    if !held.as_ref().is_some_and(|h| Arc::ptr_eq(h, &copy)) {
        *held = Some(copy);
    }
}

fn tint() -> [f32; 3] {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, tint)) = *live {
        return tint;
    }
    static SET: OnceLock<[f32; 3]> = OnceLock::new();
    *SET.get_or_init(|| {
        let set: Vec<f32> = std::env::var("VICTORY_AMBIENT_TINT")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        match set[..] {
            [r, g, b] => [r, g, b],
            _ => [1.0, 0.98, 0.94],
        }
    })
}

pub(crate) fn keep() -> f32 {
    if let Some(live) = *KEEP.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_REFLECT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|k: &f32| k.is_finite() && *k >= 0.0)
            .unwrap_or(0.5)
    })
}

/// `[gain, least, power]` for `gain * mean^power + least`, or `None` when
/// `VICTORY_AMBIENT_SKY=off`.
fn follow() -> Option<[f32; 3]> {
    if let Some(live) = *FOLLOW.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_SKY").unwrap_or_default();
        if set.trim().eq_ignore_ascii_case("off") {
            return None;
        }
        let mut follow = [0.36, 0.05, 0.4];
        for (to, v) in follow.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        Some(follow)
    })
}

/// `[strength, radius, near, tan_y]` for crease and under-object shading.
pub(crate) fn shade() -> [f32; 4] {
    if let Some(live) = *SHADE.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<[f32; 4]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6, 0.1, 0.45];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

/// Live tuning file reader (`VICTORY_AMBIENT_FILE`, diagnostics builds only).
fn live_level() -> Option<f32> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if !cfg!(feature = "diagnostics") {
            return;
        }
        let Some(file) = std::env::var_os("VICTORY_AMBIENT_FILE") else {
            return;
        };
        let _ = std::thread::Builder::new()
            .name("victory-ambient".into())
            .spawn(move || loop {
                let read: Vec<f32> = std::fs::read_to_string(&file)
                    .unwrap_or_default()
                    .split_whitespace()
                    .filter_map(|v| v.parse().ok())
                    .collect();
                if let [gain, least, ref rest @ ..] = read[..]
                    && matches!(rest.len(), 0 | 1 | 4 | 5)
                {
                    let (power, rest) = match rest.len() % 2 {
                        1 => (rest[0], &rest[1..]),
                        _ => (0.4, rest),
                    };
                    if let [s, r, n, t] = rest[..] {
                        *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = Some([s, r, n, t]);
                    }
                    let new = Some(Some([gain, least, power]));
                    let mut follow = FOLLOW.lock().unwrap_or_else(|e| e.into_inner());
                    if *follow != new {
                        tracing::info!(
                            gain,
                            least,
                            power,
                            "ambient light follows the sky, set from the file"
                        );
                        *follow = new;
                    }
                } else if let [level, r, g, b, ref rest @ ..] = read[..] {
                    *FOLLOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
                    if let [s, r, n, t, ref last @ ..] = rest[..] {
                        *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = Some([s, r, n, t]);
                        if let [k, ref floor @ ..] = last[..] {
                            *KEEP.lock().unwrap_or_else(|e| e.into_inner()) = Some(k.max(0.0));
                            *LEAST.lock().unwrap_or_else(|e| e.into_inner()) =
                                floor.first().map_or(0.0, |f| f.max(0.0));
                        }
                    }
                    let new = Some((level.max(0.0), [r, g, b]));
                    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
                    if *live != new {
                        tracing::info!(level, r, g, b, "ambient light set from the file");
                        *live = new;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            });
    });
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).map(|(level, _)| level)
}

const SOURCE: &str = r#"
cbuffer Floor : register(b0) {
    float level; float3 tint;
    float strength; float radius; float near; float tan_y;
    float gain; float least; float held; float floor_part;
    float power; uint width; uint height; uint sky_w;
    uint sky_h;
};
Texture2DArray<float4> sky : register(t1);
RWTexture2D<uint> light : register(u0);
Texture2D<float> depth : register(t0);

// The light, from the sky's mean when it follows the sky (gain above 0).
float3 from_around() {
    if (gain <= 0.0 || sky_w == 0 || sky_h == 0) return tint * level;
    float3 sum = 0.0;
    const int N = 8;
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            // The sun's own texels are held down: it lights by itself.
            int px = (x * 2 + 1) * int(sky_w) / (N * 2);
            int py = (y * 2 + 1) * int(sky_h) / (N * 2);
            float3 there = sky.Load(int4(px, py, 0, 0)).rgb;
            sum += clamp(there, 0.0, 8.0);
        }
    }
    float3 mean = sum / float(N * N);
    float m = dot(mean, float3(0.2126, 0.7152, 0.0722));
    // The sky's colour, half washed out (the ground lights too); a dark
    // sky has none worth following.
    const float3 NIGHT = float3(0.6, 0.75, 1.0);
    float3 hue = lerp(NIGHT, lerp(float3(1.0, 1.0, 1.0), mean / max(m, 1e-6), 0.5), saturate(m / 0.05));
    return hue * (gain * pow(max(m, 0.0), power) + least);
}

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = near / max(d, 1e-7);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

// How much of the light from around reaches the texel: 1 in the open.
float open_to_light(int2 p, float2 size) {
    float3 c = seen(p, size);
    if (c.z > 400.0) return 1.0;
    float3 l = seen(p + int2(-1, 0), size);
    float3 r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size);
    float3 d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0.0, 0.0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float px = radius * size.y / (2.0 * tan_y * c.z);
    if (px < 1.5) return 1.0;
    px = min(px, 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    float sum = 0.0;
    const int N = 16;
    for (int i = 0; i < N; i++) {
        float a = float(i) * 2.399963 + noise * 6.2831853;
        float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5) / float(N)) * px);
        float3 v = seen(p + int2(floor(o + 0.5)), size) - c;
        float vv = dot(v, v);
        float over = dot(v, n) - 0.004 * c.z - 0.005;
        sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
    }
    return saturate(1.0 - strength * 2.0 * sum / float(N));
}

float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}

uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float most = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(most, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (most * scale >= 511.5) {
        e = min(e + 1, 31);
        scale = exp2(float(24 - e));
    }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    if (held > 0.0) {
        // Reflections: no brighter than a part of the light around.
        const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
        float3 seen_there = unpack(light[at.xy]);
        float3 around = from_around();
        float most = dot(around, LUMA) * held;
        float has = dot(seen_there, LUMA);
        float3 floor_light = around * floor_part;
        if (has > most) light[at.xy] = pack(seen_there * (most / max(has, 1e-6)));
        else if (has < dot(floor_light, LUMA)) light[at.xy] = pack(floor_light);
        return;
    }
    float open = strength > 0.0 ? open_to_light(int2(at.xy), float2(width, height)) : 1.0;
    light[at.xy] = pack(from_around() * open);
}
"#;

/// Descriptor-table slots rotated across in-flight lists (3 descriptors per slot).
const SLOTS: u32 = 1024;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let table = [uav(0, 1), srv(0, 2)];
    let (root, pso) = crate::compute::pipeline(
        SOURCE,
        s!("ambient"),
        0,
        &[
            Param::Constants { register: 0, count: 17 },
            Param::Table(&table),
        ],
    )?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain heap creation and increment query on a live device.
    unsafe {
        let views = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SLOTS * 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(Pass {
            root,
            pso,
            views,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
        })
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; a null resource UAV barrier orders all UAV work.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Replaces `light`'s indirect diffuse output with the sky-following stand-in
/// (attenuated in creases from `depth`), in `list`. Returns true if recorded
/// (the list's descriptor heaps, compute root signature, and PSO were changed).
pub(crate) fn raise(list: &HostList, light: This, depth: Option<This>) -> bool {
    record(list, light, depth, 0.0)
}

/// Caps the reflections in `image` to a fraction of the stand-in light, in
/// `list`. Returns true if recorded.
pub(crate) fn hold(list: &HostList, image: This) -> bool {
    let held = keep();
    if held <= 0.0 || !record(list, image, None, held) {
        return false;
    }
    static HELD: std::sync::Once = std::sync::Once::new();
    HELD.call_once(|| tracing::info!(held, "reflections held to the stand-in light"));
    true
}

fn depth_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        }
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        _ => None,
    }
}

fn record(list: &HostList, light: This, depth: Option<This>, held: f32) -> bool {
    let (Some(level), Some(host)) = (level(), host()) else {
        return false;
    };
    let Some(light) = crate::resource::host_resource(light) else {
        return false;
    };
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(pass) = PASS
        .get_or_init(|| {
            make(&host.device)
                .inspect_err(|e| tracing::warn!(error = %e, "no stand-in indirect light"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { light.GetDesc() };
    static ONCE: std::sync::Once = std::sync::Once::new();
    if d.Format != DXGI_FORMAT_R32_UINT {
        ONCE.call_once(|| {
            tracing::warn!(format = d.Format.0, "no stand-in indirect light: unexpected format");
        });
        return false;
    }
    ONCE.call_once(|| {
        tracing::info!(
            level,
            width = d.Width,
            height = d.Height,
            "stand-in indirect light active (LEONIDA_STANDIN_LIGHT=1)"
        );
    });
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS * 3;
    // The sky dome, if sky following is enabled and the title has drawn it.
    let sky_image = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let sky = follow().and_then(|f| {
        let copy = sky_image.as_ref()?;
        // SAFETY: a live resource.
        let sd = unsafe { copy.texture.GetDesc() };
        static SEEN: std::sync::Once = std::sync::Once::new();
        SEEN.call_once(|| {
            tracing::info!(
                format = sd.Format.0,
                width = sd.Width,
                height = sd.Height,
                slices = sd.DepthOrArraySize,
                "stand-in indirect light following sky dome"
            );
        });
        Some((copy, f, sd.Format, sd.Width as u32, sd.Height))
    });
    static FOLLOWS: std::sync::Once = std::sync::Once::new();
    if let Some((copy, f, _, _, _)) = sky {
        FOLLOWS.call_once(|| {
            tracing::info!(
                gain = f[0],
                least = f[1],
                power = f[2],
                "stand-in light sky tracking active"
            );
        });
        list.keep(&copy.texture);
        let read = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0) as u32;
        if let Some(barrier) = list.move_texture(copy, read) {
            // SAFETY: an open list and a live texture the list keeps.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
    }
    list.keep(&light);
    // The depth buffer the resolve just read, matching the light image's size.
    let depth = depth
        .and_then(crate::resource::host_resource)
        .and_then(|t| {
            // SAFETY: a live resource.
            let td = unsafe { t.GetDesc() };
            let fmt = depth_srv_format(td.Format)?;
            ((td.Width, td.Height) == (d.Width, d.Height)).then_some((t, fmt))
        });
    if let Some((ref dt, _)) = depth {
        list.keep(dt);
        static DEPTH_OK: std::sync::Once = std::sync::Once::new();
        DEPTH_OK.call_once(|| {
            tracing::info!(
                width = d.Width,
                height = d.Height,
                "stand-in light crease shading active from scene depth"
            );
        });
    }
    let l = &list.list;
    uav_barrier(l);
    // SAFETY: an open list; live textures kept by the list; `light` is in UAV
    // state after the resolve/reflection pass; `slot..slot+3` is free.
    unsafe {
        let cpu = pass.views.GetCPUDescriptorHandleForHeapStart();
        let gpu = pass.views.GetGPUDescriptorHandleForHeapStart();
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + (slot * pass.step) as usize,
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        host.device
            .CreateUnorderedAccessView(&light, None::<&ID3D12Resource>, Some(&view), at);
        let seen = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: depth
                .as_ref()
                .map_or(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, |(_, f)| *f),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let beside = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: at.ptr + pass.step as usize,
        };
        host.device
            .CreateShaderResourceView(depth.as_ref().map(|(t, _)| t), Some(&seen), beside);
        let around = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: sky.map_or(DXGI_FORMAT_R16G16B16A16_FLOAT, |s| s.2),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                },
            },
        };
        let third = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: at.ptr + 2 * pass.step as usize,
        };
        host.device
            .CreateShaderResourceView(sky.map(|s| &s.0.texture), Some(&around), third);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        let [r, g, b] = tint();
        let level = live_level().unwrap_or(level);
        let [strength, radius, near, tan_y] = shade();
        let strength = if depth.is_some() { strength } else { 0.0 };
        let [gain, least, power] = sky.map_or([0.0, 0.0, 1.0], |s| s.1);
        let (sky_w, sky_h) = sky.map_or((0, 0), |s| (s.3, s.4));
        let floor = *LEAST.lock().unwrap_or_else(|e| e.into_inner());
        let constants = [
            level.to_bits(),
            r.to_bits(),
            g.to_bits(),
            b.to_bits(),
            strength.to_bits(),
            radius.to_bits(),
            near.to_bits(),
            tan_y.to_bits(),
            gain.to_bits(),
            least.to_bits(),
            held.to_bits(),
            floor.to_bits(),
            power.to_bits(),
            d.Width as u32,
            d.Height,
            sky_w,
            sky_h,
        ];
        l.SetComputeRoot32BitConstants(0, 17, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.step),
            },
        );
        l.Dispatch((d.Width as u32).div_ceil(8), d.Height.div_ceil(8), 1);
    }
    uav_barrier(l);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gating_defaults_on_and_disables_on_zero() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("")));
        assert!(parse_enabled(Some("1")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert_eq!(parse_level(true, None), Some(DEFAULT_LEVEL));
        assert_eq!(parse_level(false, None), None);
        assert_eq!(parse_level(false, Some("0.8")), None);
        assert_eq!(parse_level(true, Some("off")), None);
        assert_eq!(parse_level(true, Some("0.4")), Some(0.4));
    }

    /// The compute pass compiles with the host's HLSL compiler (including
    /// Wine's vkd3d-shader) and D3D12/D3DMetal accepts the PSO.
    #[test]
    fn ambient_pass_builds() {
        let _ = tracing_subscriber::fmt().with_test_writer().try_init();
        let Some(host) = crate::host::host() else {
            return;
        };
        make(&host.device).expect("the stand-in light pass builds");
    }

    fn unpack_r9g9b9e5(v: u32) -> [f32; 3] {
        let scale = 2.0f32.powi((v >> 27) as i32 - 24);
        [
            (v & 511) as f32 * scale,
            ((v >> 9) & 511) as f32 * scale,
            ((v >> 18) & 511) as f32 * scale,
        ]
    }

    fn pack_r9g9b9e5(c: [f32; 3]) -> u32 {
        let c = c.map(|v| v.clamp(0.0, 65408.0));
        let most = c[0].max(c[1]).max(c[2]);
        let mut e = ((most.max(1e-9).log2().floor() as i32) + 16).clamp(0, 31);
        let mut scale = 2.0f32.powi(24 - e);
        if most * scale >= 511.5 {
            e = (e + 1).min(31);
            scale = 2.0f32.powi(24 - e);
        }
        let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
        m[0] | (m[1] << 9) | (m[2] << 18) | ((e as u32) << 27)
    }

    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn test_buffer(
        device: &ID3D12Device,
        heap: D3D12_HEAP_TYPE,
        bytes: u64,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation on a live device.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res) }.unwrap();
        res.unwrap()
    }

    fn test_tex2d(
        device: &ID3D12Device,
        w: u32,
        h: u32,
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation on a live device.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res) }.unwrap();
        res.unwrap()
    }

    fn run_pass(
        pass: &Pass,
        init_light: u32,
        sky_rgb: Option<[f32; 3]>,
        held: f32,
    ) -> [f32; 3] {
        let host = crate::host::host().unwrap();
        let device = &host.device;
        let (w, h) = (16u32, 16u32);
        let light = test_tex2d(
            device,
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let stride_u32 = (w * 4).next_multiple_of(256);
        let up_light = test_buffer(device, D3D12_HEAP_TYPE_UPLOAD, u64::from(stride_u32 * h), D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: upload buffer mapped for writes within its footprint.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            up_light.Map(0, None, Some(&mut ptr)).unwrap();
            for y in 0..h {
                for x in 0..w {
                    *ptr.cast::<u32>().add((y * (stride_u32 / 4) + x) as usize) = init_light;
                }
            }
            up_light.Unmap(0, None);
        }
        let sky_res = sky_rgb.map(|rgb| {
            let tex = test_tex2d(device, w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let stride = (w * 8).next_multiple_of(256);
            let up = test_buffer(device, D3D12_HEAP_TYPE_UPLOAD, u64::from(stride * h), D3D12_RESOURCE_STATE_GENERIC_READ);
            let px = [f32_to_f16(rgb[0]), f32_to_f16(rgb[1]), f32_to_f16(rgb[2]), f32_to_f16(1.0)];
            // SAFETY: upload buffer mapped for writes within its footprint.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                up.Map(0, None, Some(&mut ptr)).unwrap();
                for y in 0..h {
                    for x in 0..w {
                        *ptr.cast::<[u16; 4]>().add((y * (stride / 8) + x) as usize) = px;
                    }
                }
                up.Unmap(0, None);
            }
            (tex, up, stride)
        });
        let back = test_buffer(device, D3D12_HEAP_TYPE_READBACK, u64::from(stride_u32 * h), D3D12_RESOURCE_STATE_COPY_DEST);
        let list = host.new_list().unwrap();
        let l = &list.list;
        let loc_tex = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let loc_buf = |r: &ID3D12Resource, fmt: DXGI_FORMAT, pitch: u32| D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                },
            },
        };
        let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS * 3;
        // SAFETY: live resources, open command list, valid descriptors.
        unsafe {
            l.CopyTextureRegion(&loc_tex(&light), 0, 0, 0, &loc_buf(&up_light, DXGI_FORMAT_R32_UINT, stride_u32), None);
            l.ResourceBarrier(&[crate::host::transition(&light, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            if let Some((ref st, ref su, sp)) = sky_res {
                l.CopyTextureRegion(&loc_tex(st), 0, 0, 0, &loc_buf(su, DXGI_FORMAT_R16G16B16A16_FLOAT, sp), None);
                l.ResourceBarrier(&[crate::host::transition(
                    st,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
            }
            let cpu = pass.views.GetCPUDescriptorHandleForHeapStart();
            let gpu = pass.views.GetGPUDescriptorHandleForHeapStart();
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + (slot * pass.step) as usize };
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            device.CreateUnorderedAccessView(&light, None::<&ID3D12Resource>, Some(&view), at);
            let seen = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&seen), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + pass.step as usize });
            let around = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(
                sky_res.as_ref().map(|(t, _, _)| t),
                Some(&around),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + 2 * pass.step as usize },
            );
            l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            l.SetComputeRootSignature(&pass.root);
            l.SetPipelineState(&pass.pso);
            let (gain, least, power, sky_w, sky_h) = if sky_res.is_some() {
                (0.36f32, 0.05f32, 0.4f32, w, h)
            } else {
                (0.0, 0.0, 1.0, 0, 0)
            };
            let constants = [
                0.6f32.to_bits(), 1.0f32.to_bits(), 0.98f32.to_bits(), 0.94f32.to_bits(),
                0.0f32.to_bits(), 0.6f32.to_bits(), 0.1f32.to_bits(), 0.45f32.to_bits(),
                gain.to_bits(), least.to_bits(), held.to_bits(), 0.0f32.to_bits(),
                power.to_bits(), w, h, sky_w, sky_h,
            ];
            l.SetComputeRoot32BitConstants(0, 17, constants.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + u64::from(slot * pass.step) });
            l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
            uav_barrier(l);
            l.ResourceBarrier(&[crate::host::transition(&light, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyTextureRegion(&loc_buf(&back, DXGI_FORMAT_R32_UINT, stride_u32), 0, 0, 0, &loc_tex(&light), None);
        }
        list.close();
        host.execute(&[&list]);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: readback buffer finished on the GPU; (8, 8) is inside the 16x16 footprint.
        let val = unsafe {
            back.Map(0, None, Some(&mut ptr)).unwrap();
            let v = *ptr.cast::<u32>().add((8 * (stride_u32 / 4) + 8) as usize);
            back.Unmap(0, None);
            v
        };
        unpack_r9g9b9e5(val)
    }

    /// Executes the stand-in compute pass on the host GPU: verifies magenta
    /// probe garbage is replaced, day/night sky tracking changes level and hue,
    /// and reflection clamping bounds bright speculars.
    #[test]
    fn standin_replaces_magenta_follows_sky_and_clamps_reflections() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let pass = make(&host.device).expect("stand-in pass builds");
        let magenta = pack_r9g9b9e5([10.0, 0.0, 10.0]);
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

        // Fallback constant (no sky bound yet, null SRVs).
        let fallback = run_pass(&pass, magenta, None, 0.0);
        assert!((fallback[0] - 0.6).abs() < 0.02 && fallback[1] > 0.5, "fallback={fallback:?}");

        // Night sky: dim bluish tint.
        let night = run_pass(&pass, magenta, Some([0.001, 0.001, 0.002]), 0.0);
        assert!(night[2] > night[0] && luma(night) < 0.12 && luma(night) > 0.03, "night={night:?}");

        // Day sky: significantly brighter than night and follows sky hue.
        let day = run_pass(&pass, magenta, Some([1.0, 1.3, 2.0]), 0.0);
        assert!(luma(day) > luma(night) * 3.0 && day[2] > day[0], "day={day:?} night={night:?}");

        // Reflection clamp (held = 0.5) bounds bright sky reflection on glossy indoor surfaces.
        let bright_refl = pack_r9g9b9e5([5.0, 5.0, 5.0]);
        let clamped = run_pass(&pass, bright_refl, Some([0.001, 0.001, 0.002]), 0.5);
        assert!(luma(clamped) <= luma(night) * 0.55, "clamped={clamped:?} night={night:?}");
    }
}
