//! Puts the planes of one present on screen (#15).
//!
//! On Series S, Grand Theft Auto VI hands `PresentX` two planes and draws no
//! composite of them itself (its present call, title+0x24824c1, passes both
//! to the display): plane 0, 1920x1080, holds the world and plane 1,
//! 3840x2160, the interface. The console's display blends them, in array
//! order, bottom first, each from its source rectangle (texels) to its
//! destination rectangle (fractions of the screen). This pass does the same
//! into one picture: black, the bottom plane's colour (its alpha unused),
//! then each plane above with premultiplied alpha, sampled bilinearly.
//! A plane nothing has drawn into yet is black below the interface (during
//! boot) or clear above the world. `VICTORY_PRESENT_COMPOSITE=0` turns the
//! blend off (the largest plane alone is shown).
//! `VICTORY_PRESENT_MAX` fits the final picture into the requested size,
//! with one plane or two.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Result, s};

/// Whether the planes are blended: always, unless
/// `VICTORY_PRESENT_COMPOSITE=0`.
pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PRESENT_COMPOSITE").map_or(true, |v| v != "0"))
}

/// The most planes blended: the console gives a title two.
pub(crate) const PLANES: usize = 2;

/// The texels of a `width` x `height` plane that are shown (left, top,
/// right, bottom): the title's rectangle clipped to the texture, else (none
/// given, or nothing left of it) the whole texture.
pub(crate) fn source_rect(rect: Option<[i32; 4]>, width: u32, height: u32) -> [u32; 4] {
    let whole = [0, 0, width, height];
    let Some([left, top, right, bottom]) = rect else {
        return whole;
    };
    let clip = |v: i32, most: u32| u32::try_from(v.max(0)).map_or(0, |v| v.min(most));
    let r = [clip(left, width), clip(top, height), clip(right, width), clip(bottom, height)];
    if r[0] < r[2] && r[1] < r[3] { r } else { whole }
}

/// Where on a `width` x `height` output a plane goes, in pixels: the
/// title's fractions of the screen, else (none given, or not an ordered
/// rectangle inside the screen) all of it.
pub(crate) fn destination_rect(rect: Option<[f32; 4]>, width: u32, height: u32) -> [f32; 4] {
    let inside = |v: f32| (0.0..=1.0).contains(&v);
    let [left, top, right, bottom] = rect
        .filter(|r| r.iter().all(|&v| inside(v)) && r[0] < r[2] && r[1] < r[3])
        .unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let (w, h) = (width as f32, height as f32);
    [left * w, top * h, right * w, bottom * h]
}

/// Fit the final presentation texture inside a requested host size, keeping
/// its aspect ratio. Guest render targets and upscaler inputs keep their sizes.
fn fit_output(width: u32, height: u32, limit: (u32, u32)) -> (u32, u32) {
    if width <= limit.0 && height <= limit.1 {
        return (width, height);
    }
    let (w, h) = (u64::from(width), u64::from(height));
    let (mw, mh) = (u64::from(limit.0), u64::from(limit.1));
    if mw * h <= mh * w {
        (limit.0, (h * mw / w).max(1) as u32)
    } else {
        ((w * mh / h).max(1) as u32, limit.1)
    }
}

pub(crate) fn output_size(width: u32, height: u32) -> (u32, u32) {
    static LIMIT: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    let limit = LIMIT.get_or_init(|| {
        let value = std::env::var("VICTORY_PRESENT_MAX").ok()?;
        let size = value.trim().split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .filter(|&(w, h)| w > 0 && h > 0);
        if size.is_none() {
            tracing::warn!(%value, "invalid VICTORY_PRESENT_MAX (expected positive WIDTHxHEIGHT)");
        }
        size
    });
    limit.map_or((width, height), |limit| fit_output(width, height, limit))
}

const SOURCE: &str = r#"
cbuffer C : register(b0) {
    uint2 outSize; uint planes; uint unused;
    float4 source0; float4 destination0; float4 source1; float4 destination1;
};
Texture2D<float4> bottomPlane : register(t0);
Texture2D<float4> topPlane : register(t1);
RWTexture2D<float4> result : register(u0);
bool covers(float4 d, float2 at) { return all(at >= d.xy) && all(at < d.zw); }
// A plane at output position `at`: filtered between the four texels around
// the matching place of its source rectangle, never reaching outside it.
float4 sampled(Texture2D<float4> t, float4 s, float4 d, float2 at) {
    float2 p = s.xy + (at - d.xy) * ((s.zw - s.xy) / (d.zw - d.xy)) - 0.5;
    int2 a = int2(floor(p));
    float2 f = p - floor(p);
    int2 low = int2(s.xy), high = int2(s.zw) - 1;
    int2 q = clamp(a, low, high), r = clamp(a + 1, low, high);
    float4 above = lerp(t.Load(int3(q, 0)), t.Load(int3(r.x, q.y, 0)), f.x);
    float4 below = lerp(t.Load(int3(q.x, r.y, 0)), t.Load(int3(r, 0)), f.x);
    return lerp(above, below, f.y);
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= outSize)) return;
    float2 at = float2(id.xy) + 0.5;
    float3 color = 0;
    if (covers(destination0, at)) color = sampled(bottomPlane, source0, destination0, at).rgb;
    if (planes > 1 && covers(destination1, at)) {
        float4 o = sampled(topPlane, source1, destination1, at);
        color = o.rgb + color * (1.0 - o.a);
    }
    result[id.xy] = float4(saturate(color), 1.0);
}
"#;

/// Root constants: the output size, the plane count, a spare, then each
/// plane's source and destination rectangle.
const CONSTANTS: usize = 4 + PLANES * 8;

/// One plane to blend.
pub(crate) struct Layer<'a> {
    pub texture: &'a ID3D12Resource,
    /// The format it is viewed as.
    pub format: DXGI_FORMAT,
    /// Texels shown ([`source_rect`]).
    pub source: [u32; 4],
    /// Output pixels covered ([`destination_rect`]).
    pub destination: [f32; 4],
}

fn constants(out: (u32, u32), layers: &[Layer]) -> [u32; CONSTANTS] {
    let mut c = [0; CONSTANTS];
    (c[0], c[1], c[2]) = (out.0, out.1, layers.len().min(PLANES) as u32);
    for (i, layer) in layers.iter().take(PLANES).enumerate() {
        let at = 4 + i * 8;
        for k in 0..4 {
            c[at + k] = (layer.source[k] as f32).to_bits();
            c[at + 4 + k] = layer.destination[k].to_bits();
        }
    }
    c
}

/// The pass's pipeline and its shader-visible heap of three views
/// (bottom plane, top plane, result). Presents run one at a time, under the
/// presenter's lock, and each waits for its list, so one heap serves all.
pub(crate) struct Compositor {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u32,
}

impl Compositor {
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        use crate::compute::{Param, srv, uav};
        let ranges = [srv(0, 2), uav(0, 1)];
        let params = [
            Param::Table(&ranges),
            Param::Constants {
                register: 0,
                count: CONSTANTS as u32,
            },
        ];
        let (root, pso) = crate::compute::pipeline(SOURCE, s!("composite"), 0, &params)?;
        // SAFETY: plain object creation.
        unsafe {
            let heap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 3,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })?;
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Self {
                root,
                pso,
                heap,
                step,
            })
        }
    }

    /// Records the pass over `layers` (bottom first, one or two). They must
    /// be in a non-pixel shader resource state and the output-sized `result`
    /// (in `format`) in the unordered access state; they stay so.
    pub(crate) fn record(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        layers: &[Layer],
        result: &ID3D12Resource,
        format: DXGI_FORMAT,
    ) {
        let layers = &layers[..layers.len().min(PLANES)];
        let (Some(first), Some(last)) = (layers.first(), layers.last()) else {
            return;
        };
        // SAFETY: live resources and our heap of three views.
        unsafe {
            let at = self.heap.GetCPUDescriptorHandleForHeapStart();
            let slot = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: at.ptr + (i * self.step) as usize,
            };
            for (i, layer) in [first, last].into_iter().enumerate() {
                let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: layer.format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                device.CreateShaderResourceView(layer.texture, Some(&view), slot(i as u32));
            }
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            device.CreateUnorderedAccessView(result, None, Some(&view), slot(2));
            let out = result.GetDesc();
            let constants = constants((out.Width as u32, out.Height), layers);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootDescriptorTable(0, self.heap.GetGPUDescriptorHandleForHeapStart());
            list.SetComputeRoot32BitConstants(1, constants.len() as u32, constants.as_ptr().cast(), 0);
            list.Dispatch((out.Width as u32).div_ceil(8), out.Height.div_ceil(8), 1);
        }
    }
}

/// An output-sized texture the pass writes, in `format`.
pub(crate) fn result_texture(
    device: &ID3D12Device,
    width: u64,
    height: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: width,
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut texture,
        )?;
    }
    texture.ok_or_else(windows::core::Error::empty)
}

/// The format the pass writes and the swap chain shows for a picture whose
/// swap format is `format`: typed stores to BGRA are optional in D3D12, so
/// BGRA becomes RGBA (the shader reads and writes colors by name, so the
/// picture keeps its colors).
pub(crate) fn result_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    if format == DXGI_FORMAT_B8G8R8A8_UNORM {
        DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        format
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::transition;

    /// A buffer of `len` bytes in `heap`, in `state`.
    fn buffer(heap: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let device = &crate::host::host().unwrap().device;
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: len,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut buffer,
                )
                .unwrap();
        }
        buffer.unwrap()
    }

    /// A copy location for `texture`'s first subresource.
    fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        }
    }

    /// A copy location for 8-bit RGBA rows at a 256-byte pitch in `buffer`.
    fn rows(buffer: &ID3D12Resource, width: u32, height: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: (width * 4).next_multiple_of(256),
                    },
                },
            },
        }
    }

    /// An 8-bit RGBA texture of `width` x `height` holding `texels`, left
    /// in the non-pixel shader resource state; its upload buffer is kept.
    fn texture(
        width: u32,
        height: u32,
        texels: &[[u8; 4]],
        list: &ID3D12GraphicsCommandList,
        keep: &mut Vec<ID3D12Resource>,
    ) -> ID3D12Resource {
        let device = &crate::host::host().unwrap().device;
        let texture =
            result_texture(device, width.into(), height, DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let upload = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            u64::from((width * 4).next_multiple_of(256)) * u64::from(height),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a mapped upload buffer written in bounds; an open list and
        // copy locations naming live resources.
        unsafe {
            upload.Map(0, None, Some(&mut data)).unwrap();
            for y in 0..height {
                for x in 0..width {
                    let at = data.cast::<u8>().add((y * (width * 4).next_multiple_of(256) + x * 4) as usize);
                    std::ptr::copy_nonoverlapping(texels[(y * width + x) as usize].as_ptr(), at, 4);
                }
            }
            list.ResourceBarrier(&[transition(
                &texture,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyTextureRegion(
                &whole(&texture),
                0,
                0,
                0,
                &rows(&upload, width, height),
                None,
            );
            list.ResourceBarrier(&[transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        keep.push(upload);
        texture
    }

    #[test]
    fn the_presentation_cap_preserves_aspect_and_never_enlarges() {
        let cap = (1280, 720);
        assert_eq!(fit_output(1920, 1080, cap), cap);
        assert_eq!(fit_output(3840, 2160, cap), cap);
        assert_eq!(fit_output(1024, 768, cap), (960, 720));
        assert_eq!(fit_output(2560, 1080, cap), (1280, 540));
        assert_eq!(fit_output(640, 360, cap), (640, 360));
        assert_eq!(fit_output(1, 1440, cap), (1, 720));
    }

    #[test]
    fn plane_rectangles_are_clipped_or_taken_as_the_whole() {
        assert_eq!(source_rect(None, 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(source_rect(Some([0, 0, 1280, 720]), 1920, 1080), [0, 0, 1280, 720]);
        assert_eq!(source_rect(Some([-5, 8, 4000, 4000]), 1920, 1080), [0, 8, 1920, 1080]);
        // Empty, reversed or outside: the whole texture.
        for bad in [[0, 0, 0, 0], [10, 0, 5, 9], [2000, 0, 3000, 9]] {
            assert_eq!(source_rect(Some(bad), 1920, 1080), [0, 0, 1920, 1080], "{bad:?}");
        }
        assert_eq!(destination_rect(None, 3840, 2160), [0.0, 0.0, 3840.0, 2160.0]);
        assert_eq!(destination_rect(Some([0.0, 0.0, 1.0, 1.0]), 3840, 2160), [0.0, 0.0, 3840.0, 2160.0]);
        assert_eq!(destination_rect(Some([0.25, 0.5, 0.75, 1.0]), 400, 200), [100.0, 100.0, 300.0, 200.0]);
        for bad in [[0.0; 4], [0.5, 0.0, 0.25, 1.0], [0.0, 0.0, 1920.0, 1080.0], [f32::NAN, 0.0, 1.0, 1.0]] {
            assert_eq!(destination_rect(Some(bad), 40, 20), [0.0, 0.0, 40.0, 20.0], "{bad:?}");
        }
    }

    /// A whole `width` x `height` RGBA8 texture on a whole output.
    fn layer<'a>(texture: &'a ID3D12Resource, size: (u32, u32), out: (u32, u32)) -> Layer<'a> {
        Layer {
            texture,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            source: source_rect(None, size.0, size.1),
            destination: destination_rect(None, out.0, out.1),
        }
    }

    /// Runs the pass over `layers` into a `w` x `h` result and reads it back.
    fn composed(compositor: &Compositor, list: crate::host::HostList, layers: &[Layer], w: u32, h: u32) -> Vec<[u8; 4]> {
        let host = crate::host::host().unwrap();
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let result = result_texture(&host.device, w.into(), h, format).unwrap();
        compositor.record(&host.device, &list.list, layers, &result, format);
        let stride = (w * 4).next_multiple_of(256);
        let back = buffer(D3D12_HEAP_TYPE_READBACK, u64::from(stride) * u64::from(h), D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: live resources and a destination covering the full output.
        unsafe {
            list.list.ResourceBarrier(&[transition(&result, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyTextureRegion(&rows(&back, w, h), 0, 0, 0, &whole(&result), None);
        }
        list.close();
        host.execute(&[&list]);
        let mut data = std::ptr::null_mut();
        // SAFETY: the copy finished and the buffer stays mapped through the reads.
        unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
        let out = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            // SAFETY: x and y are inside the mapped output footprint.
            .map(|(x, y)| unsafe { *data.cast::<[u8; 4]>().add((y * stride / 4 + x) as usize) })
            .collect();
        // SAFETY: this buffer is ours and finished.
        unsafe { back.Unmap(0, None) };
        out
    }

    fn close(actual: [u8; 4], expected: [u8; 4]) -> bool {
        actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 1)
    }

    /// Series S's shape at 1/240th: a world plane (its alpha clear, which a
    /// bottom plane's does not matter) under an interface plane twice its
    /// size: clear, opaque, and premultiplied half-transparent texels.
    #[test]
    fn the_interface_is_blended_over_the_world_with_premultiplied_alpha() {
        let Some(host) = crate::host::host() else { return };
        let compositor = Compositor::new(&host.device).expect("the pass compiles");
        let list = host.new_list().unwrap();
        let mut keep = Vec::new();
        let world = texture(8, 4, &[[200, 100, 40, 0]; 32], &list.list, &mut keep);
        // 16x8, in 2x2 blocks (one world pixel each): opaque green, half
        // white premultiplied, additive blue (no alpha), else clear.
        let ui: Vec<[u8; 4]> = (0..8 * 16)
            .map(|n| match (n % 16 / 2, n / 16 / 2) {
                (0, 0) => [0, 255, 0, 255],
                (1, 0) => [128, 128, 128, 128],
                (2, 0) => [0, 0, 100, 0],
                _ => [0, 0, 0, 0],
            })
            .collect();
        let ui = texture(16, 8, &ui, &list.list, &mut keep);
        // Output at the interface's size, as presented.
        let out = composed(&compositor, list, &[layer(&world, (8, 4), (16, 8)), layer(&ui, (16, 8), (16, 8))], 16, 8);
        let at = |x: usize, y: usize| out[y * 16 + x];
        assert!(close(at(0, 0), [0, 255, 0, 255]) && close(at(1, 1), [0, 255, 0, 255]), "opaque {:?}", at(0, 0));
        // 128 + (1 - 128/255) of the world.
        assert!(close(at(2, 0), [228, 178, 148, 255]), "premultiplied half {:?}", at(2, 0));
        assert!(close(at(4, 1), [200, 100, 140, 255]), "additive {:?}", at(4, 1));
        for (x, y) in [(6, 0), (0, 2), (15, 7)] {
            assert!(close(at(x, y), [200, 100, 40, 255]), "world shows at ({x}, {y}): {:?}", at(x, y));
        }
    }

    /// During boot nothing has drawn the world plane: the interface shows
    /// as it is where opaque, over black where not.
    #[test]
    fn an_empty_world_plane_leaves_the_interface() {
        let Some(host) = crate::host::host() else { return };
        let compositor = Compositor::new(&host.device).unwrap();
        let list = host.new_list().unwrap();
        let mut keep = Vec::new();
        let world = texture(2, 2, &[[0; 4]; 4], &list.list, &mut keep);
        let mut ui = [[30, 31, 45, 255]; 16];
        ui[15] = [0; 4];
        let ui = texture(4, 4, &ui, &list.list, &mut keep);
        let out = composed(&compositor, list, &[layer(&world, (2, 2), (4, 4)), layer(&ui, (4, 4), (4, 4))], 4, 4);
        assert_eq!(out[0], [30, 31, 45, 255]);
        assert_eq!(out[15], [0, 0, 0, 255]);
    }

    /// Each plane reads only its source rectangle and covers only its
    /// destination: the world's red left half over the whole screen, a blue
    /// interface in the bottom-right quarter, black where no plane is.
    #[test]
    fn each_plane_keeps_to_its_rectangles() {
        let Some(host) = crate::host::host() else { return };
        let compositor = Compositor::new(&host.device).unwrap();
        let list = host.new_list().unwrap();
        let mut keep = Vec::new();
        let half: Vec<[u8; 4]> = (0..64).map(|n| if n % 8 < 4 { [255, 0, 0, 255] } else { [0, 255, 0, 255] }).collect();
        let world = texture(8, 8, &half, &list.list, &mut keep);
        let ui = texture(4, 4, &[[0, 0, 255, 255]; 16], &list.list, &mut keep);
        let mut bottom = layer(&world, (8, 8), (8, 8));
        bottom.source = source_rect(Some([0, 0, 4, 8]), 8, 8);
        bottom.destination = destination_rect(Some([0.0, 0.0, 1.0, 0.75]), 8, 8);
        let mut top = layer(&ui, (4, 4), (8, 8));
        top.destination = destination_rect(Some([0.5, 0.5, 1.0, 1.0]), 8, 8);
        let out = composed(&compositor, list, &[bottom, top], 8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let expected = if x >= 4 && y >= 4 {
                    [0, 0, 255, 255]
                } else if y < 6 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 0, 255]
                };
                assert_eq!(out[y * 8 + x], expected, "pixel {x},{y}");
            }
        }
    }

    #[test]
    fn the_720p_output_samples_the_whole_picture_and_overlay() {
        let Some(host) = crate::host::host() else { return };
        let compositor = Compositor::new(&host.device).unwrap();
        let (w, h) = fit_output(1920, 1080, (1280, 720));
        // Ramps, which bilinear filtering reproduces: the colour at texel
        // position p is p/8 (picture) or p/16 (overlay, twice the size).
        let picture_pixel = |x: u32, y: u32| [(x / 8) as u8, (y / 8) as u8, 37, 77];
        let upload = host.new_list().unwrap();
        let mut keep = Vec::new();
        let picture = texture(1920, 1080, &(0..1920 * 1080).map(|n| picture_pixel(n % 1920, n / 1920)).collect::<Vec<_>>(), &upload.list, &mut keep);
        // Opaque in the left half, clear in the right.
        let overlay_pixel = |x: u32, y: u32| if x < 1920 { [21, (x / 16) as u8, (y / 16) as u8, 255] } else { [0; 4] };
        let overlay = texture(3840, 2160, &(0..3840 * 2160).map(|n| overlay_pixel(n % 3840, n / 3840)).collect::<Vec<_>>(), &upload.list, &mut keep);
        upload.close();
        host.execute(&[&upload]);
        for blend in [false, true] {
            let mut layers = vec![layer(&picture, (1920, 1080), (w, h))];
            if blend {
                layers.push(layer(&overlay, (3840, 2160), (w, h)));
            }
            let out = composed(&compositor, host.new_list().unwrap(), &layers, w, h);
            for y in 0..h {
                for x in 0..w {
                    let (sx, sy) = ((2 * x + 1) * 1920 / (2 * w), (2 * y + 1) * 1080 / (2 * h));
                    let mut expected = picture_pixel(sx, sy);
                    expected[3] = 255;
                    if blend && x < w / 2 {
                        expected = overlay_pixel(sx * 2, sy * 2);
                    }
                    let actual = out[(y * w + x) as usize];
                    assert!(close(actual, expected), "pixel {x},{y}, overlay {blend}: {actual:?} not {expected:?}");
                }
            }
        }
    }
}
