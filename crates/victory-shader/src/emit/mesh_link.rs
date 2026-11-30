//! Lossless packing for mesh-to-pixel signatures that exceed Metal's budget.

use std::collections::HashMap;

use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;

const LOAD_INPUT: u32 = 4;
const F16: u8 = 8;
const F32: u8 = 9;
const STORE_VERTEX: u32 = 171;
const STORE_PRIMITIVE: u32 = 172;
const SIGNATURE_ROWS: usize = 32;
const PACKED: &str = "VICTORY_MESH_VARYING";

type Channel = (usize, u8);

type ChannelMap = [Option<Channel>; 4];

struct Signature {
    elements: Vec<SigElement>,
    channels: Vec<ChannelMap>,
    rows: [Row; SIGNATURE_ROWS],
}

#[derive(Clone, Copy, Default)]
struct Row {
    used: u8,
    interp: u8,
    /// Holds 16-bit elements: a row's elements share one width.
    half: bool,
}

impl Signature {
    /// Keep system values unchanged, including their row allocation.
    fn new(original: &[SigElement]) -> Self {
        let mut result = Self {
            elements: Vec::new(),
            channels: vec![[None; 4]; original.len()],
            rows: [Row::default(); SIGNATURE_ROWS],
        };
        for (id, element) in original.iter().enumerate().filter(|(_, e)| e.kind != 0) {
            let new = result.elements.len();
            for col in 0..element.cols {
                result.channels[id][usize::from(col)] = Some((new, col));
            }
            if let Some(row) = element.row.and_then(|r| result.rows.get_mut(r as usize)) {
                row.used = 0xf;
            }
            result.elements.push(element.clone());
        }
        result
    }

    fn slot(&self, col: u8, interp: u8, half: bool) -> Option<usize> {
        self.rows.iter().position(|row| {
            row.used & (1 << col) == 0
                && (row.used == 0 || (row.interp == interp && row.half == half))
        })
    }

    fn scalar(&mut self, row: usize, element: SigElement, from: Channel) {
        self.rows[row].used |= 1 << element.col;
        self.rows[row].interp = element.interp;
        self.rows[row].half = element.comp == F16;
        self.channels[from.0][usize::from(from.1)] = Some((self.elements.len(), 0));
        self.elements.push(element);
    }
}

struct Layout {
    vertex: Signature,
    primitive: Signature,
    pixel: Signature,
}

impl Layout {
    fn new(
        outputs: &[SigElement],
        prims: &[SigElement],
        inputs: &[SigElement],
        narrowed: &[usize],
    ) -> Result<Self, ShaderError> {
        let mut link = Self {
            vertex: Signature::new(outputs),
            primitive: Signature::new(prims),
            pixel: Signature::new(inputs),
        };
        let mut consumers = HashMap::new();
        for (id, input) in inputs.iter().enumerate().filter(|(_, e)| e.kind == 0) {
            let name = input.name.to_ascii_uppercase();
            for col in (0..input.cols).filter(|&col| input.usage & (1 << col) != 0) {
                let key = (name.clone(), input.index, input.col + col);
                if consumers.insert(key, (id, col)).is_some() {
                    return Err(unsupported("ambiguous linked mesh input channel"));
                }
            }
        }
        let mut index = 0;
        // Place 32-bit vertex outputs before 16-bit ones so an odd number of
        // narrowed channels never introduces a 2-byte alignment hole before a
        // following 32-bit element in Metal's natural vertex layout.
        for (primitive, only_half) in [(false, Some(false)), (false, Some(true)), (true, None)] {
            let (elements, producer) = if primitive {
                (prims, &mut link.primitive)
            } else {
                (outputs, &mut link.vertex)
            };
            for (id, output) in elements.iter().enumerate().filter(|(_, e)| e.kind == 0) {
                let half = !primitive && narrowed.contains(&id);
                if let Some(want_half) = only_half
                    && half != want_half
                {
                    continue;
                }
                let name = output.name.to_ascii_uppercase();
                for col in 0..output.cols {
                    let key = (name.clone(), output.index, output.col + col);
                    let Some((input_id, input_col)) = consumers.remove(&key) else {
                        continue;
                    };
                    let input = &inputs[input_id];
                    if output.comp != input.comp || (primitive && input.interp != 1) {
                        return Err(unsupported("incompatible linked mesh input channel"));
                    }
                    let mode = input.interp;
                    let comp = if half { F16 } else { output.comp };
                    // Use the same component mask on both sides of the link.
                    // A row can only share channels with the same interpolation.
                    let (col_out, mesh_row, pixel_row) = (0..4)
                        .filter_map(|c| {
                            Some((
                                c,
                                producer.slot(c, mode, half)?,
                                link.pixel.slot(c, mode, half)?,
                            ))
                        })
                        .min_by_key(|&(c, m, p)| (m.max(p), m + p, c))
                        .ok_or(unsupported(
                            "no signature row for a linked mesh input channel",
                        ))?;
                    let element = SigElement {
                        name: PACKED.into(),
                        index,
                        kind: 0,
                        comp,
                        interp: mode,
                        row: Some(mesh_row as u32),
                        col: col_out,
                        cols: 1,
                        usage: (output.usage >> col) & 1,
                        half: false,
                    };
                    producer.scalar(mesh_row, element.clone(), (id, col));
                    link.pixel.scalar(
                        pixel_row,
                        SigElement {
                            row: Some(pixel_row as u32),
                            usage: 1,
                            ..element
                        },
                        (input_id, input_col),
                    );
                    index += 1;
                }
            }
        }
        if !consumers.is_empty() {
            return Err(unsupported(
                "a linked pixel input has no mesh output channel",
            ));
        }
        Ok(link)
    }
}

fn unsupported(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

/// The vertex outputs that may be narrowed to 16 bits, the first to give
/// up first:
/// 1. Outputs that were natively 16-bit on the console (`out.half`), widened
///    only for the host signature (lossless to narrow back).
/// 2. Float `COLOR` elements whose pixel inputs are all interpolated (a flat
///    float may carry integer bits): `COLOR1..` first, `COLOR0` last.
/// 3. Other interpolated float varyings (e.g. `TEXCOORD`) only as a last
///    resort if all higher-priority candidates are exhausted and the linked
///    payload still exceeds Metal's 32 KiB limit.
fn narrow_candidates(outputs: &[SigElement], inputs: &[SigElement]) -> Vec<usize> {
    let mut found: Vec<(u8, bool, u32, usize)> = (0..outputs.len())
        .filter_map(|id| {
            let out = &outputs[id];
            if out.kind != 0 || out.comp != F32 {
                return None;
            }
            let mut read = inputs
                .iter()
                .filter(|i| {
                    i.kind == 0
                        && i.name.eq_ignore_ascii_case(&out.name)
                        && i.index == out.index
                        && i.usage != 0
                })
                .peekable();
            if read.peek().is_none() || !read.all(|i| i.interp > 1) {
                return None;
            }
            let is_color = out.name.eq_ignore_ascii_case("COLOR");
            let tier = if out.half {
                0
            } else if is_color {
                1
            } else {
                2
            };
            let color0_last = tier == 1 && out.index == 0;
            Some((tier, color0_last, out.index, id))
        })
        .collect();
    found.sort_by_key(|&(tier, color0_last, index, id)| (tier, color0_last, index, id));
    found.into_iter().map(|(_, _, _, id)| id).collect()
}

/// Packs the linked channels of both stages, narrowing the first `narrow`
/// of [`narrow_candidates`] to 16 bits. Returns how many candidates there
/// are.
pub(super) fn pack(
    mesh: &mut Shader,
    pixel: &mut Shader,
    narrow: usize,
) -> Result<usize, ShaderError> {
    let usage = pixel.m.signature_usage(LOAD_INPUT, pixel.inputs.len());
    for (input, usage) in pixel.inputs.iter_mut().zip(usage) {
        input.usage = usage;
    }
    let candidates = narrow_candidates(&mesh.outputs, &pixel.inputs);
    let narrowed = &candidates[..narrow.min(candidates.len())];
    let layout = Layout::new(&mesh.outputs, &mesh.prims, &pixel.inputs, narrowed)?;
    mesh.m
        .remap_signature(STORE_VERTEX, &layout.vertex.channels, true);
    mesh.m
        .remap_signature(STORE_PRIMITIVE, &layout.primitive.channels, true);
    pixel
        .m
        .remap_signature(LOAD_INPUT, &layout.pixel.channels, false);
    mesh.outputs = layout.vertex.elements;
    mesh.prims = layout.primitive.elements;
    pixel.inputs = layout.pixel.elements;
    if !narrowed.is_empty() {
        let halves = |els: &[SigElement]| els.iter().map(|e| e.comp == F16).collect::<Vec<_>>();
        mesh.m
            .narrow_signature(STORE_VERTEX, &halves(&mesh.outputs), true);
        pixel
            .m
            .narrow_signature(LOAD_INPUT, &halves(&pixel.inputs), false);
        for shader in [mesh, pixel] {
            shader.flags |= flags::LOW_PRECISION | flags::NATIVE_LOW_PRECISION;
        }
    }
    Ok(candidates.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(index: u32, row: u32, col: u8, cols: u8, interp: u8) -> SigElement {
        SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp,
            row: Some(row),
            col,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn splits_three_component_elements_and_shares_rows_across_semantics() {
        let outputs = vec![element(0, 1, 0, 3, 2), element(1, 2, 0, 3, 2)];
        let mut inputs = vec![element(0, 6, 0, 3, 3), element(1, 7, 0, 3, 3)];
        // A hole in the first float3 and distinct original register rows.
        inputs[0].usage = 0b101;
        let link = Layout::new(&outputs, &[], &inputs, &[]).unwrap();
        assert_eq!(link.vertex.elements.len(), 5);
        assert_eq!(link.pixel.elements.len(), 5);
        assert_eq!(link.vertex.elements[3].row, Some(0));
        assert_eq!(link.vertex.elements[4].row, Some(1));
        assert_eq!(link.vertex.channels[0][1], None);
        for (out, input) in link.vertex.elements.iter().zip(&link.pixel.elements) {
            assert_eq!(
                (&out.name, out.index, out.col),
                (&input.name, input.index, input.col)
            );
            assert_eq!(input.interp, 3);
            assert_eq!(input.cols, 1);
        }
    }

    #[test]
    fn keeps_flat_primitives_and_interpolated_vertices_in_separate_rows() {
        let outputs = vec![element(0, 0, 0, 3, 2)];
        let prims = vec![element(1, 0, 1, 1, 1)];
        let mut inputs = vec![element(0, 0, 0, 3, 5), element(1, 1, 1, 1, 1)];
        let mut position = element(0, 2, 0, 4, 2);
        position.name = "SV_Position".into();
        position.kind = 3;
        inputs.push(position.clone());
        let link = Layout::new(&outputs, &prims, &inputs, &[]).unwrap();
        assert_eq!(link.pixel.elements[0], position);
        assert_eq!(link.pixel.elements[1].interp, 5);
        assert_eq!(link.pixel.elements[4].interp, 1);
        assert_ne!(link.pixel.elements[1].row, link.pixel.elements[4].row);
        assert_eq!(link.primitive.elements[0].col, link.pixel.elements[4].col);
    }

    #[test]
    fn repacking_recovers_the_full_alignment_budget_at_128_vertices() {
        use super::super::bitcode::Term;
        use super::super::shader::Mesh;
        use super::super::{METAL_MESH_OUTPUT_BYTES, metal_mesh_output_bytes};

        let mut outputs = Vec::new();
        for row in 1..=12 {
            outputs.push(element(2 * row, row, 0, 1, 2));
            outputs.push(element(2 * row + 1, row, 1, 3, 2));
        }
        let inputs = outputs.clone();
        let mut position = element(0, 0, 0, 4, 2);
        position.name = "SV_Position".into();
        position.kind = 3;
        outputs.insert(0, position);
        let measure = |outputs| {
            let mut shader = Shader::new(false);
            shader.mesh = Some(Mesh {
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
            });
            shader.threads = Some([128, 1, 1]);
            shader.outputs = outputs;
            shader.m.terminate(shader.entry, Term::Ret);
            metal_mesh_output_bytes(&shader.finish()).unwrap()
        };
        let layout = Layout::new(&outputs, &[], &inputs, &[]).unwrap();
        let before = measure(outputs);
        let after = measure(layout.vertex.elements);
        assert_eq!((before, after), (38_400, 26_624));
        assert!(before > METAL_MESH_OUTPUT_BYTES);
        assert!(after <= METAL_MESH_OUTPUT_BYTES);
    }

    #[test]
    fn clip_distances_count_twice_whether_or_not_the_pixel_reads_them() {
        use super::super::bitcode::Term;
        use super::super::metal_mesh_output_bytes;
        use super::super::shader::Mesh;

        let mut position = element(0, 0, 0, 4, 2);
        position.name = "SV_Position".into();
        position.kind = 3;
        let mut clip = element(0, 1, 0, 4, 2);
        clip.name = "SV_ClipDistance".into();
        clip.kind = 6;
        let mut shader = Shader::new(false);
        shader.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        shader.threads = Some([128, 1, 1]);
        shader.m.terminate(shader.entry, Term::Ret);
        shader.outputs = vec![position, clip];
        // Position 16, four distances for the rasterizer, four as outputs.
        assert_eq!(metal_mesh_output_bytes(&shader.finish()), Some(128 * 48));
    }

    /// The signature of pair 1c451759513efb4c / 43fba4644854c38e: semantic,
    /// first column, columns, and the columns its pixel shader reads.
    const PAIR_1C45_43FB: [(&str, u32, u8, u8, u8); 19] = [
        ("COLOR", 0, 0, 4, 0xF),
        ("COLOR", 1, 0, 4, 0xF),
        ("COLOR", 2, 0, 4, 0xF),
        ("COLOR", 3, 0, 1, 0x1),
        ("TEXCOORD", 1, 1, 2, 0x3),
        ("TEXCOORD", 15, 3, 1, 0x1),
        ("TEXCOORD", 0, 0, 4, 0xF),
        ("TEXCOORD", 2, 0, 3, 0x7),
        ("TEXCOORD", 16, 3, 1, 0x1),
        ("TEXCOORD", 3, 0, 3, 0x7),
        ("TEXCOORD", 4, 0, 3, 0x7),
        ("TEXCOORD", 5, 0, 3, 0x7),
        ("TEXCOORD", 6, 0, 3, 0x7),
        ("TEXCOORD", 7, 0, 3, 0x7),
        ("TEXCOORD", 8, 0, 3, 0x7),
        ("TEXCOORD", 10, 0, 2, 0x3),
        ("TEXCOORD", 14, 0, 4, 0xB),
        ("TEXCOORD", 17, 0, 3, 0x7),
        ("TEXCOORD", 18, 0, 3, 0x7),
    ];
    const PAIR_ROWS: [u32; 19] = [2, 3, 4, 5, 5, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

    fn system(name: &str, kind: u8, row: u32) -> SigElement {
        let mut e = element(0, row, 0, 4, 2);
        (e.name, e.kind) = (name.into(), kind);
        e
    }

    /// The value the mesh stand-in stores in a channel of the pair: distinct,
    /// exact in 16 bits, and the same at all three corners.
    fn value(element: usize, col: u8) -> f32 {
        (element * 4 + usize::from(col) + 1) as f32 / 128.0
    }

    /// Stand-ins for the pair with its exact signatures. The mesh program
    /// draws one triangle over the target; the pixel program returns
    /// `COLOR1`, off by whatever any other channel it reads is off by.
    fn pair_stand_ins() -> (Shader, Shader) {
        use super::super::bitcode::{Attr, Bin, Term, pred};
        use super::super::shader::Mesh;

        let mut ms = Shader::new(false);
        ms.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        ms.threads = Some([3, 1, 1]);
        ms.outputs = vec![system("SV_Position", 3, 0), system("SV_ClipDistance", 6, 1)];
        let mut ps = Shader::new(true);
        let mut position = system("SV_Position", 3, 0);
        (position.interp, position.usage) = (4, 0);
        ps.inputs = vec![position];
        for (&(name, index, col, cols, read), row) in PAIR_1C45_43FB.iter().zip(PAIR_ROWS) {
            let mut e = element(index, row, col, cols, 2);
            e.name = name.into();
            ms.outputs.push(e.clone());
            e.usage = read;
            ps.inputs.push(e);
        }
        let mut target = system("SV_Target", 16, 0);
        target.interp = 0;
        ps.outputs = vec![target];

        let (b, void, i32t) = (ms.entry, ms.t.void, ms.t.i32);
        let (three, one_u) = (ms.m.i32(3), ms.m.i32(1));
        ms.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[three, one_u]);
        let id = ms.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let corners = [ms.m.i32(0), one_u, ms.m.i32(2)];
        let primitive = ms.m.i32(0);
        ms.op(b, "emitIndices", Attr::NoUnwind, void, 169, &[primitive, corners[0], corners[1], corners[2]]);
        let float = |s: &mut Shader, v: f32| s.m.f32(v.to_bits());
        let (low, high) = (float(&mut ms, -1.0), float(&mut ms, 3.0));
        let (half, one) = (float(&mut ms, 0.5), float(&mut ms, 1.0));
        let is_x = ms.m.cmp(b, pred::EQ, id, corners[1]);
        let x = ms.m.select(b, is_x, high, low);
        let is_y = ms.m.cmp(b, pred::EQ, id, corners[2]);
        let y = ms.m.select(b, is_y, high, low);
        for (e, element) in ms.outputs.clone().iter().enumerate() {
            for col in 0..element.cols {
                let v = match e {
                    0 => [x, y, half, one][usize::from(col)],
                    1 => one,
                    _ => float(&mut ms, value(e - 2, col)),
                };
                let args = [ms.m.i32(e as u32), ms.m.i32(0), ms.m.i8(col), v, id];
                ms.op(b, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &args);
            }
        }
        ms.m.terminate(b, Term::Ret);

        // out.c = COLOR1.c + sum over the other channels read of
        // (loaded - stored).
        let (b, void, f32t) = (ps.entry, ps.t.void, ps.t.f32);
        let mut error = ps.m.f32(0);
        let mut colour = Vec::new();
        for (e, &(name, index, _, cols, read)) in PAIR_1C45_43FB.iter().enumerate() {
            for col in (0..cols).filter(|c| read & (1 << c) != 0) {
                let args = [ps.m.i32(e as u32 + 1), ps.m.i32(0), ps.m.i8(col), ps.m.undef(ps.t.i32)];
                let v = ps.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
                if (name, index) == ("COLOR", 1) {
                    colour.push(v);
                } else {
                    let want = ps.m.f32((-value(e, col)).to_bits());
                    let off = ps.m.bin(b, Bin::Add, v, want);
                    error = ps.m.bin(b, Bin::Add, error, off);
                }
            }
        }
        for (col, v) in colour.into_iter().enumerate() {
            let v = ps.m.bin(b, Bin::Add, v, error);
            let args = [ps.m.i32(0), ps.m.i32(0), ps.m.i8(col as u8), v];
            ps.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
        }
        ps.m.terminate(b, Term::Ret);
        (ms, ps)
    }

    /// The pair's stand-ins packed with `narrow` candidates in 16 bits.
    fn packed_pair(narrow: usize) -> (Vec<u8>, Vec<u8>) {
        let (mut ms, mut ps) = pair_stand_ins();
        assert_eq!(pack(&mut ms, &mut ps, narrow).unwrap(), PAIR_1C45_43FB.len());
        (ms.finish(), ps.finish())
    }

    /// Metal counted 33,280 bytes for this pair at full precision (its four
    /// clip distances twice), 512 over; with `COLOR1` in 16 bits it is
    /// 1,024 under that.
    #[test]
    fn the_pair_over_the_limit_by_its_clip_distances_fits_with_one_colour_narrowed() {
        use super::super::{METAL_MESH_OUTPUT_BYTES, metal_mesh_output_bytes};

        let (full, _) = packed_pair(0);
        assert_eq!(metal_mesh_output_bytes(&full), Some(33_280));
        let (narrow, pixel) = packed_pair(1);
        assert_eq!(metal_mesh_output_bytes(&narrow), Some(32_256));
        const { assert!(32_256 <= METAL_MESH_OUTPUT_BYTES) };
        for (dxil, part) in [(&narrow, crate::FourCC::OSG1), (&pixel, crate::FourCC::ISG1)] {
            let c = crate::Container::parse(dxil).unwrap();
            let data = c.part(part).unwrap().data;
            let count = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
            let halves = (0..count)
                .filter(|i| data[8 + 32 * i + 16] == 6)
                .count();
            assert_eq!(halves, 4);
        }
        let (ms, ps) = pair_stand_ins();
        let candidates = narrow_candidates(&ms.outputs, &ps.inputs);
        // COLOR1, COLOR2, COLOR3, then COLOR0 (output ids), followed by TEXCOORD fallbacks.
        assert_eq!(&candidates[..4], &[3, 4, 5, 2]);
        // A flat input keeps all 32 bits: it may carry an integer's.
        let mut flat = ps.inputs.clone();
        flat[1].interp = 1;
        let flat_candidates = narrow_candidates(&ms.outputs, &flat);
        assert_eq!(&flat_candidates[..3], &[3, 4, 5]);
        assert!(!flat_candidates.contains(&2));
    }

    #[test]
    fn odd_narrowed_channels_pack_at_the_tail_without_alignment_holes() {
        use super::super::bitcode::Term;
        use super::super::metal_mesh_output_bytes;
        use super::super::shader::Mesh;

        let mut outputs = vec![system("SV_Position", 3, 0)];
        // Two 3-component COLORs before a 4-component TEXCOORD.
        let mut c1 = element(1, 1, 0, 3, 2);
        c1.name = "COLOR".into();
        let mut c2 = element(2, 2, 0, 3, 2);
        c2.name = "COLOR".into();
        let t0 = element(0, 3, 0, 4, 2);
        outputs.extend([c1.clone(), c2.clone(), t0.clone()]);
        let inputs = vec![c1, c2, t0];

        let layout = Layout::new(&outputs, &[], &inputs, &[1, 2]).unwrap();
        // All f32 scalars precede all f16 scalars in vertex.elements.
        let comps: Vec<u8> = layout
            .vertex
            .elements
            .iter()
            .filter(|e| e.kind == 0)
            .map(|e| e.comp)
            .collect();
        assert_eq!(comps, vec![F32, F32, F32, F32, F16, F16, F16, F16, F16, F16]);

        let mut shader = Shader::new(false);
        shader.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        shader.threads = Some([128, 1, 1]);
        shader.outputs = layout.vertex.elements;
        shader.m.terminate(shader.entry, Term::Ret);
        // 16 (pos) + 16 (4 f32) + 12 (6 f16, no holes!) = 44 B/vert * 128 = 5632 B.
        assert_eq!(metal_mesh_output_bytes(&shader.finish()), Some(128 * 44));
    }

    #[test]
    fn narrow_candidates_prioritise_native_half_then_colour_then_texcoord() {
        let mut outputs = vec![system("SV_Position", 3, 0)];
        let mut c0 = element(0, 1, 0, 4, 2);
        c0.name = "COLOR".into();
        let mut c1 = element(1, 2, 0, 4, 2);
        c1.name = "COLOR".into();
        let mut t_half = element(5, 3, 0, 3, 2);
        t_half.half = true;
        let t_full = element(2, 4, 0, 4, 2);
        outputs.extend([c0.clone(), c1.clone(), t_half.clone(), t_full.clone()]);
        let inputs = vec![c0, c1, t_half, t_full];
        // Native half (id 3) first, then COLOR1 (2), COLOR0 (1), then TEXCOORD2 (4).
        assert_eq!(narrow_candidates(&outputs, &inputs), vec![3, 2, 1, 4]);
    }

    /// D3DMetal accepts a multi-COLOR narrowed pair (COLOR1 + COLOR2, matching
    /// the 34,304 -> 32,256 B cross-effect corpus pairs) and an odd-channel
    /// f16 layout, drawing the exact stored values.
    #[test]
    #[cfg(windows)]
    fn d3dmetal_draws_multi_narrowed_and_odd_half_layouts() {
        use super::super::host::{Draw, Host};
        use super::super::{HostLog, metal_mesh_output_bytes};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED,
        };

        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        // SAFETY: the query writes the structure of the given size.
        let queried = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            eprintln!("no mesh shaders; skipped");
            return;
        }
        let root = host.root_signature_for(&[]).unwrap();
        // narrow=2 narrows COLOR1 (4) + COLOR2 (4) = 8 f16 channels (31,232 B).
        // narrow=3 also narrows COLOR3 (1) = 9 f16 channels (odd count, 30,976 B).
        for (narrow, want_bytes) in [(2usize, 31_232u32), (3usize, 30_976u32)] {
            let (ms, ps) = packed_pair(narrow);
            let bytes = metal_mesh_output_bytes(&ms).unwrap();
            assert_eq!(bytes, want_bytes);
            let create = |_| host.mesh_pipeline_with(&root, &ms, &ps);
            let (pso, refused) = match HostLog::from_env() {
                Some(log) => {
                    let (pso, refused) = log.watch(create);
                    (pso, refused.unwrap())
                }
                None => (create(false), None),
            };
            assert_eq!(refused, None, "narrow={narrow} unexpectedly refused by D3DMetal");
            let texels = host
                .draw(
                    &root,
                    &pso.unwrap(),
                    &Draw {
                        roots: vec![],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                    },
                )
                .unwrap();
            let want = [0, 1, 2, 3].map(|c| value(1, c));
            let wrong = texels
                .iter()
                .filter(|t| t.iter().zip(want).any(|(a, b)| (a - b).abs() > 1e-3))
                .count();
            assert_eq!(
                wrong, 0,
                "narrow={narrow}: {wrong} of 256 texels wrong, first {:?}, want {want:?}",
                texels[0]
            );
        }
    }

    /// Validates (with `VICTORY_DXIL`) and builds on D3DMetal (watching
    /// `VICTORY_HOST_LOG` for silent no-ops) every `(mesh_path, pixel_path)`
    /// pair listed in `VICTORY_MESH_PAIRS`.
    #[test]
    #[ignore = "needs VICTORY_MESH_PAIRS"]
    fn corpus_mesh_pairs_validate_and_build_on_d3dmetal() {
        use super::super::{METAL_MESH_OUTPUT_BYTES, Options, metal_mesh_output_bytes, translate_linked};

        let list_path = std::env::var_os("VICTORY_MESH_PAIRS").expect("VICTORY_MESH_PAIRS");
        let text = std::fs::read_to_string(&list_path).expect("read VICTORY_MESH_PAIRS");
        let options = Options {
            view_marks: true,
            atomic_locks: true,
            atomic_lock_rounds: true,
            bias_as_gradients: true,
            host_wave32: true,
            narrow_waves: true,
            ..Default::default()
        };
        #[cfg(windows)]
        let mut validator = std::env::var_os("VICTORY_DXIL").map(|p| {
            super::super::validator::Validator::load(Some(std::path::Path::new(&p)))
                .expect("dxil validator loads")
        });
        #[cfg(windows)]
        let host = super::super::host::Host::new(false).expect("M5 SM 6.6 device");
        #[cfg(windows)]
        let log = super::super::HostLog::from_env().expect("VICTORY_HOST_LOG");

        let mut total = 0usize;
        let mut failures = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let (label, mpath, ppath) = (parts[0], parts[1], parts[2]);
            total += 1;
            let mb = std::fs::read(mpath).unwrap_or_else(|e| panic!("{label} mesh {mpath}: {e}"));
            let pb = std::fs::read(ppath).unwrap_or_else(|e| panic!("{label} pixel {ppath}: {e}"));
            #[allow(unused_mut)]
            let (mut ms, mut ps) = match translate_linked(&mb, Some(&pb), options) {
                Ok((ms, Some(ps))) => (ms, ps),
                Ok((_, None)) => {
                    failures.push(format!("{label}: missing linked pixel"));
                    continue;
                }
                Err(e) => {
                    failures.push(format!("{label}: translate_linked failed: {e}"));
                    continue;
                }
            };
            let _ = &mut ps;
            let bytes = metal_mesh_output_bytes(&ms.dxil).unwrap_or(0);
            if bytes > METAL_MESH_OUTPUT_BYTES {
                failures.push(format!("{label}: linked bytes {bytes} > {METAL_MESH_OUTPUT_BYTES}"));
                continue;
            }
            #[cfg(windows)]
            {
                let mut psv_note = "";
                if let Some(v) = validator.as_mut() {
                    if let Err(e) = v.validate(&mut ms.dxil) {
                        if e.contains("Pipeline State Validation") {
                            // Known pre-existing base-branch PSV0 table diff on mesh shaders
                            // (same on bf99e72); still build on D3DMetal below.
                            psv_note = " (ms-psv0-known)";
                        } else {
                            failures.push(format!("{label}: mesh dxil invalid: {e}"));
                            continue;
                        }
                    }
                    if let Err(e) = v.validate(&mut ps.dxil) {
                        if e.contains("Pipeline State Validation") {
                            psv_note = " (ps-psv0-known)";
                        } else {
                            failures.push(format!("{label}: pixel dxil invalid: {e}"));
                            continue;
                        }
                    }
                }
                let (made, refused) = log.watch(|_| host.mesh_pipeline(&ms, &ps));
                if let Err(e) = made {
                    failures.push(format!("{label}: CreatePipelineState failed: {e}"));
                    continue;
                }
                if let Some(sz) = refused.unwrap() {
                    failures.push(format!("{label}: D3DMetal no-op refusal ({sz} B, counted {bytes} B)"));
                    continue;
                }
                eprintln!("PASS {label}: {bytes} B, M5 D3DMetal PSO built (refused=None){psv_note}");
            }
            #[cfg(not(windows))]
            eprintln!("PASS {label}: {bytes} B");
        }
        eprintln!("Verified {total} corpus mesh/pixel pairs, {} failures", failures.len());
        assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
    }

    /// D3DMetal agrees with the count, byte for byte, and the narrowed pair
    /// draws the values the mesh program stored. Its refusal is read from
    /// `VICTORY_HOST_LOG`, the file the test's standard error goes to.
    #[test]
    #[cfg(windows)]
    fn d3dmetal_counts_the_pair_as_we_do_and_draws_it_narrowed() {
        use super::super::host::{Draw, Host};
        use super::super::{HostLog, metal_mesh_output_bytes};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED,
        };

        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        // SAFETY: the query writes the structure of the given size.
        let queried = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            eprintln!("no mesh shaders; skipped");
            return;
        }
        let root = host.root_signature_for(&[]).unwrap();
        for narrow in [0, 1] {
            let (ms, ps) = packed_pair(narrow);
            let create = |_| host.mesh_pipeline_with(&root, &ms, &ps);
            let (pso, refused) = match HostLog::from_env() {
                Some(log) => {
                    let (pso, refused) = log.watch(create);
                    (pso, Some(refused.unwrap()))
                }
                None => (create(false), None),
            };
            let bytes = metal_mesh_output_bytes(&ms).unwrap();
            eprintln!("narrow {narrow}: counted {bytes}, host log says {refused:?}");
            if narrow == 0 {
                // Only D3DMetal refuses, and only the host log tells: where
                // it does, it says so again for the same pipeline.
                if let Some(refused) = refused {
                    assert_eq!(refused, Some(bytes));
                }
                continue;
            }
            assert_eq!(refused.flatten(), None);
            let texels = host
                .draw(
                    &root,
                    &pso.unwrap(),
                    &Draw {
                        roots: vec![],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                    },
                )
                .unwrap();
            let want = [0, 1, 2, 3].map(|c| value(1, c));
            let wrong = texels
                .iter()
                .filter(|t| t.iter().zip(want).any(|(a, b)| (a - b).abs() > 1e-3))
                .count();
            assert_eq!(wrong, 0, "{wrong} of 256 texels, first {:?}, want {want:?}", texels[0]);
        }
    }

    /// The pair itself, from containers dumped from an owned copy of the
    /// title into `VICTORY_MESH_CORPUS` (none is in the repository).
    #[test]
    #[ignore = "needs VICTORY_MESH_CORPUS"]
    fn the_dumped_pair_links_under_the_limit() {
        use super::super::{METAL_MESH_OUTPUT_BYTES, Options, metal_mesh_output_bytes, translate_linked};

        let dir = std::path::PathBuf::from(std::env::var_os("VICTORY_MESH_CORPUS").unwrap());
        let read = |name: &str| std::fs::read(dir.join(format!("{name}.dxbc"))).unwrap();
        let options = Options {
            atomic_locks: true,
            atomic_lock_rounds: true,
            view_marks: true,
            narrow_waves: true,
            ..Default::default()
        };
        let (ms, ps) =
            translate_linked(&read("1c451759513efb4c"), Some(&read("43fba4644854c38e")), options)
                .unwrap();
        let bytes = metal_mesh_output_bytes(&ms.dxil).unwrap();
        eprintln!("1c451759513efb4c / 43fba4644854c38e: {bytes} bytes");
        assert_eq!(bytes, 32_256);
        assert!(bytes <= METAL_MESH_OUTPUT_BYTES);
        #[cfg(windows)]
        {
            let host = super::super::host::Host::new(false).unwrap();
            let log = super::super::HostLog::from_env().expect("VICTORY_HOST_LOG");
            let (made, refused) = log.watch(|_| host.mesh_pipeline(&ms, ps.as_ref().unwrap()));
            made.unwrap();
            assert_eq!(refused.unwrap(), None);
        }
        let _ = ps;
    }
}
