//! x86-64 instruction lengths, enough to walk a function's code from its
//! start and tell whether an address begins an instruction.
//!
//! The masked store scan ([`crate::masked`]) reads bytes, not decoded
//! instructions, and one of its matches in the 11-26 title image was the
//! immediate of `mov eax, 0x396dc3c4` (`b8 c4 c3 6d 39`, read as
//! `vextracti128` at rva 0x2d566d5). Patched, the jump over it turned the
//! real code into `std` / `enter 0x8d48, 5` / `fadd`: whenever the title ran
//! it the thread went on with its direction flag set and its stack moved,
//! so memory was corrupted far from there. A match is patched only when a
//! walk from its function's start lands on it.
//!
//! Only lengths are decoded: prefixes, REX, VEX, EVEX and XOP, the opcode
//! maps, ModRM, SIB, displacement and immediate. Opcodes invalid in 64-bit
//! mode end the walk (`None`).

/// Immediate bytes after the ModRM operand (or after the opcode).
#[derive(Clone, Copy)]
enum Imm {
    None,
    /// One byte (`ib`, `rel8`).
    B,
    /// Two bytes (`iw`).
    W,
    /// Two bytes with a 66 prefix, else four (`iz`, `rel32`).
    Z,
    /// Eight bytes with REX.W, two with 66, else four (`mov r, imm`).
    V,
    /// An absolute address: four bytes with a 67 prefix, else eight.
    Moffs,
    /// `iw` then `ib` (`enter`).
    WB,
    /// Four bytes whatever the prefixes (`rel32` of `call`, `jmp`, `jcc`).
    D,
}

/// The ModRM operand's length (ModRM, SIB, displacement) at `at`.
fn operand(code: &[u8], at: usize) -> Option<usize> {
    let modrm = *code.get(at)?;
    let (md, rm) = (modrm >> 6, modrm & 7);
    if md == 3 {
        return Some(1);
    }
    let mut n = 1;
    if rm == 4 {
        let sib = *code.get(at + 1)?;
        n += 1;
        if md == 0 && sib & 7 == 5 {
            n += 4;
        }
    } else if md == 0 && rm == 5 {
        n += 4; // RIP-relative
    }
    Some(
        n + match md {
            1 => 1,
            2 => 4,
            _ => 0,
        },
    )
}

/// ModRM presence and immediate of a one-byte opcode; `reg` is the ModRM
/// reg field that follows (for `test`'s immediate in F6 and F7).
fn one_byte(op: u8, reg: Option<u8>) -> Option<(bool, Imm)> {
    use Imm::*;
    Some(match op {
        // The eight ALU groups: r/m forms, then AL and eAX immediates.
        0x00..=0x3f => match op & 7 {
            0..=3 => (true, None),
            4 => (false, B),
            5 => (false, Z),
            // 06/07 and the like (push/pop es and friends, daa) are not
            // in 64-bit mode; 0F, 26, 2E, 36 and 3E never get here.
            _ => return Option::None,
        },
        0x50..=0x5f => (false, None),
        0x63 => (true, None),
        0x68 => (false, Z),
        0x69 => (true, Z),
        0x6a => (false, B),
        0x6b => (true, B),
        0x6c..=0x6f => (false, None),
        0x70..=0x7f => (false, B),
        0x80 | 0x83 => (true, B),
        0x81 => (true, Z),
        0x84..=0x8f => (true, None),
        0x90..=0x99 | 0x9b..=0x9f => (false, None),
        0xa0..=0xa3 => (false, Moffs),
        0xa4..=0xa7 | 0xaa..=0xaf => (false, None),
        0xa8 => (false, B),
        0xa9 => (false, Z),
        0xb0..=0xb7 => (false, B),
        0xb8..=0xbf => (false, V),
        0xc0 | 0xc1 | 0xc6 => (true, B),
        0xc2 | 0xca => (false, W),
        0xc3 | 0xc9 | 0xcb | 0xcc | 0xcf => (false, None),
        0xc7 => (true, Z),
        0xc8 => (false, WB),
        0xcd => (false, B),
        0xd0..=0xd3 | 0xd8..=0xdf => (true, None),
        0xd7 => (false, None),
        0xe0..=0xe7 | 0xeb => (false, B),
        0xe8 | 0xe9 => (false, D),
        0xec..=0xef | 0xf1 | 0xf4 | 0xf5 | 0xf8..=0xfd => (false, None),
        0xf6 => (true, if reg? < 2 { B } else { None }),
        0xf7 => (true, if reg? < 2 { Z } else { None }),
        0xfe | 0xff => (true, None),
        // 60-62, 82, 9A, C4, C5, CE, D4-D6 and EA are not in 64-bit mode
        // (62, C4 and C5 are EVEX and VEX, decoded before this).
        _ => return Option::None,
    })
}

/// ModRM presence and immediate of a `0F xx` opcode (not 38 or 3A).
fn two_byte(op: u8, p66: bool, pf2: bool) -> Option<(bool, Imm)> {
    use Imm::*;
    Some(match op {
        0x04 | 0x0a | 0x0c | 0x36 | 0x39 | 0x3b..=0x3f | 0x7a | 0x7b | 0xa6 | 0xa7 => {
            return Option::None;
        }
        0x05..=0x09 | 0x0b | 0x0e | 0x30..=0x35 | 0x37 | 0x77 => (false, None),
        0xa0..=0xa2 | 0xa8..=0xaa | 0xc8..=0xcf => (false, None),
        0x80..=0x8f => (false, D),
        // 3DNow!: the opcode is an immediate after the operand.
        0x0f => (true, B),
        0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6 => (true, B),
        // SSE4a `extrq` / `insertq` with two immediates.
        0x78 if p66 || pf2 => (true, W),
        _ => (true, None),
    })
}

/// ModRM presence and immediate of a VEX or EVEX opcode in `map`.
fn vex_map(map: u8, op: u8) -> Option<(bool, Imm)> {
    Some(match map {
        // vzeroupper and vzeroall take no operand.
        1 if op == 0x77 => (false, Imm::None),
        1 if matches!(op, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6) => (true, Imm::B),
        1 | 2 | 5 | 6 => (true, Imm::None),
        3 => (true, Imm::B),
        _ => return None,
    })
}

/// The length of the instruction at the start of `code` in 64-bit mode, or
/// `None` when the bytes run out or are not an instruction there.
pub(crate) fn length(code: &[u8]) -> Option<usize> {
    let (mut p66, mut p67, mut pf2) = (false, false, false);
    let mut i = 0;
    loop {
        match *code.get(i)? {
            0x66 => p66 = true,
            0x67 => p67 = true,
            0xf2 => pf2 = true,
            0xf3 | 0xf0 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => {}
            _ => break,
        }
        i += 1;
    }
    let mut rex_w = false;
    let rex = matches!(code.get(i)?, 0x40..=0x4f);
    if rex {
        rex_w = code[i] & 8 != 0;
        i += 1;
    }
    let op = *code.get(i)?;
    i += 1;
    let (modrm, imm) = match op {
        // VEX, EVEX and XOP take no REX before them.
        0xc5 if !rex => {
            let op = *code.get(i + 1)?;
            i += 2;
            vex_map(1, op)?
        }
        0xc4 if !rex => {
            let (map, op) = (*code.get(i)? & 0x1f, *code.get(i + 2)?);
            i += 3;
            vex_map(map, op)?
        }
        0x62 if !rex => {
            let (map, op) = (*code.get(i)? & 7, *code.get(i + 3)?);
            i += 4;
            vex_map(map, op)?
        }
        // XOP when the reg field is not 0 (8F /0 is `pop`).
        0x8f if *code.get(i)? & 0x38 != 0 => {
            let map = *code.get(i)? & 0x1f;
            code.get(i + 2)?;
            i += 3;
            match map {
                8 => (true, Imm::B),
                9 => (true, Imm::None),
                0xa => (true, Imm::D),
                _ => return None,
            }
        }
        0x0f => {
            let op = *code.get(i)?;
            i += 1;
            match op {
                0x38 => {
                    i += 1;
                    (true, Imm::None)
                }
                0x3a => {
                    i += 1;
                    (true, Imm::B)
                }
                _ => two_byte(op, p66, pf2)?,
            }
        }
        _ => one_byte(op, code.get(i).map(|m| (m >> 3) & 7))?,
    };
    if modrm {
        i += operand(code, i)?;
    }
    i += match imm {
        Imm::None => 0,
        Imm::B => 1,
        Imm::W => 2,
        Imm::Z if p66 => 2,
        Imm::Z | Imm::D => 4,
        Imm::V if rex_w => 8,
        Imm::V if p66 => 2,
        Imm::V => 4,
        Imm::Moffs if p67 => 4,
        Imm::Moffs => 8,
        Imm::WB => 3,
    };
    (i <= 15 && i <= code.len()).then_some(i)
}

/// Whether `rva` begins an instruction when `code` (the bytes of the
/// section at `code_rva`) is walked from the start of the function that
/// holds it. `functions` are the image's `.pdata` ranges (begin, end),
/// sorted; an address past every range's end is walked from the end of the
/// range before it (a leaf function has no entry; MSVC pads between
/// functions with `int3`). `None` when the walk cannot tell: no range
/// before the address, or bytes it does not decode.
pub(crate) fn begins_instruction(
    code: &[u8],
    code_rva: u32,
    functions: &[(u32, u32)],
    rva: u32,
) -> Option<bool> {
    let j = functions
        .partition_point(|&(begin, _)| begin <= rva)
        .checked_sub(1)?;
    let (begin, end) = functions[j];
    let start = if rva < end { begin } else { end };
    let mut at = start.checked_sub(code_rva)? as usize;
    let target = (rva - code_rva) as usize;
    while at < target {
        at += length(code.get(at..)?)?;
    }
    Some(at == target)
}

/// The function ranges (begin, end) of the image's `.pdata` section in
/// `file`, sorted by begin; empty without one.
pub(crate) fn functions(info: &victory_pe::ImageInfo, file: &[u8]) -> Vec<(u32, u32)> {
    let Some(s) = info.sections.iter().find(|s| s.name == ".pdata") else {
        return Vec::new();
    };
    let start = (s.file_offset as usize).min(file.len());
    let len = (s.virtual_size.min(s.file_size) as usize).min(file.len() - start);
    let mut found: Vec<(u32, u32)> = file[start..start + len]
        .as_chunks::<12>()
        .0
        .iter()
        .map(|e| {
            let word = |k: usize| u32::from_le_bytes([e[k], e[k + 1], e[k + 2], e[k + 3]]);
            (word(0), word(4))
        })
        .filter(|&(begin, end)| begin != 0 && begin < end)
        .collect();
    found.sort_unstable();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_of_common_forms() {
        let cases: &[(&[u8], usize)] = &[
            (&[0x41, 0x57], 2),                                     // push r15
            (&[0x48, 0x81, 0xec, 0x40, 0x02, 0, 0], 7),             // sub rsp, 0x240
            (&[0xc5, 0xf8, 0x29, 0xb4, 0x24, 0x30, 0x02, 0, 0], 9), // vmovaps [rsp+0x230], xmm6
            (&[0x48, 0x8b, 0x0d, 1, 2, 3, 4], 7),                   // mov rcx, [rip+x]
            (&[0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8], 10),            // movabs rax, imm64
            (&[0x66, 0xb8, 1, 2], 4),                               // mov ax, imm16
            (&[0x66, 0x81, 0x7c, 0x24, 0x08, 1, 2], 7),             // cmp word [rsp+8], imm16
            (&[0xf6, 0x41, 0x13, 0x08], 4),                         // test byte [rcx+0x13], 8
            (&[0xf6, 0x59, 0x13], 3),                               // neg byte [rcx+0x13]
            (&[0xf7, 0xc1, 1, 2, 3, 4], 6),                         // test ecx, imm32
            (&[0xf0, 0x48, 0x0f, 0xb1, 0x59, 0x20], 6),             // lock cmpxchg [rcx+0x20], rbx
            (&[0x0f, 0x84, 1, 2, 3, 4], 6),                         // je rel32
            (&[0xe8, 1, 2, 3, 4], 5),                               // call rel32
            (&[0x66, 0x0f, 0x1f, 0x44, 0, 0], 6),                   // nop word [rax+rax]
            (&[0xc4, 0xe3, 0x7d, 0x39, 0xc8, 0x01], 6),             // vextracti128 xmm0, ymm1, 1
            (&[0xc4, 0xc2, 0x7d, 0x8e, 0x30], 5),                   // vpmaskmovd [r8], ymm0, ymm6
            (&[0xc4, 0x62, 0x30, 0xf7, 0xc8], 5), // bextr r9d, eax, r9d (shlx form)
            (&[0xc5, 0xf8, 0x77], 3),             // vzeroupper
            (&[0xc4, 0xe3, 0x79, 0x1d, 0x04, 0x50, 0x03], 7), // vcvtps2ph [rax+rdx*2], xmm0, 3
            (&[0x0f, 0x3a, 0x0f, 0xc1, 0x08], 5), // palignr mm0, mm1, 8
            (&[0x66, 0x0f, 0x38, 0x00, 0xc1], 5), // pshufb xmm0, xmm1
            (&[0x48, 0xa1, 1, 2, 3, 4, 5, 6, 7, 8], 10), // movabs rax, [moffs64]
            (&[0xc8, 0x48, 0x8d, 0x05], 4),       // enter 0x8d48, 5
            (&[0x8f, 0xc0], 2),                   // pop rax (8F /0, not XOP)
            (&[0x62, 0xf1, 0x7c, 0x48, 0x10, 0x01], 6), // vmovups zmm0, [rcx]
            (&[0xcc], 1),
        ];
        for &(bytes, len) in cases {
            assert_eq!(length(bytes), Some(len), "{bytes:02x?}");
        }
    }

    #[test]
    fn invalid_or_short_ends_the_walk() {
        assert_eq!(length(&[0x06]), None); // push es: not in 64-bit mode
        assert_eq!(length(&[0x48, 0x81, 0xec, 0x40]), None); // immediate cut off
        assert_eq!(length(&[]), None);
    }

    #[test]
    fn the_immediate_that_read_as_a_vextracti128_is_not_an_instruction() {
        // From the 11-26 image, rva 0x2d566d2: test bl, bl; mov eax,
        // 0x396dc3c4; mov ecx, 0xae64642c; cmovne ecx, eax. The scan saw
        // `c4 c3 6d 39 b9 ...` at 0x2d566d5.
        let code = [
            0x84, 0xdb, 0xb8, 0xc4, 0xc3, 0x6d, 0x39, 0xb9, 0x2c, 0x64, 0x64, 0xae, 0x0f, 0x45,
            0xc8,
        ];
        let functions = [(0x2d566d2, 0x2d566d2 + code.len() as u32)];
        assert_eq!(
            begins_instruction(&code, 0x2d566d2, &functions, 0x2d566d5),
            Some(false)
        );
        assert_eq!(
            begins_instruction(&code, 0x2d566d2, &functions, 0x2d566d4),
            Some(true)
        );
        assert_eq!(
            begins_instruction(&code, 0x2d566d2, &functions, 0x2d566d9),
            Some(true)
        );
        assert_eq!(
            begins_instruction(&code, 0x2d566d2, &functions, 0x2d566de),
            Some(true)
        );
    }

    #[test]
    fn a_leaf_function_is_walked_from_the_end_of_the_one_before() {
        // ret; int3 padding; then a leaf with a real masked store.
        let code = [0xc3, 0xcc, 0xcc, 0xcc, 0xc4, 0xc2, 0x7d, 0x8e, 0x30, 0xc3];
        let functions = [(0x1000, 0x1001)];
        assert_eq!(
            begins_instruction(&code, 0x1000, &functions, 0x1004),
            Some(true)
        );
        assert_eq!(
            begins_instruction(&code, 0x1000, &functions, 0x1005),
            Some(false)
        );
        // Nothing before the first range: cannot tell.
        assert_eq!(
            begins_instruction(&code, 0x1000, &[(0x1004, 0x100a)], 0x1001),
            None
        );
    }

    /// Walks every `.pdata` function of a real image and compares the
    /// instruction starts with a disassembler's:
    /// `VICTORY_LENGTH_IMAGE=<dll> VICTORY_LENGTH_STARTS=<file of hex RVAs,
    /// one per line, every instruction start objdump gives in the functions
    /// it covers>`.
    #[test]
    #[ignore = "needs a title image and a disassembler's instruction list"]
    fn matches_a_disassembler_on_a_real_image() {
        let image = std::env::var("VICTORY_LENGTH_IMAGE").expect("VICTORY_LENGTH_IMAGE");
        let starts = std::env::var("VICTORY_LENGTH_STARTS").expect("VICTORY_LENGTH_STARTS");
        let file = std::fs::read(image).unwrap();
        let info = victory_pe::ImageInfo::parse(&file).unwrap();
        let text = info.sections.iter().find(|s| s.name == ".text").unwrap();
        let code = &file[text.file_offset as usize..(text.file_offset + text.file_size) as usize];
        let want: std::collections::BTreeSet<u32> = std::fs::read_to_string(starts)
            .unwrap()
            .lines()
            .filter_map(|l| u32::from_str_radix(l.trim(), 16).ok())
            .collect();
        let functions = functions(&info, &file);
        let (mut checked, mut wrong) = (0usize, Vec::new());
        for &(begin, end) in &functions {
            if !want.contains(&begin) {
                continue; // not in the sample
            }
            let mut at = (begin - text.rva) as usize;
            while (at as u32 + text.rva) < end {
                let rva = at as u32 + text.rva;
                if !want.contains(&rva) {
                    wrong.push(rva);
                    break;
                }
                checked += 1;
                match length(&code[at..]) {
                    Some(n) => at += n,
                    None => {
                        wrong.push(rva);
                        break;
                    }
                }
            }
        }
        assert!(checked > 0);
        assert!(
            wrong.is_empty(),
            "{checked} checked; first mismatches {:x?}",
            &wrong[..wrong.len().min(20)]
        );
    }
}

#[cfg(test)]
mod image_tests {
    /// The masked store matches of a real image (`VICTORY_LENGTH_IMAGE`)
    /// that are not instructions, as the loader refuses them: printed.
    #[test]
    #[ignore = "needs a title image"]
    fn masked_matches_a_real_image_refuses() {
        let image = std::env::var("VICTORY_LENGTH_IMAGE").expect("VICTORY_LENGTH_IMAGE");
        let file = std::fs::read(image).unwrap();
        let info = victory_pe::ImageInfo::parse(&file).unwrap();
        let functions = super::functions(&info, &file);
        let found = crate::masked::masked_stores(&info, &file);
        let refused: Vec<String> = found
            .iter()
            .filter(|m| {
                let s = info
                    .sections
                    .iter()
                    .find(|s| s.rva <= m.rva && m.rva - s.rva < s.file_size)
                    .unwrap();
                let code = &file[s.file_offset as usize..(s.file_offset + s.file_size) as usize];
                super::begins_instruction(code, s.rva, &functions, m.rva) != Some(true)
            })
            .map(|m| format!("{:#x} {:?}", m.rva, m.kind))
            .collect();
        eprintln!("{} matches, refused: {refused:?}", found.len());
    }
}
