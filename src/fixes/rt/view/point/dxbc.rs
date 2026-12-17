//! A model pixel shader's bytecode, patched so its point-light loop scales
//! each light's attenuation by its visibility in a per-pixel mask.
//!
//! # How it was found
//!
//! The game loads each shader from its `.shd` file, plain DXBC
//! (`XLibShd_LoadShader` 0x140009f00 reads it into a `shaderbuf` buffer kept
//! at table entry +0x38, its size at +0x40, and passes it unchanged to
//! `ID3D11Device::CreatePixelShader`). The map shaders `23_p`, `120_p` to
//! `150_p` (3MAT) and `00_p` (BASIC), and the characters' toon shaders
//! `15_p` and `17_p`, with the sun's shadow map and without it (`r`), are
//! `ps_4_1` with one dynamically indexed cb0. Each loops over the frame's
//! point lights, whose count is cb0 +0x1c and whose entries are two
//! registers from cb0[10] (cb0[7] in `00_p` and the toon shaders):
//!
//! ```text
//! loop
//!   ige rB, rC, rN ; breakc_nz rB
//!   ishl rI, rC, l(1)
//!   add rD.xyz, -vP.xyz, cb0[rI + 10].xyz
//!   ...
//!   ge rT, dist, cb0[rI + 10].w
//!   if_nz rT ; iadd ; mov ; continue ; endif
//!   ...
//!   add rA, -r.w, l(1) ; log rA, rA ; mul rA, rA, cb0[rI + 11].w ; exp rA, rA
//! ```
//!
//! `rC` counts the lights; the `ge` is the radius test, after which
//! `if_nz` skips the light; the first `exp` after it leaves the light's
//! attenuation, `pow(1 - d/r, e)`, in `rA`, which every term of the
//! light's diffuse and specular share is then multiplied by (in `00_p`
//! `rA` is not `rT`). Each uses t0 to t4 at most and only cb0, and no
//! input in the patch's place. Each declares `SV_Position` with x and y but
//! `15r_p` and `17r_p`, which hold it only in their input signature (ISGN,
//! system value 1, after their other inputs: v7 in `15r_p`, v9 in
//! `17r_p`). In the
//! shadow-map variants (`00_p`, `23_p`, `120_p` to `150_p`) the shadow
//! map's filter loop comes first but has `itof` after its `breakc`, so the
//! pattern skips it.
//!
//! # Why it works
//!
//! The patch declares `t<slot>` as a `uint` 2D texture, `cb2` as 64
//! dynamically indexed registers, two temps more, `rM` and `rN`, and the
//! `w` of `SV_Position` (its x, y and w where the shader declares none, at
//! the signature's register), the pixel's clip w, which DXVK gives as the
//! reciprocal of Vulkan's `FragCoord.w`: its view depth. Before `loop` it
//! loads the mask's texel at the pixel's position shifted down by
//! `cb2[0].w` into `rM` (`ftoi`, `ushr`, `mov`, `ld`): two words of fields,
//! and in the foliage's mask the view depth of the leaf or surface traced
//! there and the metres off its plane per unit of depth in front of it (a
//! mask of two words reads z 0 and w 1). Their product with the depth
//! between it and the pixel is how far the pixel stands off it; `rN.x = saturate(|off| * cb2[0].y + cb2[0].z)` is the part of
//! the light the mask gives back to it. After the radius test it reads
//! light `rC`'s field from `cb2[rC].x`, the word (bit 5) and the shift
//! (bits 0-4) of its four bits, takes that word (`movc`), shifts and masks
//! the field down and turns it into fifteenths, saturated, in `rM.w`, then
//! moves it toward 1 by `rN.x` (`rM.w += (1 - rM.w) * rN.x`); after that
//! `exp` it multiplies `rA` by `rM.w`. A field of 15 is 1.0 exactly, which
//! the move keeps, and so is a field with `cb2[0].yz` zero, and a product
//! by 1.0 is the factor itself, so where every field is 15 the shader
//! computes what the game's does, bit for bit. Only the
//! shader chunk, the container's sizes and offsets and its checksum change.
//! The checksum is MD5's compression run over the bytes after it, with the
//! last block padded DXBC's way (the bit count first in it, a final word of
//! a quarter of the bit count plus one): this matches the checksum of every
//! shader the game ships that was tried (`23r_p`, `120r_p`, `00_p`,
//! `23r_vv`), and `D3DDisassemble` refuses a container whose checksum is
//! wrong but takes the patched ones, whose listings show the instructions
//! above.

/// The opcodes the patch reads and writes (`D3D10_SB_OPCODE_TYPE`).
const ADD: u32 = 0x00;
const AND: u32 = 0x01;
const BREAKC: u32 = 0x03;
const EXP: u32 = 0x19;
const MUL: u32 = 0x38;
const UTOF: u32 = 0x56;
const DCL_CONSTANT_BUFFER: u32 = 0x59;
const FTOI: u32 = 0x1b;
const GE: u32 = 0x1d;
const IF: u32 = 0x1f;
const IGE: u32 = 0x21;
const ISHL: u32 = 0x29;
const LD: u32 = 0x2d;
const LOOP: u32 = 0x30;
const MAD: u32 = 0x32;
const CUSTOMDATA: u32 = 0x35;
const MOV: u32 = 0x36;
const MOVC: u32 = 0x37;
const USHR: u32 = 0x55;
const DCL_RESOURCE: u32 = 0x58;
const DCL_INPUT_PS: u32 = 0x62;
const DCL_INPUT_PS_SIV: u32 = 0x64;
/// `D3D10_SB_INTERPOLATION_LINEAR_NOPERSPECTIVE`, as `SV_Position` is read.
const NOPERSPECTIVE: u32 = 4;
const DCL_TEMPS: u32 = 0x68;

/// `SV_Position`'s system-value name.
const POSITION: u32 = 1;

/// One instruction: its opcode and the operand tokens that follow.
fn op(code: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = vec![code | ((operands.len() as u32 + 1) << 24)];
    v.extend_from_slice(operands);
    v
}

/// A temp as destination with `mask` (x 1, y 2, z 4, w 8).
fn dst(r: u32, mask: u32) -> [u32; 2] {
    [0x0010_0002 | mask << 4, r]
}

/// One component `c` (0-3) of a temp as source.
fn one(r: u32, c: u32) -> [u32; 2] {
    [0x0010_000a | c << 4, r]
}

/// A temp as source, swizzled.
fn swizzled(r: u32, swizzle: u32) -> [u32; 2] {
    [0x0010_0006 | swizzle << 4, r]
}

/// An operand of one component `c` of a temp (`r`) or input (`v`) register,
/// negated (`neg`) or its absolute value.
fn modified(input: bool, r: u32, c: u32, neg: bool) -> [u32; 3] {
    [0x8010_000a | u32::from(input) << 12 | c << 4, if neg { 0x41 } else { 0x81 }, r]
}

/// One component `c` of `cb<FIELDS>[0]`.
fn field(c: u32) -> [u32; 3] {
    [0x0020_800a | c << 4, FIELDS, 0]
}

/// A 32-bit immediate.
fn imm(v: u32) -> [u32; 2] {
    [0x0000_4001, v]
}

/// The temp and component of an operand at `t[0..2]`, if it is one
/// component of a 1D-indexed temp: a mask of one bit, a select, or a
/// swizzle's first component.
fn temp_component(t: &[u32]) -> Option<(u32, u32)> {
    let token = *t.first()?;
    if (token >> 12) & 0xff != 0 || (token >> 20) & 3 != 1 || token & 3 != 2 || token >> 31 != 0 {
        return None;
    }
    let c = match (token >> 2) & 3 {
        0 => {
            let mask = (token >> 4) & 0xf;
            (mask.count_ones() == 1).then(|| mask.trailing_zeros())?
        }
        _ => (token >> 4) & 3,
    };
    Some((*t.get(1)?, c))
}

/// The constant buffer slot of the lights' fields.
pub(super) const FIELDS: u32 = 2;

/// The shader with its light loop masked by a `uint` 2D texture at
/// `t<slot>`, read at the pixel's position shifted down by `cb2[0].w`: light
/// i's attenuation is scaled by the four bits of the texel's two words that
/// `cb2[i].x` names, word (bit 5) and shift (bits 0-4), as fifteenths. None
/// when the bytecode is not a container whose shader has the light loop
/// above.
pub(super) fn patch(dxbc: &[u8], slot: u32) -> Option<Vec<u8>> {
    let u32_at = |at: usize| Some(u32::from_le_bytes(dxbc.get(at..at + 4)?.try_into().ok()?));
    if dxbc.get(..4)? != b"DXBC" || u32_at(24)? as usize != dxbc.len() {
        return None;
    }
    let chunks = u32_at(28)? as usize;
    let offsets: Vec<usize> = (0..chunks).map(|i| u32_at(32 + 4 * i).map(|o| o as usize)).collect::<Option<_>>()?;
    let &at = offsets.iter().find(|&&o| matches!(dxbc.get(o..o + 4), Some(b"SHDR")))?;
    let size = u32_at(at + 4)? as usize;
    let body = dxbc.get(at + 8..at + 8 + size)?;
    let tokens: Vec<u32> = body.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect();
    if tokens.len() < 2 || tokens[1] as usize != tokens.len() {
        return None;
    }
    // Each instruction's start and length in tokens.
    let mut instructions = Vec::new();
    let mut i = 2;
    while i < tokens.len() {
        let code = tokens[i] & 0x7ff;
        let len = if code == CUSTOMDATA { *tokens.get(i + 1)? as usize } else { ((tokens[i] >> 24) & 0x7f) as usize };
        if len == 0 || i + len > tokens.len() {
            return None;
        }
        instructions.push((code, i, len));
        i += len;
    }
    let at_op = |n: usize| instructions.get(n).map(|&(code, start, len)| (code, &tokens[start..start + len]));
    let temps = instructions.iter().position(|&(code, ..)| code == DCL_TEMPS)?;
    let (_, temps_tokens) = at_op(temps)?;
    let m = temps_tokens[1];
    let rn = m + 1;
    let resources = instructions.iter().rposition(|&(code, ..)| code == DCL_RESOURCE).unwrap_or_else(|| temps.saturating_sub(1));
    let declared = instructions.iter().enumerate().find_map(|(n, &(code, start, len))| {
        let t = &tokens[start..start + len];
        (code == DCL_INPUT_PS_SIV && len == 4 && t[3] == POSITION && (t[1] >> 12) & 0xff == 1 && (t[1] >> 4) & 3 == 3).then(|| (n, t[2]))
    });
    // Without a declaration, the signature's register, declared after the last input.
    let (declared, added, position) = match declared {
        Some((n, position)) => (Some(n), None, position),
        None => (None, Some(instructions.iter().rposition(|&(code, ..)| code == DCL_INPUT_PS)?), signature_position(dxbc, &offsets)?),
    };
    // The light loop: loop, ige, breakc, ishl rI, rC, l(1); then its radius
    // test, a ge into one component whose second source is cb0, followed by
    // if_nz of that component.
    let start = (0..instructions.len()).find(|&n| {
        [LOOP, IGE, BREAKC, ISHL].iter().enumerate().all(|(j, &code)| at_op(n + j).is_some_and(|(c, _)| c == code))
            && at_op(n + 4).is_some_and(|(c, _)| c == ADD)
    })?;
    let (_, ishl) = at_op(start + 3)?;
    let counter = temp_component(&ishl[3..])?;
    let test = (start + 4..instructions.len()).find(|&n| {
        let (Some((GE, ge)), Some((IF, branch))) = (at_op(n), at_op(n + 1)) else { return false };
        let cb = ge.get(5).is_some_and(|&t| (t >> 12) & 0xff == 8);
        let nz = branch[0] & (1 << 18) != 0;
        cb && nz && temp_component(&ge[1..]).is_some_and(|d| temp_component(&branch[1..]) == Some(d))
    })?;
    let (rc, cc) = counter;
    // The attenuation: the first `exp` after the test, into one component.
    let attenuation = (test + 2..instructions.len()).find(|&n| at_op(n).is_some_and(|(c, _)| c == EXP))?;
    let (rt, ct) = temp_component(&at_op(attenuation)?.1[1..])?;
    let constants = instructions.iter().rposition(|&(code, ..)| code == DCL_CONSTANT_BUFFER)?;

    let declare = op(DCL_RESOURCE | 3 << 11, &[0x0010_7000, slot, 0x4444]);
    // dcl_constantbuffer cb2[64], dynamicIndexed.
    let declare_fields = op(DCL_CONSTANT_BUFFER | 1 << 11, &[0x0020_8e46, FIELDS, 64]);
    let load = [
        op(FTOI, &[dst(m, 0x3), [0x0010_1006 | 0x04 << 4, position]].concat()),
        op(USHR, &[&dst(m, 0x3)[..], &swizzled(m, 0x04)[..], &field(3)[..]].concat()),
        op(MOV, &[&dst(m, 0xc)[..], &[0x0000_4002, 0, 0, 0, 0]].concat()),
        op(LD, &[dst(m, 0xf), swizzled(m, 0xe4), [0x0010_7006 | 0xe4 << 4, slot]].concat()),
        // rN.x = saturate(|(rM.z - v.w) * rM.w| * cb2[0].y + cb2[0].z)
        op(ADD, &[&dst(rn, 1)[..], &one(m, 2)[..], &modified(true, position, 3, true)[..]].concat()),
        op(MUL, &[dst(rn, 1), one(rn, 0), one(m, 3)].concat()),
        op(MAD | 1 << 13, &[&dst(rn, 1)[..], &modified(false, rn, 0, false)[..], &field(1)[..], &field(2)[..]].concat()),
    ]
    .concat();
    let visibility = [
        // mov rM.z, cb2[rC + 0].x
        op(MOV, &[&dst(m, 4)[..], &[0x0620_800a, FIELDS, 0], &one(rc, cc)[..]].concat()),
        op(USHR, &[dst(m, 8), one(m, 2), imm(5)].concat()),
        op(MOVC, &[dst(m, 8), one(m, 3), one(m, 1), one(m, 0)].concat()),
        op(USHR, &[dst(m, 8), one(m, 3), one(m, 2)].concat()),
        op(AND, &[dst(m, 8), one(m, 3), imm(15)].concat()),
        op(UTOF, &[dst(m, 8), one(m, 3)].concat()),
        // mul_sat by 1/15: 15 fifteenths round to 1.0 exactly once saturated.
        op(MUL | 1 << 13, &[dst(m, 8), one(m, 3), imm(0x3d88_8889)].concat()),
        // rM.w += (1 - rM.w) * rN.x
        op(ADD, &[&dst(m, 4)[..], &modified(false, m, 3, true)[..], &imm(0x3f80_0000)[..]].concat()),
        op(MAD, &[dst(m, 8), one(m, 2), one(rn, 0), one(m, 3)].concat()),
    ]
    .concat();
    let scale = op(MUL, &[dst(rt, 1 << ct), one(rt, ct), one(m, 3)].concat());

    let mut out: Vec<u32> = tokens[..2].to_vec();
    for (n, &(_, s, len)) in instructions.iter().enumerate() {
        if n == start {
            out.extend_from_slice(&load);
        }
        if n == temps {
            out.extend_from_slice(&[tokens[s], m + 2]);
        } else if Some(n) == declared {
            // The position's w too.
            out.extend_from_slice(&[tokens[s], tokens[s + 1] | 0x80, tokens[s + 2], tokens[s + 3]]);
        } else {
            out.extend_from_slice(&tokens[s..s + len]);
        }
        if Some(n) == added {
            // dcl_input_ps_siv linear noperspective v.xyw, position
            out.extend_from_slice(&op(DCL_INPUT_PS_SIV | NOPERSPECTIVE << 11, &[0x0010_10b2, position, POSITION]));
        }
        if n == resources {
            out.extend_from_slice(&declare);
        }
        if n == constants {
            out.extend_from_slice(&declare_fields);
        }
        if n == test {
            out.extend_from_slice(&visibility);
        }
        if n == attenuation {
            out.extend_from_slice(&scale);
        }
    }
    out[1] = out.len() as u32;
    let grown = (out.len() - tokens.len()) * 4;

    let mut patched = Vec::with_capacity(dxbc.len() + grown);
    patched.extend_from_slice(&dxbc[..at + 4]);
    patched.extend_from_slice(&((size + grown) as u32).to_le_bytes());
    patched.extend(out.iter().flat_map(|t| t.to_le_bytes()));
    patched.extend_from_slice(&dxbc[at + 8 + size..]);
    let total = patched.len() as u32;
    patched[24..28].copy_from_slice(&total.to_le_bytes());
    for (j, &o) in offsets.iter().enumerate() {
        if o > at {
            patched[32 + 4 * j..36 + 4 * j].copy_from_slice(&((o + grown) as u32).to_le_bytes());
        }
    }
    let sum = checksum(&patched[20..]);
    patched[4..20].copy_from_slice(&sum);
    Some(patched)
}

/// The register of `SV_Position` in the input signature of the container
/// `dxbc`, whose chunks start at `offsets`: an `ISGN` chunk, its element
/// count, then 24 bytes per element from its eighth byte, the system value
/// at +8 and the register at +16.
fn signature_position(dxbc: &[u8], offsets: &[usize]) -> Option<u32> {
    let u32_at = |at: usize| Some(u32::from_le_bytes(dxbc.get(at..at + 4)?.try_into().ok()?));
    let data = offsets.iter().find(|&&o| matches!(dxbc.get(o..o + 4), Some(b"ISGN")))? + 8;
    (0..u32_at(data)? as usize).map(|i| data + 8 + 24 * i).find(|&e| u32_at(e + 8) == Some(POSITION)).and_then(|e| u32_at(e + 16))
}

/// The DXBC checksum of the container bytes after it: MD5's block function
/// over `data`, whose last block holds the bit count first, then the rest
/// of the data and 0x80, and in its last word a quarter of the bit count
/// plus one; when the rest leaves no room, the 0x80-padded rest is a block
/// of its own and the counts go in one more.
fn checksum(data: &[u8]) -> [u8; 16] {
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let full = data.len() - data.len() % 64;
    for block in data[..full].as_chunks::<64>().0 {
        md5_block(&mut state, block);
    }
    let bits = (data.len() as u32).wrapping_mul(8);
    let rest = &data[full..];
    let mut block = [0u8; 64];
    if rest.len() >= 56 {
        block[..rest.len()].copy_from_slice(rest);
        block[rest.len()] = 0x80;
        md5_block(&mut state, &block);
        block = [0; 64];
        block[..4].copy_from_slice(&bits.to_le_bytes());
    } else {
        block[..4].copy_from_slice(&bits.to_le_bytes());
        block[4..4 + rest.len()].copy_from_slice(rest);
        block[4 + rest.len()] = 0x80;
    }
    block[60..].copy_from_slice(&((bits >> 2) | 1).to_le_bytes());
    md5_block(&mut state, &block);
    let mut out = [0u8; 16];
    for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *o = s.to_le_bytes();
    }
    out
}

/// MD5's compression function on one 64-byte block (RFC 1321).
fn md5_block(state: &mut [u32; 4], block: &[u8]) {
    const SHIFTS: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    let m: [u32; 16] = std::array::from_fn(|i| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap()));
    let [mut a, mut b, mut c, mut d] = *state;
    for i in 0..64 {
        let (f, g) = match i / 16 {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let k = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
        let f = f.wrapping_add(a).wrapping_add(k).wrapping_add(m[g]);
        (a, d, c) = (d, c, b);
        b = b.wrapping_add(f.rotate_left(SHIFTS[i / 16 * 4 + i % 4]));
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(v);
    }
}
