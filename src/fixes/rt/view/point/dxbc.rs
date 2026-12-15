//! A model pixel shader's bytecode, patched so its point-light loop skips
//! each light whose bit a per-pixel mask clears.
//!
//! # How it was found
//!
//! The game loads each shader from its `.shd` file, plain DXBC
//! (`XLibShd_LoadShader` 0x140009f00 reads it into a `shaderbuf` buffer kept
//! at table entry +0x38, its size at +0x40, and passes it unchanged to
//! `ID3D11Device::CreatePixelShader`). The no-shadow map shaders `23r_p`,
//! `120r_p` and `125r_p` are `ps_4_1` with one dynamically indexed cb0. Each
//! loops over the frame's point lights, whose count is cb0 +0x1c and whose
//! entries are two registers from cb0[10]:
//!
//! ```text
//! loop
//!   ige rB, rC, rN ; breakc_nz rB
//!   ishl rI, rC, l(1)
//!   add rD.xyz, -vP.xyz, cb0[rI + 10].xyz
//!   ...
//!   ge rT, dist, cb0[rI + 10].w
//!   if_nz rT ; iadd ; mov ; continue ; endif
//! ```
//!
//! `rC` counts the lights; the `ge` is the radius test, after which
//! `if_nz` skips the light. All three declare `SV_Position` with x and y,
//! use t0 to t3 at most, and use no input in the patch's place.
//!
//! # Why it works
//!
//! The patch declares `t<slot>` as a `uint` 2D texture and one temp more,
//! `rM`. Before `loop` it loads the mask's two words at the pixel into
//! `rM.xy` (`ftoi`, `mov`, `ld`). After the radius test it picks the word of
//! light `rC` (`ult`, `movc`), shifts the light's bit down (`ushr` uses the
//! low five bits of the count) and ORs "bit clear" into `rT`, so the game's
//! own `continue` skips a masked light. With every bit set, `rT` is what it
//! was and the shader computes what the game's does, bit for bit. Only the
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
const FTOI: u32 = 0x1b;
const GE: u32 = 0x1d;
const IEQ: u32 = 0x20;
const IF: u32 = 0x1f;
const IGE: u32 = 0x21;
const ISHL: u32 = 0x29;
const LD: u32 = 0x2d;
const LOOP: u32 = 0x30;
const CUSTOMDATA: u32 = 0x35;
const MOV: u32 = 0x36;
const MOVC: u32 = 0x37;
const OR: u32 = 0x3c;
const ULT: u32 = 0x4f;
const USHR: u32 = 0x55;
const DCL_RESOURCE: u32 = 0x58;
const DCL_INPUT_PS_SIV: u32 = 0x64;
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

/// The shader with its light loop masked by a `uint` 2D texture at
/// `t<slot>`, read at the pixel: light i is skipped where bit i of the
/// texel's two words (x the lights 0-31, y 32-63) is clear. None when the
/// bytecode is not a container whose shader has the light loop above.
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
    let resources = instructions.iter().rposition(|&(code, ..)| code == DCL_RESOURCE).unwrap_or_else(|| temps.saturating_sub(1));
    let position = instructions.iter().find_map(|&(code, start, len)| {
        let t = &tokens[start..start + len];
        (code == DCL_INPUT_PS_SIV && len == 4 && t[3] == POSITION && (t[1] >> 12) & 0xff == 1 && (t[1] >> 4) & 3 == 3).then(|| t[2])
    })?;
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
    let (_, ge) = at_op(test)?;
    let (rt, ct) = temp_component(&ge[1..])?;
    let (rc, cc) = counter;

    let declare = op(DCL_RESOURCE | 3 << 11, &[0x0010_7000, slot, 0x4444]);
    let load = [
        op(FTOI, &[dst(m, 0x3), [0x0010_1006 | 0x04 << 4, position]].concat()),
        op(MOV, &[&dst(m, 0xc)[..], &[0x0000_4002, 0, 0, 0, 0]].concat()),
        op(LD, &[dst(m, 0x3), swizzled(m, 0xe4), [0x0010_7006 | 0xe4 << 4, slot]].concat()),
    ]
    .concat();
    let skip = [
        op(ULT, &[dst(m, 4), one(rc, cc), imm(32)].concat()),
        op(MOVC, &[dst(m, 4), one(m, 2), one(m, 0), one(m, 1)].concat()),
        op(USHR, &[dst(m, 4), one(m, 2), one(rc, cc)].concat()),
        op(AND, &[dst(m, 4), one(m, 2), imm(1)].concat()),
        op(IEQ, &[dst(m, 4), one(m, 2), imm(0)].concat()),
        op(OR, &[dst(rt, 1 << ct), one(rt, ct), one(m, 2)].concat()),
    ]
    .concat();

    let mut out: Vec<u32> = tokens[..2].to_vec();
    for (n, &(_, s, len)) in instructions.iter().enumerate() {
        if n == start {
            out.extend_from_slice(&load);
        }
        if n == temps {
            out.extend_from_slice(&[tokens[s], m + 1]);
        } else {
            out.extend_from_slice(&tokens[s..s + len]);
        }
        if n == resources {
            out.extend_from_slice(&declare);
        }
        if n == test {
            out.extend_from_slice(&skip);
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
