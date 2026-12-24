// The scene's records, one per static or leaf instance at its custom index,
// and what the shaders read through them: the surface at a hit, from the
// mesh's kept vertices, and the leaves' alpha. Leaves are cards cut out by
// their texture's alpha, in instances with their own mask bit whose
// triangles a ray gets as candidates. Included after `common.glsl`, not
// compiled alone.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint w[]; };
struct Leaf {
    // The mesh's kept vertices, 22 words each, and its indices; zero where
    // the mesh has no copy. A vertex holds its position at words 0 to 2,
    // what its normal is scaled by at word 3, that normal at word 8 (four
    // signed bytes), two colours at words 10 and 11 (four bytes each, red
    // first) and two pairs of texture coordinates at words 12 and 13 and at
    // 16 and 17.
    uvec2 vertices;
    uvec2 indices;
    // A leaf's texture's alpha: a byte per point of a grid, four to a word,
    // each row starting a new word; and the grid's width, and height << 16.
    // A zero address is a static mesh, or a leaf solid all over.
    uvec2 alpha;
    uint size;
    // Whether the game draws it with its back faces culled.
    uint oneSided;
    // Its colour textures as places in a table of them, the first in bits
    // 0 to 15 and the second layer's above; 0xffff is none.
    uint colours;
    // The draw's tint times its light's colour, three bytes of TINT_ONE
    // to 1, and its alpha, a byte of 0 to 1.
    uint tint;
    // Bytes 0 to 2 the colour its shadows keep; byte 3 what shades it, the
    // bits below.
    uint shade;
    // Bits 0 to 15 the exponent of the light's falloff across the surface,
    // times 256; bits 16 to 23 how the colour textures repeat, two bits
    // per axis, the first's, which holds a leaf's alpha, lowest: 0 repeats,
    // 1 mirrors, 2 clamps; bits 24 to 31 how bright its highlight is, a byte
    // of 0 to 1.
    uint bits;
    // What the draw adds to the vertices' second colour, or to their
    // texture coordinates where SCROLLS is set.
    vec2 add[2];
    // The colour of the light its rim catches, three bytes of 0 to 1, then
    // the exponent of its highlight.
    uint rim;
    // Bits 0 to 5 the exponent of how far the rim's light reaches in, times
    // 4; bits 6 to 9 the share of the highlight a shadow leaves, times 15;
    // then the two normal maps' places in the colour table, eleven bits
    // each, NO_GLEAM for none.
    uint gloss;
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Leaves { Leaf l[]; };

// In `gloss`, in place of an entry: no normal map.
const uint NO_GLEAM = 0x7ffu;
// The byte that holds 1 in a tint's first three.
const uint TINT_ONE = 128u;
// Byte 3 of `shade`. The family of the draw's pixel shader: 0 none that a
// hit is shaded by, 1 the plain one, 2 to 9 the three-material ones.
const uint FAMILY_SHIFT = 24u, FAMILY_MASK = 15u, FAMILY_BASIC = 1u;
// The game draws it without its shadow map's term.
const uint UNSHADOWED = 0x10000000u;
// `add` moves the texture coordinates.
const uint SCROLLS = 0x20000000u;

// The record of the instance with custom index `instance` among `records`;
// false for the characters' instance, whose index is a flag and no place in
// the records.
bool recordOf(uvec2 records, int instance, out Leaf rec) {
    if ((uint(instance) & SKINNED_INDEX) != 0u) {
        return false;
    }
    rec = Leaves(records).l[instance];
    return true;
}

// The first word of each corner of `triangle` in the record's vertices.
uvec3 cornerWords(Leaf rec, int triangle) {
    uint at = 3u * uint(triangle);
    Words ix = Words(rec.indices);
    return 22u * uvec3(ix.w[at], ix.w[at + 1u], ix.w[at + 2u]);
}

// The corners of `triangle` as the kept vertices hold them, in the mesh's
// space.
void hitCorners(Leaf rec, int triangle, out vec3 p[3]) {
    uvec3 at = cornerWords(rec, triangle);
    Words v = Words(rec.vertices);
    for (int k = 0; k < 3; k++) {
        p[k] = uintBitsToFloat(uvec3(v.w[at[k]], v.w[at[k] + 1u], v.w[at[k] + 2u]));
    }
}

// How far the first texture coordinates move per unit of length across
// `triangle`, whose corners placed in the scene are p: the root of its area
// in them over its area in the scene; 0 for a triangle with no area there.
float uvPerLength(Leaf rec, int triangle, vec3 p[3]) {
    uvec3 at = cornerWords(rec, triangle);
    Words v = Words(rec.vertices);
    vec2 uv[3];
    for (int k = 0; k < 3; k++) {
        uv[k] = uintBitsToFloat(uvec2(v.w[at[k] + 12u], v.w[at[k] + 13u]));
    }
    vec2 a = uv[1] - uv[0], b = uv[2] - uv[0];
    float area = length(cross(p[1] - p[0], p[2] - p[0]));
    return area > 0.0 ? sqrt(abs(a.x * b.y - a.y * b.x) / area) : 0.0;
}

// The surface at barycentrics b of `triangle`, from the record's kept
// vertices: both pairs of texture coordinates, both colours, and the
// normal, in the mesh's space and not of unit length.
struct Surface {
    vec2 uv0;
    vec2 uv1;
    vec4 colour0;
    vec4 colour1;
    vec3 normal;
};

Surface hitSurface(Leaf rec, int triangle, vec2 b) {
    vec3 weight = vec3(1.0 - b.x - b.y, b.x, b.y);
    uvec3 at = cornerWords(rec, triangle);
    Words v = Words(rec.vertices);
    Surface s = Surface(vec2(0.0), vec2(0.0), vec4(0.0), vec4(0.0), vec3(0.0));
    for (int k = 0; k < 3; k++) {
        uint a = at[k];
        s.normal += weight[k] * uintBitsToFloat(v.w[a + 3u]) * unpackSnorm4x8(v.w[a + 8u]).xyz;
        s.colour0 += weight[k] * unpackUnorm4x8(v.w[a + 10u]);
        s.colour1 += weight[k] * unpackUnorm4x8(v.w[a + 11u]);
        s.uv0 += weight[k] * uintBitsToFloat(uvec2(v.w[a + 12u], v.w[a + 13u]));
        s.uv1 += weight[k] * uintBitsToFloat(uvec2(v.w[a + 16u], v.w[a + 17u]));
    }
    return s;
}

// The alpha from which a leaf blocks a ray: with it a traced leaf's outline
// lies just inside the one the game draws. At a half it lies one to two
// texels outside it, which closes the gaps between a canopy's leaves.
const float LEAF_SOLID = 0.9;
// How much nearer the sun than it is the game draws grass into its shadow
// map, at most, along a ray toward the sun.
const float MAP_PUSH = 0.2;

// Where in a texture, 0 to 1, its coordinate x along an axis lies whose
// mode is the low two bits of m, as a record's `bits` hold it.
float within(float x, uint m) {
    m &= 3u;
    return m == 0u ? fract(x) : m == 1u ? 1.0 - abs(2.0 * fract(0.5 * x) - 1.0) : clamp(x, 0.0, 1.0);
}

// A leaf's alpha, its texture's times its vertex colour's, where a ray
// crosses `triangle` of the instance with custom index `instance` at
// barycentrics `b`; `records` is the device address of the scene's
// records.
float leafAlpha(uvec2 records, int instance, int triangle, vec2 b) {
    Leaf leaf = Leaves(records).l[instance];
    if (leaf.alpha == uvec2(0u)) {
        return 1.0;
    }
    vec3 weight = vec3(1.0 - b.x - b.y, b.x, b.y);
    vec2 uv = vec2(0.0);
    float alpha = 0.0;
    for (uint k = 0u; k < 3u; k++) {
        uint at = 22u * Words(leaf.indices).w[3u * uint(triangle) + k];
        uv += weight[k] * uintBitsToFloat(uvec2(Words(leaf.vertices).w[at + 12u], Words(leaf.vertices).w[at + 13u]));
        alpha += weight[k] * float(Words(leaf.vertices).w[at + 10u] >> 24u);
    }
    // The nearest point of the grid; the clamp also holds a coordinate that
    // is not a number inside the entry.
    ivec2 size = ivec2(leaf.size & 0xffffu, leaf.size >> 16u);
    uv = vec2(within(uv.x, leaf.bits >> 16u), within(uv.y, leaf.bits >> 18u));
    ivec2 p = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
    uint word = Words(leaf.alpha).w[p.y * ((size.x + 3) / 4) + p.x / 4];
    return alpha * float((word >> (8 * (p.x & 3))) & 0xffu) / (255.0 * 255.0);
}
