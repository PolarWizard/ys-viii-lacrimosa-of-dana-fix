// The scene's leaves, for the shaders whose rays test them: cards cut out by
// their texture's alpha, in instances with their own mask bit whose
// triangles a ray gets as candidates. Included, not compiled alone.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint w[]; };
struct Leaf {
    // The mesh's vertices, 22 words each with the colour at word 10 and the
    // texture coordinates at words 12 and 13, and its indices.
    uvec2 vertices;
    uvec2 indices;
    // The texture's alpha: a byte per point of a grid, four to a word, each
    // row starting a new word; and the grid's width, and height << 16. A
    // zero address is a leaf solid all over.
    uvec2 alpha;
    uint size;
    // Whether the game draws the leaf with its back faces culled.
    uint oneSided;
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Leaves { Leaf l[]; };

// The instance mask bits of the static and skinned instances, whose whole
// triangles block a ray, and of the leaves.
const uint SOLID_INSTANCES = 0x03u;
const uint LEAF_INSTANCES = 0x04u;
// The alpha from which a leaf blocks a ray: with it a traced leaf's outline
// lies just inside the one the game draws. At a half it lies one to two
// texels outside it, which closes the gaps between a canopy's leaves.
const float LEAF_SOLID = 0.9;
// How much nearer the sun than it is the game draws grass into its shadow
// map, at most, along a ray toward the sun.
const float MAP_PUSH = 0.2;

// A leaf's alpha, its texture's times its vertex colour's, where a ray
// crosses `triangle` of the instance with custom index `instance` at
// barycentrics `b`; `records` is the device address of the scene's leaf
// records, one per leaf instance at its custom index.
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
    // The nearest point of the grid, the texture repeating; the clamp also
    // holds a coordinate that is not a number inside the entry.
    ivec2 size = ivec2(leaf.size & 0xffffu, leaf.size >> 16u);
    ivec2 p = clamp(ivec2(fract(uv) * vec2(size)), ivec2(0), size - 1);
    uint word = Words(leaf.alpha).w[p.y * ((size.x + 3) / 4) + p.x / 4];
    return alpha * float((word >> (8 * (p.x & 3))) & 0xffu) / (255.0 * 255.0);
}
