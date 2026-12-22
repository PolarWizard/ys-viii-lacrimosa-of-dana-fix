#version 460

// Draws the groups of 8x8 pixels the water shader found water in over the
// scene colour, two triangles each.
layout(binding = 4, rgba8) uniform readonly image2D reflected;
// As in the water shader.
layout(binding = 9) readonly buffer Tiles {
    uint arguments[8];
    uint tiles[];
};

// The start of the water shader's block.
layout(push_constant) uniform Params {
    mat4 unused[3];
    // The pixels traced: origin and size.
    ivec4 rect;
};

const ivec2 CORNERS[6] = ivec2[6](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(0, 1), ivec2(1, 0), ivec2(1, 1));

void main() {
    uint group = tiles[tiles.length() / 5 + gl_VertexIndex / 6];
    ivec2 at = rect.xy + 8 * (ivec2(group & 0xffffu, group >> 16u) + CORNERS[gl_VertexIndex % 6]);
    gl_Position = vec4(2.0 * vec2(at) / vec2(imageSize(reflected)) - 1.0, 0.0, 1.0);
}
