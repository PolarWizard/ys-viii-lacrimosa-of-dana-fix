// What colours a ray's hit. Included after `colour.glsl`, not compiled
// alone.

// The frame's shading block, at the device address the push constants
// give. Directions and positions are in the traced scene's view space.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Shading {
    // 1 in all four once a frame gave the block's light; each record's
    // tint holds its own draw's light colour.
    vec4 light;
    // The direction to the light the game's shaders shade by.
    vec4 lightvec;
    // The direction to the sun its shadows are cast along, and the tangent
    // of its radius, 0 for no sun.
    vec4 sun;
    // The game's fog constants.
    vec4 fog[6];
    // The world height of a point p is dot(height.xyz, p) + height.w.
    vec4 height;
    // The colour table's device address; 0 for none.
    uvec2 colours;
    // How many of `lights` are set.
    uint lightCount;
    // 1 if `fog` is set.
    uint hasFog;
    // Per point light, its position and radius, then its colour and
    // falloff exponent.
    vec4 lights[128];
};
