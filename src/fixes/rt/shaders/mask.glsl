// What the shadow mask's trace and blur passes share: their push constants,
// the game's shadow map and how the receivers' shaders read it. Included,
// not compiled alone.

layout(binding = 2) uniform sampler2D shadowMap;

// Matrices are the game's row-vector ones, which GLSL's column-major mat4
// reads as their transposes, so a point p maps as m * p here.
layout(push_constant) uniform Params {
    // NDC and depth of the camera drawing to the scene's space, the view
    // space the scene was built in.
    mat4 unproject;
    // The scene's space to the shadow map's UV and depth.
    mat4 toShadow;
    // Toward the sun, in the scene's space; w the penumbra's width in
    // samples per unit of blocker distance at unit view depth.
    vec4 light;
    // The eye, in the scene's space; w how much nearer the sun, in the
    // shadow map's depth before the divide, the game reads the map for a
    // point on a character.
    vec4 eye;
    // Unused, the width and height of the game's target in pixels, and the
    // receivers' shadow filter value (float bits).
    uvec4 info;
    // The device address of the scene's leaf records, one per leaf instance
    // at its custom index; zero keeps the leaves out of the rays.
    uvec2 records;
    // The device address of the skinned geometries' groups; zero leaves the
    // characters' samples out.
    uvec2 groups;
};

// The widest spiral filter value the shadow map is read with, for the
// casters only it holds: a radius of 3.2 of its texels, against the 8 of
// the game's widest setting, 10.
const float FOREIGN = 4.0;

// The direction of the eye's ray through `ndc`, in the scene's space.
vec3 rayDir(vec2 ndc) {
    vec4 ahead = unproject * vec4(ndc, 0.5, 1.0);
    return normalize(ahead.xyz / ahead.w - eye.xyz);
}

// How many of the four texels around uv occlude depth z; adds to held the
// tap's offset and their depths, times that count, and the count.
float occluding(vec2 uv, float z, vec2 offset, inout vec4 held) {
    vec4 texels = textureGather(shadowMap, uv, 0);
    vec4 occluders = vec4(greaterThanEqual(vec4(z), texels));
    float count = dot(occluders, vec4(1.0));
    held += vec4(offset * count, dot(occluders, texels), count);
    return count;
}

// The share of the point the game's shadow map leaves lit, as the
// receivers' pixel shaders work it out: occluded where z - 0.0005 >= texel,
// faded out within 0.05 of the map's edges; filter 0 gathers once, 1 five
// times a texel apart, larger values 16 times on a spiral that widens with
// the value, capped at FOREIGN, which they turn per pixel by interleaved
// gradient noise and this does not, so the share is smooth across the
// screen for the blur. s is the point in the map; held the occluding
// texels' mean offset from it and mean depth, and their count. The point is
// tested `lift` nearer the sun in the map's depth before the divide.
float mapLit(vec3 hit, float lift, out vec3 s, out vec4 held) {
    vec4 shadow = toShadow * vec4(hit, 1.0);
    s = shadow.xyz / shadow.w;
    held = vec4(0.0);
    vec2 fade = clamp(10.0 * (0.5 - abs(s.xy - 0.5)), 0.0, 0.5);
    float z = s.z - 0.0005 - lift / shadow.w;
    float filterValue = uintBitsToFloat(info.w);
    float occluded = 0.0;
    if (filterValue == 0.0) {
        occluded = occluding(s.xy, z, vec2(0.0), held);
    } else if (filterValue == 1.0) {
        float d = 1.0 / float(textureSize(shadowMap, 0).x);
        occluded = 0.2 * (occluding(s.xy, z, vec2(0.0), held) + occluding(s.xy + vec2(-d, -d), z, vec2(-d, -d), held)
            + occluding(s.xy + vec2(-d, d), z, vec2(-d, d), held) + occluding(s.xy + vec2(d, -d), z, vec2(d, -d), held)
            + occluding(s.xy + vec2(d, d), z, vec2(d, d), held));
    } else {
        float radius = 0.000033 * min(filterValue, FOREIGN);
        for (int i = 0; i < 16; i++) {
            float a = float(i) * 2.4;
            vec2 offset = radius * 3.0 * 0.25 * sqrt(float(i) + 0.5) * vec2(cos(a), sin(a));
            occluded += occluding(s.xy + offset, z, offset, held);
        }
        occluded *= 0.0625;
    }
    if (held.w > 0.0) {
        held.xyz /= held.w;
    }
    return 1.0 - occluded * fade.x * fade.y;
}
