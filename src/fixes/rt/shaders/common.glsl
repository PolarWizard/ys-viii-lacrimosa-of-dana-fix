// What the shaders that trace the scene and the occlusion's passes share.
// Included, not compiled alone.

// The scene's instance mask bits: the static meshes, the skinned meshes'
// instance and the leaves. The whole triangles of the first two block a
// ray; a leaf's are candidates a shader tests by the leaf's alpha.
const uint STATIC_INSTANCES = 0x01u;
const uint SKINNED_INSTANCES = 0x02u;
const uint LEAF_INSTANCES = 0x04u;
const uint SOLID_INSTANCES = STATIC_INSTANCES | SKINNED_INSTANCES;
// How far left an instance's bit is repeated while it stops the sun's rays.
const uint SUN_SHIFT = 3u;
// The custom index bit of the skinned meshes' instance.
const uint SKINNED_INDEX = 0x800000u;

// The NDC of pixel px's centre in a target of `size` pixels.
vec2 ndcOf(ivec2 px, ivec2 size) {
    return (2.0 * (vec2(px) + 0.5) / vec2(size) - 1.0) * vec2(1.0, -1.0);
}

// Whether depth z is the sky's: at either end of the depth range.
bool isSky(float z) {
    return z <= 0.0 || z >= 1.0;
}

// The normal, not of unit length, of the triangle with corners p in its
// mesh's space, in the space `place` puts the mesh in: the cross product of
// its edges as placed. The mesh's own normal times the matrix is the same
// direction only while the matrix scales every axis alike; scaled unevenly,
// it leans toward the axis stretched most. A placement that mirrors turns
// the normal round, so a caller turns it to face its ray.
vec3 facet(mat4x3 place, vec3 p[3]) {
    mat3 m = mat3(place);
    return cross(m * (p[1] - p[0]), m * (p[2] - p[0]));
}

// The reflections' recall is a grid over all world directions, azimuth
// about world up across it and elevation up it: where in it unit world
// direction d lies, 0 to 1 each way, and the direction at uv.
vec2 recallUv(vec3 d) {
    return vec2(fract(atan(d.y, d.x) / 6.2831853), asin(clamp(d.z, -1.0, 1.0)) / 3.1415927 + 0.5);
}

vec3 recallDir(vec2 uv) {
    vec2 angle = uv * vec2(6.2831853, 3.1415927) - vec2(0.0, 1.5707963);
    return vec3(cos(angle.y) * vec2(cos(angle.x), sin(angle.x)), sin(angle.y));
}

#ifdef OCCLUSION
// The push constants of the occlusion's passes and the debug view.
layout(push_constant) uniform Params {
    // The game's projection, row-vector, which GLSL's column-major mat4
    // reads as its transpose, so clip = proj * view position here; and its
    // inverse, read the same way.
    mat4 proj;
    mat4 unproject;
    // Current clip position (NDC and depth) to the previous frame's clip
    // position.
    mat4 reproject;
    // How far an occluder counts, in view-space units.
    float radius;
    // HBAO+'s occlusion scale.
    float strength;
    // 1 if the previous frame's average is of the frame just before.
    uint history;
    // For the test harness: 1 shows the occlusion alone, 2 how many frames
    // it averages, 3 the points the traced scene holds, 4 HBAO+'s occlusion
    // alone, 5 the normals target's blue.
    uint show;
    // The frame's number, which turns the rays' directions.
    uint frame;
    // 1 if HBAO+ ran on the target, for the points the traced scene does not
    // hold; 0 if the target is as before it.
    uint hbao;
    // For the test harness: bit 0 casts all four rays at every point.
    uint full;
    // How many of the depth buffer's pixels each occlusion pixel spans, each
    // way: 2.
    uint scale;
    // 1 if the normals target's blue holds the fog's share.
    uint fog;
    // The device address of the scene's leaf records.
    layout(offset = 232) uvec2 records;
};

// A point's average in the previous frame, from `previous`, the filter
// pass's output then: the open share and the frames it holds, each times
// the weight kept, and that weight; `wasMoving` is 1 if a skinned mesh was
// on or near any pixel kept. The point, at the depth buffer's pixel dp of
// dsize with depth z and view depth viewDepth, is moved into that frame's
// view; of the four pixels around it there, those at its depth are kept,
// within `slope`, the surface's change in view depth over one of them, as
// the point falls between them. The point goes in at w = 1, so the previous
// clip w is its view depth then over its view depth now.
vec3 lastAverage(sampler2D previous, ivec2 dp, ivec2 dsize, float z, float viewDepth, float slope, out float wasMoving) {
    vec4 then = reproject * vec4(ndcOf(dp, dsize), z, 1.0);
    vec2 uv = then.xy / then.w * vec2(0.5, -0.5) + 0.5;
    // The previous frame's pixel q holds the depth buffer's pixel scale * q.
    vec2 at = (uv * vec2(dsize) - 0.5) / float(scale);
    ivec2 base = ivec2(floor(at));
    vec2 f = at - vec2(base);
    ivec2 size = textureSize(previous, 0);
    vec3 kept = vec3(0.0);
    wasMoving = 0.0;
    for (int k = 0; k < 4; k++) {
        ivec2 q = base + ivec2(k & 1, k >> 1);
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
            continue;
        }
        vec4 old = texelFetch(previous, q, 0);
        if (then.w > 0.0 && old.b > 0.0 && abs(old.g - then.w * viewDepth) < 0.03 * old.g + 0.05 + slope) {
            float w = ((k & 1) == 1 ? f.x : 1.0 - f.x) * ((k >> 1) == 1 ? f.y : 1.0 - f.y);
            kept += vec3(old.r, old.b, 1.0) * w;
            wasMoving = max(wasMoving, old.a);
        }
    }
    return kept;
}
#endif
