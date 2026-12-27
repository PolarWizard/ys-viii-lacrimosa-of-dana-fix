// What the shaders that trace the scene share.
// Included, not compiled alone.

// The scene's instance mask bits: the static meshes, the skinned meshes'
// instance with the rigid meshes that move, and the leaves. The whole
// triangles of the first two block a ray; a leaf's are candidates a shader
// tests by the leaf's alpha.
const uint STATIC_INSTANCES = 0x01u;
const uint SKINNED_INSTANCES = 0x02u;
const uint LEAF_INSTANCES = 0x04u;
const uint SOLID_INSTANCES = STATIC_INSTANCES | SKINNED_INSTANCES;
// How far left an instance's bits are repeated while it stops the sun's rays.
const uint SUN_SHIFT = 4u;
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
