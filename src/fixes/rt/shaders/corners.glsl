// The corners of the triangle a ray hit, for the shaders that take a hit's
// facet normal. Included, not compiled alone.

// Whether the hit's corners are read by a second ray, set for AMD's GPUs.
// AMD's driver (26.12.1, RDNA 2) reads a committed hit's triangle at the
// hit's offset in the structure the ray visited last, not in the one it
// hit: the corners are then another triangle's or zero, and an offset past
// the end of that structure's memory faults the GPU and loses the device.
// At a candidate the two are the same structure.
layout(constant_id = 31) const bool CORNERS_AT_CANDIDATE = false;

// The corners, in its mesh's space, of the triangle `q` committed to in
// `top`; `q`'s traversal is over. The second ray is `q`'s own, from `origin`
// along `dir`, over a short stretch about the hit, with every triangle a
// candidate, up to the one hit. The caller passes the two, as the same
// driver gives other values for a query's world ray once it has traversed.
// All zero, a triangle without area, if the ray does not meet it.
void cornersOf(rayQueryEXT q, accelerationStructureEXT top, vec3 origin, vec3 dir, out vec3 corner[3]) {
    if (!CORNERS_AT_CANDIDATE) {
        rayQueryGetIntersectionTriangleVertexPositionsEXT(q, true, corner);
        return;
    }
    corner = vec3[3](vec3(0.0), vec3(0.0), vec3(0.0));
    ivec3 hit = ivec3(rayQueryGetIntersectionInstanceIdEXT(q, true), rayQueryGetIntersectionGeometryIndexEXT(q, true), rayQueryGetIntersectionPrimitiveIndexEXT(q, true));
    float t = rayQueryGetIntersectionTEXT(q, true);
    float slack = 0.01 * t + 0.01;
    rayQueryEXT again;
    rayQueryInitializeEXT(again, top, gl_RayFlagsNoOpaqueEXT, 0xFFu, origin, max(t - slack, 0.0), dir, t + slack);
    while (rayQueryProceedEXT(again)) {
        if (ivec3(rayQueryGetIntersectionInstanceIdEXT(again, false), rayQueryGetIntersectionGeometryIndexEXT(again, false), rayQueryGetIntersectionPrimitiveIndexEXT(again, false)) == hit) {
            rayQueryGetIntersectionTriangleVertexPositionsEXT(again, false, corner);
            rayQueryTerminateEXT(again);
        }
    }
}
