// What colours a ray's hit. Included after `colour.glsl` and the
// declaration of `scene`, the top level its rays to the sun go into; not
// compiled alone.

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

// A colour as the eye sees it through the game's fog, and the share of it
// kept: two fogs, each growing with the view depth viewZ, blended by the
// world height worldZ, as the game's vertex shaders do it. Its fog volumes
// and the glow it adds to bright colours are left out.
vec3 fogged(Shading f, vec3 c, float viewZ, float worldZ, out float kept) {
    kept = 1.0;
    if (f.hasFog == 0u || f.fog[0].w == 0.0) {
        return c;
    }
    vec2 through;
    for (int i = 0; i < 2; i++) {
        float s = pow(max(clamp((viewZ - f.fog[i].y) * f.fog[i].x, 0.0, 1.0), 1.0e-6), f.fog[i].z);
        through[i] = mix(f.fog[2 + i].y, f.fog[2 + i].x, s);
    }
    // One fog where the two heights are not apart.
    float span = f.fog[3].z - f.fog[2].z;
    float h = span > 0.001 ? clamp((worldZ - f.fog[2].z) / span, 0.0, 1.0) : 0.0;
    kept = mix(through.x, through.y, h);
    return c * kept + (1.0 - kept) * mix(f.fog[4].rgb, f.fog[5].rgb, h);
}

// Whether the sun reaches p along `toward`. The first blocker ends the
// ray; a leaf blocks where its alpha is solid, and a one-sided leaf whose
// front the ray meets does not, as the game's shadow pass culls it. The
// shader that includes this declares `scene`.
bool sunOpen(uvec2 records, vec3 p, vec3 toward) {
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsTerminateOnFirstHitEXT, (SOLID_INSTANCES | LEAF_INSTANCES) << SUN_SHIFT, p, 0.0, toward, 1.0e4);
    while (rayQueryProceedEXT(q)) {
        int i = rayQueryGetIntersectionInstanceCustomIndexEXT(q, false);
        if (Leaves(records).l[i].oneSided != 0u && rayQueryGetIntersectionFrontFaceEXT(q, false)) {
            continue;
        }
        if (leafAlpha(records, i, rayQueryGetIntersectionPrimitiveIndexEXT(q, false), rayQueryGetIntersectionBarycentricsEXT(q, false)) >= LEAF_SOLID) {
            rayQueryConfirmIntersectionEXT(q);
        }
    }
    return rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

// What shadeHit gives back: bits 0 to 7 of `flags` are byte 3 of the
// record's `shade`, then these.
// `colour` holds the surface's colour.
const uint HIT_SHADED = 0x100u;
// Its ray to the sun was blocked.
const uint HIT_SUN_BLOCKED = 0x200u;
// The record is a leaf's.
const uint HIT_LEAF = 0x400u;
struct Shaded {
    // As the game draws it, fogged as the eye sees the hit.
    vec3 colour;
    // The share of it the fog keeps.
    float fog;
    uint flags;
};

// The colour the game gives the surface a ray met at p, coming along
// `dir`, on `triangle` of the instance with custom index `instance` placed
// by `place`, at barycentrics b, `front` if on the side its winding calls
// front; all in the scene's view space. The texture's colour, with the
// second layer's by its alpha and the vertices' mask, times the vertices'
// colour and the draw's tint and light; darkened to the colour its shadows
// keep by how far the surface turns from the light, or wholly where a ray
// to the sun is blocked, on surfaces the game's shadow map darkens; plus
// the vertices' second colour; then the fog. The normal is the vertices',
// placed by the matrix's own rows as the game places it, on the winding's
// front side. No point lights, highlights, rim light or normal maps.
// HIT_SHADED stays clear for the characters, a record with no material, no
// kept vertices or no colour in the table, a family the water leaves out
// (with `gated`), and the back of a one-sided surface: the game culls it,
// so what it shows there lies behind.
Shaded shadeHit(uvec2 records, uvec2 shading, int instance, int triangle, vec2 b, bool front, mat4x3 place, vec3 p, vec3 dir, bool gated) {
    Shaded s = Shaded(vec3(0.0), 1.0, 0u);
    Leaf rec;
    if (records == uvec2(0u) || shading == uvec2(0u) || !recordOf(records, instance, rec)) {
        return s;
    }
    Shading f = Shading(shading);
    s.flags = rec.shade >> FAMILY_SHIFT | (rec.alpha != uvec2(0u) ? HIT_LEAF : 0u);
    uint family = (rec.shade >> FAMILY_SHIFT) & FAMILY_MASK;
    uint first = rec.colours & 0xffffu, second = rec.colours >> 16u, modes = (rec.bits >> 16u) & 0xffu;
    if (family == 0u || rec.vertices == uvec2(0u) || f.colours == uvec2(0u) || f.light.w == 0.0 || first == NO_COLOUR
        || gated && (rec.shade & WATER_SHADES) == 0u || !front && rec.oneSided != 0u) {
        return s;
    }
    Surface c = hitSurface(rec, triangle, b);
    vec3 tint = vec3(rec.tint & 0xffu, (rec.tint >> 8u) & 0xffu, (rec.tint >> 16u) & 0xffu) / float(TINT_ONE);
    vec4 add = vec4(rec.add[0], rec.add[1]);
    bool scrolls = (rec.shade & SCROLLS) != 0u;

    vec4 c1 = scrolls ? c.colour1 : min(c.colour1 + add, 1.0);
    vec3 tex = colourAt(f.colours, first, modes, c.uv0 + (scrolls ? add.xy : vec2(0.0))).rgb;
    if (second != NO_COLOUR) {
        vec4 layer = colourAt(f.colours, second, modes >> 4u, c.uv1 + (scrolls ? add.zw : vec2(0.0)));
        tex = mix(tex, layer.rgb, layer.a * c1.w);
    }
    vec3 lit = tex * c.colour0.rgb * tint * f.light.rgb;

    vec3 corner[3];
    hitCorners(rec, triangle, corner);
    vec3 face = normalize(facet(place, corner));
    if ((dot(face, dir) > 0.0) == front) {
        face = -face;
    }
    vec3 n = mat3(place) * c.normal;
    n = dot(n, n) > 0.0 ? normalize(n) : face;
    if (dot(n, face) < 0.0) {
        n = -n;
    }
    // How far the shade wraps round: the plain family squares it, the
    // others raise it to their material's exponent.
    float away = 1.0 - dot(n, normalize(f.lightvec.xyz));
    float shade = family == FAMILY_BASIC ? min(away, 1.0) * min(away, 1.0) : pow(clamp(away, 0.0, 1.0), max(float(rec.bits & 0xffffu) / 256.0, 0.001));

    // No ray where the surface is in full shade already, or where the side
    // the ray met grazes the sun or has its back to it, which keeps the sun
    // as the game's shadow map does there.
    vec3 met = front ? face : -face;
    if ((rec.shade & UNSHADOWED) == 0u && f.sun.w > 0.0 && shade < 0.999 && dot(met, f.sun.xyz) >= 0.1
            && !sunOpen(records, p + met * (0.02 + 0.002 * length(p)), f.sun.xyz)) {
        shade = 1.0;
        s.flags |= HIT_SUN_BLOCKED;
    }
    vec3 colour = min(mix(lit, lit * unpackUnorm4x8(rec.shade).rgb, shade) + c1.rgb, 1.0);
    s.colour = fogged(f, colour, p.z, dot(f.height.xyz, p) + f.height.w, s.fog);
    s.flags |= HIT_SHADED;
    return s;
}
