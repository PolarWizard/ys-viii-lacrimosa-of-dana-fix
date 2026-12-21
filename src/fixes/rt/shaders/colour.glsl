// The colour table, read where a ray's hit is coloured: per texture an
// entry of COLOUR_SIZE x COLOUR_SIZE words of red, green, blue and alpha, a
// byte each, row by row. Included after `leaf.glsl`, which declares Words,
// not compiled alone.
const int COLOUR_SIZE = 128;
// In a record, in place of an entry: no texture.
const uint NO_COLOUR = 0xffffu;

// Point i of an axis of n under mode m, as a record's `bits` hold it: 0
// repeats, 1 mirrors, else clamps. Within 0 to n - 1 for every i.
int addressed(int i, int n, uint m) {
    if (m == 0u) {
        return ((i % n) + n) % n;
    }
    if (m == 1u) {
        int k = ((i % (2 * n)) + 2 * n) % (2 * n);
        return k < n ? k : 2 * n - 1 - k;
    }
    return clamp(i, 0, n - 1);
}

// The colour and alpha of entry `entry` of the table at `table` at texture
// coordinates uv, blended among the four points round them; the low four
// bits of `modes` are the U axis's mode, then the V axis's.
vec4 colourAt(uvec2 table, uint entry, uint modes, vec2 uv) {
    vec2 at = uv * float(COLOUR_SIZE) - 0.5;
    // Coordinates past what an int holds, or not a number, still give a
    // point: the clamp holds them where `addressed` takes any int.
    vec2 low = clamp(floor(at), -1.0e9, 1.0e9);
    ivec2 base = ivec2(low);
    vec2 f = clamp(at - low, 0.0, 1.0);
    uint first = entry * uint(COLOUR_SIZE * COLOUR_SIZE);
    vec4 c[4];
    for (int k = 0; k < 4; k++) {
        int x = addressed(base.x + (k & 1), COLOUR_SIZE, modes & 3u);
        int y = addressed(base.y + (k >> 1), COLOUR_SIZE, (modes >> 2u) & 3u);
        c[k] = unpackUnorm4x8(Words(table).w[first + uint(y * COLOUR_SIZE + x)]);
    }
    return mix(mix(c[0], c[1], f.x), mix(c[2], c[3], f.x), f.y);
}

// The most points across that colourOver's places spread over.
const float COLOUR_SPAN = 8.0;

// colourAt's colour as a ray reads it whose footprint is `width` of the
// texture coordinates across: the table holds each texture at one size, so
// a footprint wider than its points takes the mean of 4 x 4 places spread
// over it, each blended as colourAt blends, over at most COLOUR_SPAN
// points. Read at one place, a texture's detail finer than the footprint
// flickers from pixel to pixel and frame to frame.
vec4 colourOver(uvec2 table, uint entry, uint modes, vec2 uv, float width) {
    // Less the point the blend itself covers; a width that is not a number
    // reads one place.
    float span = min(width * float(COLOUR_SIZE) - 1.0, COLOUR_SPAN);
    if (!(span > 0.0)) {
        return colourAt(table, entry, modes, uv);
    }
    vec4 sum = vec4(0.0);
    for (int k = 0; k < 16; k++) {
        sum += colourAt(table, entry, modes, uv + (vec2(k & 3, k >> 2) - 1.5) * span / (4.0 * float(COLOUR_SIZE)));
    }
    return sum / 16.0;
}
