#version 460

// The water shader's output at the pixel drawn.
layout(binding = 4, rgba8) uniform readonly image2D reflected;
layout(location = 0) out vec4 colour;

void main() {
    colour = imageLoad(reflected, ivec2(gl_FragCoord.xy));
}
