#version 450
layout(binding=0) uniform sampler2D tex;
layout(push_constant) uniform PC { vec4 p; } pc;
layout(location=0) in vec2 vuv;
layout(location=0) out vec4 o;
void main() { o = textureLod(tex, vuv, pc.p.x); }
