#version 450
layout(push_constant) uniform PC { vec4 p; } pc;
layout(location=0) out vec4 o;
void main() { o = vec4(pc.p.x, pc.p.y, pc.p.z, pc.p.w); }
