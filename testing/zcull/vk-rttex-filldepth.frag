#version 450
layout(push_constant) uniform PC { vec4 p; } pc;
layout(depth_any) out float gl_FragDepth;
void main() { gl_FragDepth = pc.p.x; }
