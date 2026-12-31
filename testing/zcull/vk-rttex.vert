#version 450
layout(push_constant) uniform PC { vec4 p; } pc;
layout(location=0) out vec2 vuv;
void main() {
    vec2 q = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    vuv = q;
    gl_Position = vec4(q * 2.0 - 1.0, 0.0, 1.0);
}
