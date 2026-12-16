#version 450
layout(binding=0) uniform sampler2D tex;
layout(location=0) in vec2 vuv;
layout(location=0) out vec4 o;
void main() { o = textureGather(tex, vuv, 0); }
