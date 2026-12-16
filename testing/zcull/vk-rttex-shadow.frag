#version 450
layout(binding=0) uniform sampler2DShadow tex;
layout(location=0) in vec2 vuv;
layout(location=0) out vec4 o;
void main() { float s = texture(tex, vec3(vuv, 0.5)); o = vec4(s, s, s, 1.0); }
