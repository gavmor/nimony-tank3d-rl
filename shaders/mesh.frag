#version 450

// SDL_gpu SPIR-V binding convention:
//   Fragment uniforms: set = 3, binding = 0

layout(location = 0) in vec3 vWPos;
layout(location = 1) in vec3 vNorm;
layout(location = 2) in vec3 vCol;
layout(location = 3) in float vEmissive;

layout(set = 3, binding = 0) uniform FragUBO {
    vec4 uCamPos;
    vec4 uFogCol;
};

layout(location = 0) out vec4 outColor;

void main() {
    vec3 L = normalize(vec3(0.45, 0.85, 0.35));
    float ndl = max(dot(normalize(vNorm), L), 0.0);
    float hemi = mix(0.42 + 0.58 * ndl, 1.0, vEmissive);
    vec3 col = vCol * hemi;

    float dist = length(vWPos - uCamPos.xyz);
    float fog = clamp((dist - 55.0) / 85.0, 0.0, 0.65);
    col = mix(col, uFogCol.rgb, fog);

    outColor = vec4(col, 1.0);
}
