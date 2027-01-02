#version 450

// SDL_gpu SPIR-V binding convention:
//   Fragment samplers: set = 2, binding = 0
//   Fragment uniforms: set = 3, binding = 0

layout(location = 0) in vec3 vWPos;
layout(location = 1) in vec3 vNorm;
layout(location = 2) in vec3 vCol;
layout(location = 3) in float vEmissive;

layout(set = 2, binding = 0) uniform sampler2DShadow uShadowMap;

layout(set = 3, binding = 0) uniform FragUBO {
    vec4 uCamPos;
    vec4 uFogCol;
    mat4 uLightVP;
};

layout(location = 0) out vec4 outColor;

float sampleShadow(vec3 wpos, float ndl) {
    vec4 lp = uLightVP * vec4(wpos, 1.0);
    vec3 proj = lp.xyz / lp.w;
    vec2 uv = vec2(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0032 * (1.0 - ndl), 0.0012);
    vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
    float refDepth = proj.z - bias;
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            lit += textureLod(uShadowMap, vec3(uv + vec2(x, y) * texel, refDepth), 0.0);
        }
    }
    return mix(0.50, 1.0, lit / 9.0);
}

void main() {
    vec3 L = normalize(vec3(0.45, 0.85, 0.35));
    float ndl = max(dot(normalize(vNorm), L), 0.0);
    float sh = sampleShadow(vWPos, ndl);
    float hemi = mix(0.40 + 0.60 * ndl * sh, 1.0, vEmissive);
    vec3 col = vCol * hemi;

    float dist = length(vWPos - uCamPos.xyz);
    float fog = clamp((dist - 55.0) / 85.0, 0.0, 0.65);
    col = mix(col, uFogCol.rgb, fog);

    outColor = vec4(col, 1.0);
}
