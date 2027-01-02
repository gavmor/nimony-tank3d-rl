#version 450

// SDL_gpu SPIR-V binding convention:
//   Fragment samplers: set = 2, binding = 0
//   Fragment uniforms: set = 3, binding = 0

layout(location = 0) in vec3 vWPos;
layout(location = 1) in vec3 vNorm;
layout(location = 2) in vec4 vSoil; // r=height, g=baseHeight, b=softness, a=rutDepth

layout(set = 2, binding = 0) uniform sampler2DShadow uShadowMap;

layout(set = 3, binding = 0) uniform FragUBO {
    vec4 uCamPos;   // xyz = camPos
    vec4 uFogCol;   // rgb = fog/sky color
    mat4 uLightVP;  // directional sun orthographic view-projection
};

layout(location = 0) out vec4 outColor;

float sampleShadow(vec3 wpos, float ndl) {
    vec4 lp = uLightVP * vec4(wpos, 1.0);
    vec3 proj = lp.xyz / lp.w;
    vec2 uv = vec2(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0028 * (1.0 - ndl), 0.0010);
    vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
    float refDepth = proj.z - bias;
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            lit += textureLod(uShadowMap, vec3(uv + vec2(x, y) * texel, refDepth), 0.0);
        }
    }
    return mix(0.45, 1.0, lit / 9.0);
}

void main() {
    float h    = vSoil.r;
    float base = vSoil.g;
    float s    = vSoil.b;
    float rut  = clamp(vSoil.a * 1.35, 0.0, 1.0);
    float berm = max(0.0, (h - base) * 2.5);

    // Firm olive-earth blended with dark wet mud
    vec3 col = mix(vec3(0.34, 0.51, 0.25), vec3(0.30, 0.21, 0.13), s);

    // Deepened dark churned rut
    if (rut > 0.01) {
        col = vec3(
            col.r * (1.0 - rut * 0.65) + 0.09 * rut,
            col.g * (1.0 - rut * 0.72) + 0.05 * rut,
            col.b * (1.0 - rut * 0.72) + 0.03 * rut
        );
    }

    // Displaced warm tan berm ridges
    if (berm > 0.02) {
        float k = clamp(berm, 0.0, 1.0) * 0.42;
        col = mix(col, vec3(0.54, 0.37, 0.21), k);
    }

    // Hemisphere + directional sunlight + 3x3 PCF shadow map
    vec3 L = normalize(vec3(0.45, 0.85, 0.35));
    float ndl = max(dot(normalize(vNorm), L), 0.0);
    float sh = sampleShadow(vWPos, ndl);
    col *= (0.40 + 0.60 * ndl * sh);

    // Subtle 2m ground grid lines
    vec2 g = abs(fract(vWPos.xz * 0.5 - 0.5) - 0.5);
    float line = smoothstep(0.035, 0.0, min(g.x, g.y));
    col = mix(col, col * 0.82, line * 0.28);

    // Distance atmospheric fog
    float dist = length(vWPos - uCamPos.xyz);
    float fog = clamp((dist - 55.0) / 85.0, 0.0, 0.65);
    col = mix(col, uFogCol.rgb, fog);

    outColor = vec4(col, 1.0);
}
