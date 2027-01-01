#version 450

// SDL_gpu SPIR-V binding convention:
//   Fragment uniforms: set = 3, binding = 0

layout(location = 0) in vec3 vWPos;
layout(location = 1) in vec3 vNorm;
layout(location = 2) in vec4 vSoil; // r=height, g=baseHeight, b=softness, a=rutDepth

layout(set = 3, binding = 0) uniform FragUBO {
    vec4 uCamPos;   // xyz = camPos
    vec4 uFogCol;   // rgb = fog/sky color
};

layout(location = 0) out vec4 outColor;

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

    // Hemisphere + directional sunlight
    vec3 L = normalize(vec3(0.45, 0.85, 0.35));
    float ndl = max(dot(normalize(vNorm), L), 0.0);
    col *= (0.42 + 0.58 * ndl);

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
