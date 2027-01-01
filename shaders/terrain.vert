#version 450

// SDL_gpu SPIR-V binding convention:
//   Vertex samplers: set = 0, binding = 0
//   Vertex uniforms: set = 1, binding = 0

layout(location = 0) in vec2 inGridXZ;

layout(set = 0, binding = 0) uniform sampler2D uSoilTex;

layout(set = 1, binding = 0) uniform TerrainUBO {
    mat4 uVP;
    vec4 uGridInfo; // xy = (GridW, GridD), z = CellSize, w = unused
};

layout(location = 0) out vec3 vWPos;
layout(location = 1) out vec3 vNorm;
layout(location = 2) out vec4 vSoil; // r=height, g=baseHeight, b=softness, a=rutDepth

vec4 sampleCell(vec2 gx) {
    vec2 uv = (clamp(gx, vec2(0.0), uGridInfo.xy - vec2(1.0)) + vec2(0.5)) / uGridInfo.xy;
    return texture(uSoilTex, uv);
}

void main() {
    vec4 soil = sampleCell(inGridXZ);
    float h  = soil.r;
    float hL = sampleCell(inGridXZ + vec2(-1.0,  0.0)).r;
    float hR = sampleCell(inGridXZ + vec2( 1.0,  0.0)).r;
    float hD = sampleCell(inGridXZ + vec2( 0.0, -1.0)).r;
    float hU = sampleCell(inGridXZ + vec2( 0.0,  1.0)).r;

    vec3 wpos = vec3(inGridXZ.x * uGridInfo.z, h, inGridXZ.y * uGridInfo.z);
    vWPos = wpos;
    vNorm = normalize(vec3(hL - hR, 2.0 * uGridInfo.z, hD - hU));
    vSoil = soil;

    gl_Position = uVP * vec4(wpos, 1.0);
}
