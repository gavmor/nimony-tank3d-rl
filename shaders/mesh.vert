#version 450

// SDL_gpu SPIR-V binding convention:
//   Vertex uniforms: set = 1, binding = 0

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNorm;
layout(location = 2) in vec3 inCol;

layout(set = 1, binding = 0) uniform MeshUBO {
    mat4 uMVP;
    mat4 uModel;
    vec4 uParams; // x = emissive [0..1], yzw = optional RGB override (when > 0)
};

layout(location = 0) out vec3 vWPos;
layout(location = 1) out vec3 vNorm;
layout(location = 2) out vec3 vCol;
layout(location = 3) out float vEmissive;

void main() {
    vec4 wp = uModel * vec4(inPos, 1.0);
    vWPos = wp.xyz;
    vNorm = normalize(mat3(uModel) * inNorm);
    float hasTint = step(0.001, uParams.y + uParams.z + uParams.w);
    vCol = mix(inCol, uParams.yzw, hasTint);
    vEmissive = uParams.x;
    gl_Position = uMVP * vec4(inPos, 1.0);
}
