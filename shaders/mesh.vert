#version 450

// SDL_gpu SPIR-V binding convention:
//   Vertex uniforms: set = 1, binding = 0

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNorm;
layout(location = 2) in vec3 inCol;

layout(set = 1, binding = 0) uniform MeshUBO {
    mat4 uMVP;
    mat4 uModel;
    vec4 uParams; // x = emissive [0..1]
};

layout(location = 0) out vec3 vWPos;
layout(location = 1) out vec3 vNorm;
layout(location = 2) out vec3 vCol;
layout(location = 3) out float vEmissive;

void main() {
    vec4 wp = uModel * vec4(inPos, 1.0);
    vWPos = wp.xyz;
    vNorm = normalize(mat3(uModel) * inNorm);
    vCol = inCol;
    vEmissive = uParams.x;
    gl_Position = uMVP * vec4(inPos, 1.0);
}
