// Thin C-ABI bridge exposing Dear ImGui (SDL3 + SDL_gpu3 backend) for Nimony's cimgui.nim.
// Built and linked only when `-d:hud` is enabled (`make client-hud`).

#include <SDL3/SDL.h>
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

extern "C" {

bool igInitSdl3Gpu(SDL_Window *win, SDL_GPUDevice *dev, int colorFormat, int depthFormat,
                   int width, int height, bool headless) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    if (!headless && win != nullptr) {
        if (!ImGui_ImplSDL3_InitForSDLGPU(win)) return false;
    } else {
        io.DisplaySize = ImVec2((float)width, (float)height);
        io.DeltaTime = 1.0f / 60.0f;
    }

    ImGui_ImplSDLGPU3_InitInfo initInfo = {};
    initInfo.Device = dev;
    initInfo.ColorTargetFormat = (SDL_GPUTextureFormat)colorFormat;
    initInfo.MSAASamples = SDL_GPU_SAMPLECOUNT_1;
    return ImGui_ImplSDLGPU3_Init(&initInfo);
}

void igShutdownSdl3Gpu(bool headless) {
    ImGui_ImplSDLGPU3_Shutdown();
    if (!headless) {
        ImGui_ImplSDL3_Shutdown();
    }
    ImGui::DestroyContext();
}

void igProcessSdlEvent(const SDL_Event *ev) {
    ImGui_ImplSDL3_ProcessEvent(ev);
}

void igNewFrame(bool headless, int width, int height) {
    ImGui_ImplSDLGPU3_NewFrame();
    if (!headless) {
        ImGui_ImplSDL3_NewFrame();
    } else {
        ImGuiIO &io = ImGui::GetIO();
        io.DisplaySize = ImVec2((float)width, (float)height);
        io.DeltaTime = 1.0f / 60.0f;
    }
    ImGui::NewFrame();
}

void igPrepareDrawData(SDL_GPUCommandBuffer *cmd) {
    ImGui::Render();
    ImDrawData *dd = ImGui::GetDrawData();
    if (dd) {
        ImGui_ImplSDLGPU3_PrepareDrawData(dd, cmd);
    }
}

void igRenderDrawData(SDL_GPUCommandBuffer *cmd, SDL_GPURenderPass *rp) {
    ImDrawData *dd = ImGui::GetDrawData();
    if (dd) {
        ImGui_ImplSDLGPU3_RenderDrawData(dd, cmd, rp);
    }
}

bool igBegin(const char *name) {
    return ImGui::Begin(name);
}

void igEnd(void) {
    ImGui::End();
}

void igSetNextWindowPos(float x, float y) {
    ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_FirstUseEver);
}

void igSetNextWindowSize(float w, float h) {
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_FirstUseEver);
}

void igPushIDStr(const char *id) {
    ImGui::PushID(id);
}

void igPopID(void) {
    ImGui::PopID();
}

void igTextUnformatted(const char *txt) {
    ImGui::TextUnformatted(txt);
}

bool igSliderFloat(const char *label, float *v, float vMin, float vMax) {
    return ImGui::SliderFloat(label, v, vMin, vMax);
}

bool igDragInt(const char *label, int *v, float speed) {
    return ImGui::DragInt(label, v, speed);
}

bool igCheckbox(const char *label, bool *v) {
    return ImGui::Checkbox(label, v);
}

bool igTreeNodeStr(const char *label) {
    return ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_DefaultOpen);
}

void igTreePop(void) {
    ImGui::TreePop();
}

void igSeparator(void) {
    ImGui::Separator();
}

void igSameLine(void) {
    ImGui::SameLine();
}

bool igButton(const char *label) {
    return ImGui::Button(label);
}

bool igInputText(const char *label, char *buf, size_t bufSize) {
    return ImGui::InputText(label, buf, bufSize);
}

bool igWantCaptureMouse(void) {
    return ImGui::GetIO().WantCaptureMouse;
}

bool igWantCaptureKeyboard(void) {
    return ImGui::GetIO().WantCaptureKeyboard;
}

} // extern "C"
