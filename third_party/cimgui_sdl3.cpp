// Thin C-ABI bridge exposing Dear ImGui (SDL3 + SDL_gpu3 backend) for Nimony's cimgui.nim.
// Built and linked only when `-d:hud` is enabled (`make client-hud`).

#include <cmath>
#include <cstdio>
#include <SDL3/SDL.h>
#include "imgui.h"
#include "implot.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

namespace {

float clampFloat(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

ImU32 colRgba(int r, int g, int b, int a = 255) {
    return IM_COL32(r, g, b, a);
}

void drawTrackBar(ImDrawList *dl, float bx, float by, float bw, float bh,
                  float cmdNorm, float spinNorm, const char *sideTag) {
    const float cy = by + bh * 0.5f;
    const float halfH = bh * 0.5f - 2.0f;

    dl->AddRectFilled(ImVec2(bx, by), ImVec2(bx + bw, by + bh), colRgba(18, 26, 38, 235), 4.0f);
    dl->AddRect(ImVec2(bx, by), ImVec2(bx + bw, by + bh), colRgba(148, 163, 184, 75), 4.0f, 0, 1.0f);

    // Reference ticks at +/-50% and 0%
    dl->AddLine(ImVec2(bx + 2.0f, cy - halfH * 0.5f), ImVec2(bx + bw - 2.0f, cy - halfH * 0.5f), colRgba(148, 163, 184, 40), 1.0f);
    dl->AddLine(ImVec2(bx + 2.0f, cy + halfH * 0.5f), ImVec2(bx + bw - 2.0f, cy + halfH * 0.5f), colRgba(148, 163, 184, 40), 1.0f);
    dl->AddLine(ImVec2(bx - 2.0f, cy), ImVec2(bx + bw + 2.0f, cy), colRgba(226, 232, 240, 130), 1.2f);

    // Actual smoothed track spin bar
    const float s = clampFloat(spinNorm, -1.0f, 1.0f);
    if (std::fabs(s) > 0.01f) {
        const float fillY = cy - s * halfH;
        const float y0 = s >= 0.0f ? fillY : cy;
        const float y1 = s >= 0.0f ? cy : fillY;
        const ImU32 fillCol = s >= 0.0f ? colRgba(52, 211, 153, 225) : colRgba(249, 115, 22, 225);
        dl->AddRectFilled(ImVec2(bx + 3.0f, y0), ImVec2(bx + bw - 3.0f, y1), fillCol, 2.0f);
    }

    // Commanded throttle actuation caret (target vs actual lag)
    const float c = clampFloat(cmdNorm, -1.0f, 1.0f);
    const float cmdY = cy - c * halfH;
    const ImU32 cmdCol = colRgba(56, 189, 248, 255);
    dl->AddLine(ImVec2(bx - 3.0f, cmdY), ImVec2(bx + bw + 3.0f, cmdY), cmdCol, 2.2f);
    dl->AddTriangleFilled(
        ImVec2(bx - 5.0f, cmdY - 3.5f), ImVec2(bx - 5.0f, cmdY + 3.5f), ImVec2(bx - 0.5f, cmdY), cmdCol);
    dl->AddTriangleFilled(
        ImVec2(bx + bw + 5.0f, cmdY - 3.5f), ImVec2(bx + bw + 5.0f, cmdY + 3.5f), ImVec2(bx + bw + 0.5f, cmdY), cmdCol);

    // Top side label ("L" / "R")
    ImVec2 ts = ImGui::CalcTextSize(sideTag);
    dl->AddText(ImVec2(bx + (bw - ts.x) * 0.5f, by - 16.0f), colRgba(226, 232, 240, 220), sideTag);
}

void drawTrackReadout(ImDrawList *dl, float x, float y, const char *hdr,
                      float cmd, float spin, float slip) {
    char buf[48];
    dl->AddText(ImVec2(x, y), colRgba(148, 163, 184, 230), hdr);

    std::snprintf(buf, sizeof(buf), "CMD %+4.2f", cmd);
    dl->AddText(ImVec2(x, y + 19.0f), colRgba(56, 189, 248, 245), buf);

    std::snprintf(buf, sizeof(buf), "SPN %+4.1f", spin);
    const ImU32 spnCol = spin >= -0.05f ? colRgba(52, 211, 153, 245) : colRgba(251, 146, 60, 245);
    dl->AddText(ImVec2(x, y + 38.0f), spnCol, buf);

    std::snprintf(buf, sizeof(buf), "SLP %+4.1f", slip);
    const float absSlip = std::fabs(slip);
    const ImU32 slpCol = absSlip > 4.5f ? colRgba(248, 113, 113, 245)
                       : (absSlip > 2.0f ? colRgba(251, 191, 36, 245) : colRgba(148, 163, 184, 215));
    dl->AddText(ImVec2(x, y + 57.0f), slpCol, buf);
}

void drawTankSchematic(ImDrawList *dl, float cx, float cy,
                       float leftCmd, float rightCmd, float leftSpinNorm, float rightSpinNorm,
                       float leftSlip, float rightSlip, float turretRelYaw,
                       float bellyDrag, float avgRut, bool flipped, bool boostActive, bool teamCobalt) {
    const float hullW = 36.0f;
    const float hullH = 58.0f;
    const float trkW = 10.0f;
    const float trkH = 64.0f;

    // Left & right track housings
    const float lx = cx - hullW * 0.5f - trkW - 2.0f;
    const float rx = cx + hullW * 0.5f + 2.0f;
    const float ty = cy - trkH * 0.5f;

    auto drawTread = [&](float tx, float spinN, float slipAbs) {
        dl->AddRectFilled(ImVec2(tx, ty), ImVec2(tx + trkW, ty + trkH), colRgba(24, 32, 46, 245), 3.0f);
        // Active drive load fill inside track housing
        const float mag = clampFloat(std::fabs(spinN), 0.0f, 1.0f);
        if (mag > 0.02f) {
            const float fillH = (trkH * 0.5f - 2.0f) * mag;
            const float y0 = spinN >= 0.0f ? (cy - fillH) : cy;
            const float y1 = spinN >= 0.0f ? cy : (cy + fillH);
            const ImU32 tc = spinN >= 0.0f ? colRgba(16, 185, 129, 170) : colRgba(249, 115, 22, 170);
            dl->AddRectFilled(ImVec2(tx + 2.0f, y0), ImVec2(tx + trkW - 2.0f, y1), tc, 1.5f);
        }
        // 3 road-wheel contact pads tinted by rut / slip
        const float load = clampFloat(avgRut * 1.4f + slipAbs * 0.12f, 0.0f, 1.0f);
        const ImU32 wheelCol = colRgba(
            (int)(75 + load * 175),
            (int)(95 + (1.0f - load) * 55 + load * 70),
            (int)(115 - load * 80),
            235);
        for (int w = -1; w <= 1; ++w) {
            const float wy = cy + (float)w * 19.0f;
            dl->AddRectFilled(ImVec2(tx + 2.0f, wy - 4.0f), ImVec2(tx + trkW - 2.0f, wy + 4.0f), wheelCol, 1.5f);
        }
        dl->AddRect(ImVec2(tx, ty), ImVec2(tx + trkW, ty + trkH), colRgba(148, 163, 184, 110), 3.0f, 0, 1.0f);
    };

    drawTread(lx, leftSpinNorm, std::fabs(leftSlip));
    drawTread(rx, rightSpinNorm, std::fabs(rightSlip));

    // Boost chevrons behind tracks
    if (boostActive) {
        const ImU32 bCol = colRgba(34, 211, 238, 240);
        const float by0 = ty + trkH + 3.0f;
        const float sxArr[2] = {lx + trkW * 0.5f, rx + trkW * 0.5f};
        for (int i = 0; i < 2; ++i) {
            const float sx = sxArr[i];
            dl->AddTriangleFilled(ImVec2(sx - 4.0f, by0), ImVec2(sx + 4.0f, by0), ImVec2(sx, by0 + 7.0f), bCol);
        }
    }

    // Belly-pan drag glow behind hull
    if (bellyDrag > 0.04f || flipped) {
        const float intensity = flipped ? 1.0f : clampFloat((bellyDrag - 0.04f) * 4.0f, 0.25f, 1.0f);
        const ImU32 warnCol = flipped ? colRgba(239, 68, 68, 185) : colRgba(245, 158, 11, (int)(intensity * 175));
        dl->AddRect(
            ImVec2(cx - hullW * 0.5f - 2.5f, cy - hullH * 0.5f - 2.5f),
            ImVec2(cx + hullW * 0.5f + 2.5f, cy + hullH * 0.5f + 2.5f),
            warnCol, 5.0f, 0, 2.2f);
    }

    // Tank hull body
    const ImU32 hullCol = teamCobalt ? colRgba(38, 108, 172, 235) : colRgba(82, 134, 52, 235);
    const ImU32 hullRim = teamCobalt ? colRgba(125, 211, 252, 175) : colRgba(163, 230, 53, 175);
    dl->AddRectFilled(
        ImVec2(cx - hullW * 0.5f, cy - hullH * 0.5f),
        ImVec2(cx + hullW * 0.5f, cy + hullH * 0.5f),
        hullCol, 4.0f);
    dl->AddRect(
        ImVec2(cx - hullW * 0.5f, cy - hullH * 0.5f),
        ImVec2(cx + hullW * 0.5f, cy + hullH * 0.5f),
        hullRim, 4.0f, 0, 1.2f);

    // Forward nose chevron
    dl->AddTriangleFilled(
        ImVec2(cx, cy - hullH * 0.5f + 4.0f),
        ImVec2(cx - 6.0f, cy - hullH * 0.5f + 13.0f),
        ImVec2(cx + 6.0f, cy - hullH * 0.5f + 13.0f),
        colRgba(248, 250, 252, 195));

    // Differential steering arc above nose
    const float diff = clampFloat((leftCmd - rightCmd) * 0.5f, -1.0f, 1.0f);
    if (std::fabs(diff) > 0.04f) {
        const float arcY = cy - hullH * 0.5f - 8.0f;
        const float xEnd = cx + diff * 26.0f;
        const ImU32 arcCol = colRgba(56, 189, 248, 235);
        dl->AddLine(ImVec2(cx, arcY), ImVec2(xEnd, arcY), arcCol, 2.2f);
        const float sgn = diff > 0.0f ? 1.0f : -1.0f;
        dl->AddTriangleFilled(
            ImVec2(xEnd + sgn * 4.5f, arcY),
            ImVec2(xEnd - sgn * 1.5f, arcY - 3.5f),
            ImVec2(xEnd - sgn * 1.5f, arcY + 3.5f),
            arcCol);
    }

    // Rotating turret + barrel relative to hull heading (+X = up, +Z = right, +yaw = CCW/left)
    const float bDx = -std::sin(turretRelYaw);
    const float bDy = -std::cos(turretRelYaw);
    const float turCy = cy + 2.0f;
    dl->AddLine(
        ImVec2(cx, turCy),
        ImVec2(cx + bDx * 26.0f, turCy + bDy * 26.0f),
        colRgba(226, 232, 240, 235), 3.2f);
    dl->AddCircleFilled(ImVec2(cx, turCy), 10.5f, teamCobalt ? colRgba(56, 140, 208, 245) : colRgba(110, 166, 70, 245), 16);
    dl->AddCircle(ImVec2(cx, turCy), 10.5f, colRgba(248, 250, 252, 180), 16, 1.2f);

    if (flipped) {
        const char *ft = "FLIPPED";
        ImVec2 ts = ImGui::CalcTextSize(ft);
        dl->AddRectFilled(
            ImVec2(cx - ts.x * 0.5f - 4.0f, cy - ts.y * 0.5f - 2.0f),
            ImVec2(cx + ts.x * 0.5f + 4.0f, cy + ts.y * 0.5f + 2.0f),
            colRgba(185, 28, 28, 235), 3.0f);
        dl->AddText(ImVec2(cx - ts.x * 0.5f, cy - ts.y * 0.5f), colRgba(255, 255, 255, 255), ft);
    }
}

} // namespace

extern "C" {

bool igInitSdl3Gpu(SDL_Window *win, SDL_GPUDevice *dev, int colorFormat, int depthFormat,
                   int width, int height, bool headless) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    ImPlot::StyleColorsDark();
    ImPlotStyle &ps = ImPlot::GetStyle();
    ps.PlotPadding = ImVec2(4.0f, 4.0f);
    ps.LabelPadding = ImVec2(3.0f, 2.0f);
    ps.LegendPadding = ImVec2(5.0f, 3.0f);
    ps.LegendInnerPadding = ImVec2(4.0f, 2.0f);
    ps.LegendSpacing = ImVec2(4.0f, 2.0f);
    ps.Colors[ImPlotCol_PlotBg] = ImVec4(0.043f, 0.067f, 0.110f, 0.90f);
    ps.Colors[ImPlotCol_PlotBorder] = ImVec4(0.58f, 0.64f, 0.72f, 0.28f);
    ps.Colors[ImPlotCol_LegendBg] = ImVec4(0.05f, 0.08f, 0.13f, 0.72f);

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
    ImPlot::DestroyContext();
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

bool igBeginGameplayHud(const char *name, float x, float y, float w, float h, float bgAlpha) {
    ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(bgAlpha);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 7.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.035f, 0.055f, 0.095f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.45f, 0.62f, 0.78f, 0.34f));
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                             ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs |
                             ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    return ImGui::Begin(name, nullptr, flags);
}

void igEndGameplayHud(void) {
    ImGui::End();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(3);
}

bool igBeginDevWindow(const char *name, float x, float y, float w, float h) {
    ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.92f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 4.0f);
    ImGui::PushStyleColor(ImGuiCol_TitleBg, ImVec4(0.32f, 0.21f, 0.06f, 0.96f));
    ImGui::PushStyleColor(ImGuiCol_TitleBgActive, ImVec4(0.48f, 0.30f, 0.07f, 0.98f));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.82f, 0.56f, 0.16f, 0.55f));
    return ImGui::Begin(name);
}

void igEndDevWindow(void) {
    ImGui::End();
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(1);
}

bool igBeginHudOverlay(const char *name, float x, float y, float w, float h, float bgAlpha) {
    ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(bgAlpha);
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                             ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_NoFocusOnAppearing;
    return ImGui::Begin(name, nullptr, flags);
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

void igTextColoredRGBA(float r, float g, float b, float a, const char *txt) {
    ImGui::TextColored(ImVec4(r, g, b, a), "%s", txt);
}

void igProgressBarColored(float fraction, float w, float h, const char *overlay,
                          float r, float g, float b, float a) {
    const float barW = w <= 0.0f ? ImGui::GetContentRegionAvail().x : w;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(barW, h));
    ImDrawList *dl = ImGui::GetWindowDrawList();

    ImVec2 p1(p0.x + barW, p0.y + h);
    dl->AddRectFilled(p0, p1, colRgba(22, 30, 44, 235), 3.0f);

    const float frac = clampFloat(fraction, 0.0f, 1.0f);
    if (frac > 0.005f) {
        const float fillW = (barW - 4.0f) * frac;
        const ImU32 fillCol = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        dl->AddRectFilled(ImVec2(p0.x + 2.0f, p0.y + 2.0f), ImVec2(p0.x + 2.0f + fillW, p1.y - 2.0f), fillCol, 2.0f);
    }

    dl->AddRect(p0, p1, colRgba(148, 163, 184, 70), 3.0f, 0, 1.0f);

    if (overlay && overlay[0] != '\0') {
        ImVec2 ts = ImGui::CalcTextSize(overlay);
        const ImU32 txtPosCol = colRgba(248, 250, 252, 245);
        dl->AddText(ImVec2(p0.x + (barW - ts.x) * 0.5f + 1.0f, p0.y + (h - ts.y) * 0.5f + 1.0f),
                    colRgba(8, 12, 20, 210), overlay);
        dl->AddText(ImVec2(p0.x + (barW - ts.x) * 0.5f, p0.y + (h - ts.y) * 0.5f),
                    txtPosCol, overlay);
    }
}

void igDrawBipolarBar(float valNorm, float w, float h, const char *overlay,
                      float posR, float posG, float posB,
                      float negR, float negG, float negB) {
    const float barW = w <= 0.0f ? ImGui::GetContentRegionAvail().x : w;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(barW, h));
    ImDrawList *dl = ImGui::GetWindowDrawList();

    ImVec2 p1(p0.x + barW, p0.y + h);
    dl->AddRectFilled(p0, p1, colRgba(22, 30, 44, 235), 3.0f);

    const float v = clampFloat(valNorm, -1.0f, 1.0f);
    const float cx = p0.x + barW * 0.5f;
    if (std::fabs(v) > 0.01f) {
        const float halfW = barW * 0.5f - 2.0f;
        const float x0 = v >= 0.0f ? cx : (cx + v * halfW);
        const float x1 = v >= 0.0f ? (cx + v * halfW) : cx;
        const ImU32 fillCol = v >= 0.0f
            ? ImGui::ColorConvertFloat4ToU32(ImVec4(posR, posG, posB, 0.90f))
            : ImGui::ColorConvertFloat4ToU32(ImVec4(negR, negG, negB, 0.90f));
        dl->AddRectFilled(ImVec2(x0, p0.y + 2.0f), ImVec2(x1, p1.y - 2.0f), fillCol, 2.0f);
    }

    dl->AddLine(ImVec2(cx, p0.y + 1.0f), ImVec2(cx, p1.y - 1.0f), colRgba(226, 232, 240, 150), 1.2f);
    dl->AddRect(p0, p1, colRgba(148, 163, 184, 70), 3.0f, 0, 1.0f);

    if (overlay && overlay[0] != '\0') {
        ImVec2 ts = ImGui::CalcTextSize(overlay);
        dl->AddText(ImVec2(p0.x + (barW - ts.x) * 0.5f, p0.y + (h - ts.y) * 0.5f),
                    colRgba(248, 250, 252, 245), overlay);
    }
}

void igDrawDrivetrainPanel(float leftCmd, float rightCmd, float leftSpin, float rightSpin,
                           float maxSpin, float leftSlip, float rightSlip, float turretRelYaw,
                           float bellyDrag, float avgRut, bool flipped, bool boostActive,
                           bool teamCobalt) {
    const float panelW = ImGui::GetContentRegionAvail().x;
    const float panelH = 112.0f;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(panelW, panelH));
    ImDrawList *dl = ImGui::GetWindowDrawList();

    dl->AddRectFilled(p0, ImVec2(p0.x + panelW, p0.y + panelH), colRgba(11, 17, 28, 220), 6.0f);
    dl->AddRect(p0, ImVec2(p0.x + panelW, p0.y + panelH), colRgba(148, 163, 184, 60), 6.0f, 0, 1.0f);

    const float invMax = maxSpin > 0.1f ? (1.0f / maxSpin) : (1.0f / 14.5f);
    const float lSpinN = clampFloat(leftSpin * invMax, -1.0f, 1.0f);
    const float rSpinN = clampFloat(rightSpin * invMax, -1.0f, 1.0f);

    const float barW = 22.0f;
    const float barH = 80.0f;
    const float barY = p0.y + 22.0f;
    const float leftBarX = p0.x + 14.0f;
    const float rightBarX = p0.x + panelW - 14.0f - barW;

    drawTrackBar(dl, leftBarX, barY, barW, barH, leftCmd, lSpinN, "L");
    drawTrackBar(dl, rightBarX, barY, barW, barH, rightCmd, rSpinN, "R");

    drawTrackReadout(dl, leftBarX + barW + 10.0f, p0.y + 18.0f, "L TRACK", leftCmd, leftSpin, leftSlip);
    drawTrackReadout(dl, rightBarX - 80.0f, p0.y + 18.0f, "R TRACK", rightCmd, rightSpin, rightSlip);

    drawTankSchematic(dl, p0.x + panelW * 0.5f, p0.y + panelH * 0.5f + 4.0f,
                      leftCmd, rightCmd, lSpinN, rSpinN, leftSlip, rightSlip,
                      turretRelYaw, bellyDrag, avgRut, flipped, boostActive, teamCobalt);
}

static int unwrapRing(const float *src, float *dst, int count, int head, int capacity) {
    if (count <= 0 || capacity <= 0) return 0;
    const int n = count > 256 ? 256 : (count > capacity ? capacity : count);
    const int start = (head + capacity - n) % capacity;
    for (int i = 0; i < n; ++i) {
        dst[i] = src[(start + i) % capacity];
    }
    return n;
}

void igPlotDrivetrainActuation(const float *timeSec, const float *leftCmdSpd,
                               const float *rightCmdSpd, const float *leftSpin,
                               const float *rightSpin, const float *fwdSpd,
                               int count, int head, int capacity, float maxSpin,
                               float windowSec, float height, bool interactive) {
    float tBuf[256], lCmdBuf[256], rCmdBuf[256], lSpnBuf[256], rSpnBuf[256], fwdBuf[256];
    const int n = unwrapRing(timeSec, tBuf, count, head, capacity);
    if (n > 0) {
        unwrapRing(leftCmdSpd, lCmdBuf, n, head, capacity);
        unwrapRing(rightCmdSpd, rCmdBuf, n, head, capacity);
        unwrapRing(leftSpin, lSpnBuf, n, head, capacity);
        unwrapRing(rightSpin, rSpnBuf, n, head, capacity);
        unwrapRing(fwdSpd, fwdBuf, n, head, capacity);
    }
    const float tMax = (n > 0) ? tBuf[n - 1] : 0.0f;
    const float tMin = (tMax > windowSec) ? (tMax - windowSec) : 0.0f;
    const float tHi  = (tMax > windowSec) ? tMax : windowSec;
    const float yLim = (maxSpin > 1.0f ? maxSpin : 14.5f) + 1.5f;

    ImPlotFlags pFlags = ImPlotFlags_NoTitle | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect;
    ImPlotLegendFlags lFlags = ImPlotLegendFlags_Horizontal | ImPlotLegendFlags_Outside | ImPlotLegendFlags_NoMenus;
    if (!interactive) {
        pFlags |= ImPlotFlags_NoInputs | ImPlotFlags_NoMouseText;
        lFlags |= ImPlotLegendFlags_NoButtons;
    }
    if (ImPlot::BeginPlot("##dt_actuation", ImVec2(-1.0f, height), pFlags)) {
        ImPlot::SetupLegend(ImPlotLocation_North, lFlags);
        ImPlot::SetupAxis(ImAxis_X1, nullptr,
                          ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_Lock);
        ImPlot::SetupAxis(ImAxis_Y1, nullptr,
                          ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_Lock);
        ImPlot::SetupAxisFormat(ImAxis_X1, "%.0fs");
        ImPlot::SetupAxisLimits(ImAxis_X1, (double)tMin, (double)tHi, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, -(double)yLim, (double)yLim, ImPlotCond_Always);

        if (n >= 2) {
            ImPlotSpec spLCmd;
            spLCmd.LineColor = ImVec4(0.20f, 0.90f, 0.62f, 0.45f);
            spLCmd.LineWeight = 1.2f;
            ImPlot::PlotLine("L Cmd", tBuf, lCmdBuf, n, spLCmd);

            ImPlotSpec spRCmd;
            spRCmd.LineColor = ImVec4(0.22f, 0.74f, 0.97f, 0.45f);
            spRCmd.LineWeight = 1.2f;
            ImPlot::PlotLine("R Cmd", tBuf, rCmdBuf, n, spRCmd);

            ImPlotSpec spLSpn;
            spLSpn.LineColor = ImVec4(0.20f, 0.88f, 0.58f, 1.0f);
            spLSpn.LineWeight = 2.2f;
            ImPlot::PlotLine("L Spn", tBuf, lSpnBuf, n, spLSpn);

            ImPlotSpec spRSpn;
            spRSpn.LineColor = ImVec4(0.22f, 0.74f, 0.97f, 1.0f);
            spRSpn.LineWeight = 2.2f;
            ImPlot::PlotLine("R Spn", tBuf, rSpnBuf, n, spRSpn);

            ImPlotSpec spFwd;
            spFwd.LineColor = ImVec4(0.98f, 0.78f, 0.20f, 0.95f);
            spFwd.LineWeight = 1.7f;
            ImPlot::PlotLine("Fwd", tBuf, fwdBuf, n, spFwd);
        }
        ImPlot::EndPlot();
    }
}

void igPlotDrivetrainSoilSlip(const float *timeSec, const float *slipPct,
                              const float *rutCm, const float *bellyCm,
                              int count, int head, int capacity,
                              float windowSec, float height, bool interactive) {
    float tBuf[256], slipBuf[256], rutBuf[256], bellyBuf[256];
    const int n = unwrapRing(timeSec, tBuf, count, head, capacity);
    if (n > 0) {
        unwrapRing(slipPct, slipBuf, n, head, capacity);
        unwrapRing(rutCm, rutBuf, n, head, capacity);
        unwrapRing(bellyCm, bellyBuf, n, head, capacity);
    }
    const float tMax = (n > 0) ? tBuf[n - 1] : 0.0f;
    const float tMin = (tMax > windowSec) ? (tMax - windowSec) : 0.0f;
    const float tHi  = (tMax > windowSec) ? tMax : windowSec;

    ImPlotFlags pFlags = ImPlotFlags_NoTitle | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect;
    ImPlotLegendFlags lFlags = ImPlotLegendFlags_Horizontal | ImPlotLegendFlags_Outside | ImPlotLegendFlags_NoMenus;
    if (!interactive) {
        pFlags |= ImPlotFlags_NoInputs | ImPlotFlags_NoMouseText;
        lFlags |= ImPlotLegendFlags_NoButtons;
    }
    if (ImPlot::BeginPlot("##dt_soil_slip", ImVec2(-1.0f, height), pFlags)) {
        ImPlot::SetupLegend(ImPlotLocation_North, lFlags);
        ImPlot::SetupAxis(ImAxis_X1, nullptr,
                          ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_Lock);
        ImPlot::SetupAxis(ImAxis_Y1, nullptr,
                          ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_Lock);
        ImPlot::SetupAxisFormat(ImAxis_X1, "%.0fs");
        ImPlot::SetupAxisLimits(ImAxis_X1, (double)tMin, (double)tHi, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 105.0, ImPlotCond_Always);

        if (n >= 2) {
            ImPlotSpec spSlipFill;
            spSlipFill.FillColor = ImVec4(0.96f, 0.62f, 0.14f, 1.0f);
            spSlipFill.FillAlpha = 0.22f;
            spSlipFill.Flags = ImPlotItemFlags_NoLegend;
            ImPlot::PlotShaded("##slip_fill", tBuf, slipBuf, n, 0.0, spSlipFill);

            ImPlotSpec spSlipLine;
            spSlipLine.LineColor = ImVec4(0.98f, 0.68f, 0.18f, 1.0f);
            spSlipLine.LineWeight = 1.8f;
            ImPlot::PlotLine("Slip%", tBuf, slipBuf, n, spSlipLine);

            ImPlotSpec spRutFill;
            spRutFill.FillColor = ImVec4(0.82f, 0.44f, 0.18f, 1.0f);
            spRutFill.FillAlpha = 0.20f;
            spRutFill.Flags = ImPlotItemFlags_NoLegend;
            ImPlot::PlotShaded("##rut_fill", tBuf, rutBuf, n, 0.0, spRutFill);

            ImPlotSpec spRutLine;
            spRutLine.LineColor = ImVec4(0.88f, 0.50f, 0.22f, 0.95f);
            spRutLine.LineWeight = 1.6f;
            ImPlot::PlotLine("Rut cm", tBuf, rutBuf, n, spRutLine);

            ImPlotSpec spBelly;
            spBelly.LineColor = ImVec4(0.96f, 0.30f, 0.30f, 0.95f);
            spBelly.LineWeight = 1.8f;
            ImPlot::PlotLine("Belly cm", tBuf, bellyBuf, n, spBelly);
        }
        ImPlot::EndPlot();
    }
}

void igPlotDevYawDiff(const float *timeSec, const float *diffCmd, const float *yawRate,
                      int count, int head, int capacity, float windowSec, float height) {
    float tBuf[256], diffBuf[256], yawBuf[256];
    const int n = unwrapRing(timeSec, tBuf, count, head, capacity);
    if (n > 0) {
        unwrapRing(diffCmd, diffBuf, n, head, capacity);
        unwrapRing(yawRate, yawBuf, n, head, capacity);
    }
    const float tMax = (n > 0) ? tBuf[n - 1] : 0.0f;
    const float tMin = (tMax > windowSec) ? (tMax - windowSec) : 0.0f;
    const float tHi  = (tMax > windowSec) ? tMax : windowSec;

    ImPlotFlags pFlags = ImPlotFlags_NoTitle | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect;
    if (ImPlot::BeginPlot("##dev_yaw_diff", ImVec2(-1.0f, height), pFlags)) {
        ImPlot::SetupLegend(ImPlotLocation_North,
                            ImPlotLegendFlags_Horizontal | ImPlotLegendFlags_Outside | ImPlotLegendFlags_NoMenus);
        ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_Lock);
        ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoLabel | ImPlotAxisFlags_Lock);
        ImPlot::SetupAxisFormat(ImAxis_X1, "%.0fs");
        ImPlot::SetupAxisLimits(ImAxis_X1, (double)tMin, (double)tHi, ImPlotCond_Always);
        ImPlot::SetupAxisLimits(ImAxis_Y1, -2.5, 2.5, ImPlotCond_Always);

        if (n >= 2) {
            ImPlotSpec spDiff;
            spDiff.LineColor = ImVec4(0.22f, 0.74f, 0.97f, 0.95f);
            spDiff.LineWeight = 1.8f;
            ImPlot::PlotLine("Diff (L-R)", tBuf, diffBuf, n, spDiff);

            ImPlotSpec spYaw;
            spYaw.LineColor = ImVec4(0.75f, 0.52f, 0.99f, 1.0f);
            spYaw.LineWeight = 2.0f;
            ImPlot::PlotLine("Yaw r/s", tBuf, yawBuf, n, spYaw);
        }
        ImPlot::EndPlot();
    }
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
