#pragma once
// A headless ImGui context for the start screen's tests (pages/landing_screen.h):
// the house fonts and style, no renderer (textures are marked created at the
// end of each frame), and clicks, right clicks and typing fed through ImGui's
// event queue as the platform backend feeds a person's input.
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <functional>

struct HeadlessLandingUi {
    ImGuiContext* ctx = nullptr;
    static constexpr float kWidth = 1440.0f;
    static constexpr float kHeight = 900.0f;

    HeadlessLandingUi() {
        ctx = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(kWidth, kHeight);
        io.DeltaTime = 1.0f / 60.0f;
        sternbild::FontPaths fonts = sternbild::default_font_paths();
        fonts.display_font.clear();
        sternbild::load_fonts(fonts);
        sternbild::apply_style();
    }

    ~HeadlessLandingUi() {
        ImGui::DestroyContext(ctx);
    }

    void frame(const std::function<void()>& draw_fn) {
        ImGui::NewFrame();
        draw_fn();
        ImGui::Render();
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            if (tex->Status == ImTextureStatus_WantCreate ||
                tex->Status == ImTextureStatus_WantUpdates) {
                tex->SetTexID(static_cast<ImTextureID>(1));
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }

    void click_center(const float rect[4], const std::function<void()>& draw_fn) {
        ImGuiIO& io = ImGui::GetIO();
        const float cx = rect[0] + rect[2] * 0.5f;
        const float cy = rect[1] + rect[3] * 0.5f;
        io.AddMousePosEvent(cx, cy);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, false);
        frame(draw_fn);
    }

    void right_click_center(const float rect[4], const std::function<void()>& draw_fn) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(rect[0] + rect[2] * 0.5f, rect[1] + rect[3] * 0.5f);
        frame(draw_fn);
        io.AddMouseButtonEvent(1, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(1, false);
        frame(draw_fn);
    }

    // Characters for the field that has the keyboard, then a frame.
    void type(const char* text, const std::function<void()>& draw_fn) {
        ImGui::GetIO().AddInputCharactersUTF8(text);
        frame(draw_fn);
    }

    void double_click_center(const float rect[4], const std::function<void()>& draw_fn) {
        ImGuiIO& io = ImGui::GetIO();
        const float cx = rect[0] + rect[2] * 0.5f;
        const float cy = rect[1] + rect[3] * 0.5f;
        io.AddMousePosEvent(cx, cy);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, false);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, false);
        frame(draw_fn);
    }
};
