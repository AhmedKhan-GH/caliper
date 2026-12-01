#include <doctest/doctest.h>

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <filesystem>
#include <string>

namespace {

namespace fs = std::filesystem;

struct HeadlessFontContext {
    ImGuiContext* prev = nullptr;
    ImGuiContext* ctx = nullptr;

    HeadlessFontContext() {
        prev = ImGui::GetCurrentContext();
        ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(1280.0f, 800.0f);
        io.DeltaTime = 1.0f / 60.0f;
    }

    ~HeadlessFontContext() {
        // Clear global sternbild::fonts() pointers before tearing down this
        // atlas so no subsequent test in the same binary sees dangling ImFont*.
        sternbild::load_fonts_from_memory(nullptr, 0, nullptr, 0);
        ImGui::DestroyContext(ctx);
        ImGui::SetCurrentContext(prev);
    }

    void complete_textures() {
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
};

}  // namespace

TEST_CASE("sternbild_fonts: Caliper Display loads with GPOS PairPos kerning") {
    HeadlessFontContext ui;
    const sternbild::FontPaths paths = sternbild::default_font_paths();
    REQUIRE_FALSE(paths.assets_dir.empty());
    REQUIRE_FALSE(paths.display_font.empty());
    CHECK(fs::path(paths.display_font).filename() == "CaliperDisplay-Regular.otf");

    REQUIRE(sternbild::load_fonts(paths));
    REQUIRE(sternbild::fonts().display != nullptr);

    // Every kerning pair in "CALIPER", normalized by hhea height (1000).
    CHECK(sternbild::display_kern('C', 'A') == doctest::Approx(-0.039f));
    CHECK(sternbild::display_kern('A', 'L') == doctest::Approx(-0.021f));
    CHECK(sternbild::display_kern('L', 'I') == doctest::Approx(-0.019f));
    CHECK(sternbild::display_kern('I', 'P') == doctest::Approx(-0.014f));
    CHECK(sternbild::display_kern('P', 'E') == doctest::Approx(-0.006f));
    CHECK(sternbild::display_kern('E', 'R') == doctest::Approx(-0.016f));

    // Representative additional pairs from CaliperDisplay-Regular.otf.
    CHECK(sternbild::display_kern('A', 'V') == doctest::Approx(-0.040f));
    CHECK(sternbild::display_kern('T', 'A') == doctest::Approx(-0.044f));
    CHECK(sternbild::display_kern('P', 'A') == doctest::Approx(-0.042f));

    // Unkerned and unmapped pairs return 0.
    CHECK(sternbild::display_kern('C', 'C') == doctest::Approx(0.0f));
    CHECK(sternbild::display_kern('I', 'I') == doctest::Approx(0.0f));
    CHECK(sternbild::display_kern(0x10FFFFu, 'A') == doctest::Approx(0.0f));

    // Masthead renders cleanly with Caliper Display at 0 tracking + GPOS kerning,
    // advancing the cursor by mark + gap + kerned wordmark + trailing gap.
    sternbild::apply_style();
    ImGui::NewFrame();
    sternbild::command_bar_begin();
    const float x_before = ImGui::GetCursorPosX();
    sternbild::masthead();
    const float x_after = ImGui::GetCursorPosX();
    sternbild::command_bar_end();
    ImGui::Render();
    ui.complete_textures();

    const float unkerned_word = sternbild::text_tracked_width(
        sternbild::fonts().display, sternbild::font_size::display, "CALIPER", 0.0f);
    const float kern_sum =
        (sternbild::display_kern('C', 'A') + sternbild::display_kern('A', 'L') +
         sternbild::display_kern('L', 'I') + sternbild::display_kern('I', 'P') +
         sternbild::display_kern('P', 'E') + sternbild::display_kern('E', 'R')) *
        sternbild::font_size::display;
    const float expected_advance =
        sternbild::tokens::app::mark + sternbild::tokens::space::s2 +
        unkerned_word + kern_sum + sternbild::metric::gap;
    CHECK(kern_sum < 0.0f);
    CHECK((x_after - x_before) == doctest::Approx(expected_advance).epsilon(0.02));
}

TEST_CASE("sternbild_fonts: missing display font clears GPOS kerning and falls back to UI face") {
    HeadlessFontContext ui;
    sternbild::FontPaths with_display = sternbild::default_font_paths();
    REQUIRE(sternbild::load_fonts(with_display));
    REQUIRE(sternbild::fonts().display != nullptr);
    CHECK(sternbild::display_kern('C', 'A') == doctest::Approx(-0.039f));

    sternbild::FontPaths no_display = with_display;
    no_display.display_font.clear();
    REQUIRE(sternbild::load_fonts(no_display));
    CHECK(sternbild::fonts().display == nullptr);
    CHECK(sternbild::display_kern('C', 'A') == doctest::Approx(0.0f));
    CHECK(sternbild::display_kern('A', 'L') == doctest::Approx(0.0f));

    sternbild::apply_style();
    ImGui::NewFrame();
    sternbild::command_bar_begin();
    const float x_before = ImGui::GetCursorPosX();
    sternbild::masthead();
    const float x_after = ImGui::GetCursorPosX();
    sternbild::command_bar_end();
    ImGui::Render();
    ui.complete_textures();
    CHECK(x_after > x_before);
}
