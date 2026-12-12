#pragma once

#include <imgui.h>

#include <vector>

namespace caliper_ui {

// Keep this with one private context until after that context is destroyed.
class UiPieceFonts {
public:
    UiPieceFonts() = default;
    UiPieceFonts(const UiPieceFonts&) = delete;
    UiPieceFonts& operator=(const UiPieceFonts&) = delete;

    // Call between private frames with RendererHasTextures set on the piece.
    // For an inherited draw, pass the host with its parent scope active.
    // A false result means the source fonts could not be recreated.
    bool prepare(const ImGuiContext& host, ImGuiContext& piece);

    // Returns null for a null input or a face outside the source atlas.
    ImFont* remap(const ImFont* host_font) const;

private:
    bool matches(const ImFontAtlas& source) const;
    bool rebuild(const ImFontAtlas& source, ImFontAtlas& dest);

    // Source addresses serve only as identities. prepare() reads live records
    // through its host argument.
    const ImFontAtlas* source_atlas_ = nullptr;
    int source_next_font_id_ = 0;
    std::vector<const ImFont*> source_fonts_;
    std::vector<const void*> source_data_;

    ImFontAtlas* atlas_ = nullptr;
    // AddFont copies GlyphExcludeRanges but retains the GlyphRanges address.
    std::vector<std::vector<ImWchar>> glyph_ranges_;
};

}  // namespace caliper_ui
