#include "ui_piece/ui_piece_fonts.h"

#include <imgui_internal.h>

#include <algorithm>
#include <cstring>

namespace caliper_ui {
namespace {

bool same_ranges(const ImWchar* a, const ImWchar* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    while (*a == *b) {
        if (*a == 0) return true;
        ++a;
        ++b;
    }
    return false;
}

bool same_source_settings(const ImFontConfig& a, const ImFontConfig& b) {
    return std::strncmp(a.Name, b.Name, sizeof(a.Name)) == 0
        && a.FontDataSize == b.FontDataSize
        && a.MergeMode == b.MergeMode
        && a.PixelSnapH == b.PixelSnapH
        && a.OversampleH == b.OversampleH
        && a.OversampleV == b.OversampleV
        && a.EllipsisChar == b.EllipsisChar
        && a.SizePixels == b.SizePixels
        && same_ranges(a.GlyphRanges, b.GlyphRanges)
        && same_ranges(a.GlyphExcludeRanges, b.GlyphExcludeRanges)
        && a.GlyphOffset.x == b.GlyphOffset.x
        && a.GlyphOffset.y == b.GlyphOffset.y
        && a.GlyphMinAdvanceX == b.GlyphMinAdvanceX
        && a.GlyphMaxAdvanceX == b.GlyphMaxAdvanceX
        && a.GlyphExtraAdvanceX == b.GlyphExtraAdvanceX
        && a.FontNo == b.FontNo
        && a.FontLoaderFlags == b.FontLoaderFlags
        && a.RasterizerMultiply == b.RasterizerMultiply
        && a.RasterizerDensity == b.RasterizerDensity
        && a.ExtraSizeScale == b.ExtraSizeScale
        && a.Flags == b.Flags
        && a.FontLoader == b.FontLoader;
}

bool same_font_settings(const ImFont& a, const ImFont& b) {
    return a.Flags == b.Flags
        && a.LegacySize == b.LegacySize
        && a.EllipsisChar == b.EllipsisChar
        && a.FallbackChar == b.FallbackChar
        && a.EllipsisAutoBake == b.EllipsisAutoBake
        && std::equal(a.RemapPairs.Data.begin(), a.RemapPairs.Data.end(),
                      b.RemapPairs.Data.begin(), b.RemapPairs.Data.end(),
                      [](const ImGuiStoragePair& x, const ImGuiStoragePair& y) {
                          return x.key == y.key && x.val_i == y.val_i;
                      });
}

}  // namespace

ImFont* UiPieceFonts::remap(const ImFont* host_font) const {
    const auto it = std::find(source_fonts_.begin(), source_fonts_.end(), host_font);
    return it == source_fonts_.end() ? nullptr : atlas_->Fonts[it - source_fonts_.begin()];
}

bool UiPieceFonts::matches(const ImFontAtlas& source) const {
    if (&source != source_atlas_
        || source.FontNextUniqueID != source_next_font_id_
        || source.Fonts.Size != static_cast<int>(source_fonts_.size())
        || source.Sources.Size != static_cast<int>(source_data_.size())
        || source.Flags != atlas_->Flags
        || source.TexDesiredFormat != atlas_->TexDesiredFormat
        || source.TexGlyphPadding != atlas_->TexGlyphPadding
        || source.TexMinWidth != atlas_->TexMinWidth
        || source.TexMinHeight != atlas_->TexMinHeight
        || source.TexMaxWidth != atlas_->TexMaxWidth
        || source.TexMaxHeight != atlas_->TexMaxHeight
        || source.FontLoaderFlags != atlas_->FontLoaderFlags) {
        return false;
    }

    // Private NewFrame may already have installed a built-in default while
    // the host atlas still has no configured sources.
    if (source.Fonts.empty()) return true;
    if (source.FontLoader != atlas_->FontLoader) return false;

    for (int i = 0; i < source.Fonts.Size; ++i) {
        if (source.Fonts[i] != source_fonts_[i]
            || !same_font_settings(*source.Fonts[i], *atlas_->Fonts[i])) {
            return false;
        }
    }
    for (int i = 0; i < source.Sources.Size; ++i) {
        const ImFontConfig& face = source.Sources[i];
        const ImFontConfig& copy = atlas_->Sources[i];
        if (face.FontData != source_data_[i] || remap(face.DstFont) != copy.DstFont
            || !same_source_settings(face, copy)) {
            return false;
        }
    }
    return true;
}

bool UiPieceFonts::rebuild(const ImFontAtlas& source, ImFontAtlas& dest) {
    for (const ImFont* font : source.Fonts) {
        if (font->Sources.empty()) return false;
    }

    source_atlas_ = nullptr;
    source_fonts_.clear();
    source_data_.clear();
    dest.ClearFonts();
    glyph_ranges_.clear();
    dest.Flags = source.Flags;
    dest.TexDesiredFormat = source.TexDesiredFormat;
    dest.TexGlyphPadding = source.TexGlyphPadding;
    dest.TexMinWidth = source.TexMinWidth;
    dest.TexMinHeight = source.TexMinHeight;
    dest.TexMaxWidth = source.TexMaxWidth;
    dest.TexMaxHeight = source.TexMaxHeight;
    dest.FontLoaderFlags = source.FontLoaderFlags;
    dest.SetFontLoader(source.FontLoader);

    // A rebuild changes the packing. Give it a new texture identity and let
    // the normal texture retirement path handle any geometry with older UVs.
    if (dest.TexData) {
        ImFontAtlasTextureAdd(&dest, ImUpperPowerOfTwo(dest.TexMinWidth),
                             ImUpperPowerOfTwo(dest.TexMinHeight));
    }

    glyph_ranges_.reserve(source.Sources.Size);
    for (const ImFontConfig& face : source.Sources) {
        ImFontConfig cfg = face;
        cfg.DstFont = face.MergeMode ? remap(face.DstFont) : nullptr;
        cfg.FontLoaderData = nullptr;
        if (face.GlyphRanges) {
            const ImWchar* end = face.GlyphRanges;
            while (*end) ++end;
            glyph_ranges_.emplace_back(face.GlyphRanges, end + 1);
            cfg.GlyphRanges = glyph_ranges_.back().data();
        }
        // AddFont owns the copy, including on its failure path.
        if (face.FontData) {
            cfg.FontData = ImGui::MemAlloc(face.FontDataSize);
            std::memcpy(cfg.FontData, face.FontData, face.FontDataSize);
            cfg.FontDataOwnedByAtlas = true;
        }
        if (!dest.AddFont(&cfg)) {
            source_fonts_.clear();
            return false;
        }
        if (!face.MergeMode) source_fonts_.push_back(face.DstFont);
        source_data_.push_back(face.FontData);
    }

    for (const ImFont* font : source.Fonts) {
        ImFont& copy = *remap(font);
        if (same_font_settings(*font, copy)) continue;
        copy.ClearOutputData();
        copy.Flags = font->Flags;
        copy.LegacySize = font->LegacySize;
        copy.EllipsisChar = font->EllipsisChar;
        copy.FallbackChar = font->FallbackChar;
        copy.EllipsisAutoBake = font->EllipsisAutoBake;
        copy.RemapPairs.Data = font->RemapPairs.Data;
    }

    source_atlas_ = &source;
    source_next_font_id_ = source.FontNextUniqueID;
    return true;
}

bool UiPieceFonts::prepare(const ImGuiContext& host, ImGuiContext& piece) {
    const ImFontAtlas& source = *host.IO.Fonts;
    atlas_ = piece.IO.Fonts;
    if (!matches(source) && !rebuild(source, *atlas_)) return false;

    piece.Style = host.Style;
    ImFont* inherited_font = host.WithinFrameScope ? remap(host.Font) : nullptr;
    // NewFrame picks up the piece's frame default. Use the active font scope
    // and its unscaled size in place of the host's next-frame defaults.
    if (host.WithinFrameScope && host.Font) {
        piece.Style.FontSizeBase = host.FontSizeBase;
        piece.Style._NextFrameFontSizeBase = 0.0f;
        if (host.CurrentWindow)
            piece.Style.FontScaleMain *= host.CurrentWindow->FontWindowScale;
    }
    piece.IO.FontDefault = inherited_font ? inherited_font : remap(host.IO.FontDefault);
#ifndef IMGUI_DISABLE_OBSOLETE_FUNCTIONS
    piece.IO.FontGlobalScale = host.IO.FontGlobalScale;
    for (int i = 0; i < source.Fonts.Size; ++i)
        atlas_->Fonts[i]->Scale = source.Fonts[i]->Scale;
#endif
    return true;
}

}  // namespace caliper_ui
