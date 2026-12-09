#pragma once
// ============================================================================
// The Caliper Minerals icon in full colour, as an ImGui texture, for the start
// screen's rail. The PNG comes with the design token package
// (STERNBILD_ICON_CALIPER_PNG_256), which the build copies beside the
// executable (assets/icons) and into the macOS bundle (Resources/icons).
// ============================================================================

#include <imgui.h>

namespace caliper_host {

// The icon's PNG file name in those folders.
inline constexpr const char* kAppIconFile = "caliper-icon-minerals-256.png";

// The icon's texture in the current ImGui context, decoded and registered on
// the first call; null when no PNG reads or the renderer takes no textures.
// The context frees it when it shuts down.
ImTextureData* app_icon_texture();

}  // namespace caliper_host
