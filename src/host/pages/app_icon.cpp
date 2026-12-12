#include "pages/app_icon.h"

#include "app_paths.h"

#include <imgui_internal.h>   // RegisterUserTexture, context hooks

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

// stb_image with static linkage and its PNG decoder only, as
// src/builder/loaders/image.cpp compiles it, so the two copies cannot clash.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wsign-compare"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include <stb_image.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace caliper_host {

namespace {

namespace fs = std::filesystem;

struct IconState {
    ImGuiContext* context = nullptr;   // the context the texture is registered with
    ImTextureData* texture = nullptr;  // decoded once per context; null when none read
};

IconState& state() {
    static IconState s;
    return s;
}

// The context's shutdown: the renderer has released the GPU texture by now.
void release_icon(ImGuiContext* context, ImGuiContextHook*) {
    IconState& s = state();
    if (s.context != context) return;
    if (s.texture) {
        ImGui::UnregisterUserTexture(s.texture);
        context->PlatformIO.Textures.find_erase(s.texture);
        IM_DELETE(s.texture);
    }
    s = IconState{};
}

std::vector<unsigned char> read_icon_file() {
    std::vector<std::string> candidates;
    if (const std::string res = caliper::bundle_resources_dir(); !res.empty())
        candidates.push_back((fs::path(res) / "icons" / kAppIconFile).string());
    if (const std::string exe = caliper::executable_dir(); !exe.empty())
        candidates.push_back((fs::path(exe) / "assets" / "icons" / kAppIconFile).string());
    for (const std::string& path : candidates) {
        std::ifstream in(path, std::ios::binary);
        if (!in) continue;
        return std::vector<unsigned char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    return {};
}

}  // namespace

ImTextureData* app_icon_texture() {
    ImGuiContext* context = ImGui::GetCurrentContext();
    if (!context) return nullptr;
    IconState& s = state();
    if (s.context == context) return s.texture;
    if (s.context != nullptr) return nullptr;   // another context holds it
    s.context = context;
    ImGuiContextHook hook;
    hook.Type = ImGuiContextHookType_Shutdown;
    hook.Callback = release_icon;
    ImGui::AddContextHook(context, &hook);
    if ((ImGui::GetIO().BackendFlags & ImGuiBackendFlags_RendererHasTextures) == 0) return nullptr;

    const std::vector<unsigned char> bytes = read_icon_file();
    if (bytes.empty() || bytes.size() > static_cast<size_t>(INT32_MAX)) return nullptr;
    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels, 4);
    if (!pixels) return nullptr;
    ImTextureData* t = IM_NEW(ImTextureData)();
    t->Create(ImTextureFormat_RGBA32, w, h);
    std::memcpy(t->GetPixels(), pixels, static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
    stbi_image_free(pixels);
    t->UseColors = true;
    ImGui::RegisterUserTexture(t);
    s.texture = t;
    return t;
}

}  // namespace caliper_host
