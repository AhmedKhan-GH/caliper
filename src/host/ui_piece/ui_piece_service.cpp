#include "ui_piece/ui_piece_service.h"

namespace caliper_ui {

void UiPieceService::cancel() {
    {
        std::lock_guard lock(mutex);
        stop = true;
        pending_ = {};
    }
    wake.notify_one();
}

void UiPieceService::request(Request work) {
    std::unique_lock lock(mutex);
    if (stop) return;
    pending_ = std::move(work);
    // A reentrant close can revoke a reply while the renderer still holds
    // the loan. Keep the stack alive until the renderer leaves that scope.
    wake.wait(lock, [&] { return !servicing_ && !pending_; });
}

bool UiPieceService::poll(Renderer& renderer, ImGuiContext* gui, ImPlotContext* plot, ImPlot3DContext* plot3d) {
    Request work;
    {
        std::lock_guard lock(mutex);
        if (!pending_ || stop) return false;
        servicing_ = true;
        work = std::exchange(pending_, {});
    }
    {
        UiPieceContextScope parent;
        UiPieceRenderOwner owner(&renderer.display);
        ImGui::SetCurrentContext(gui);
        ImPlot::SetCurrentContext(plot);
        ImPlot3D::SetCurrentContext(plot3d);
        if (renderer.scene) renderer.scene->set_key_spaces(spaces_);
        work(renderer);
        if (renderer.scene) {
            renderer.scene->set_key_spaces(nullptr);
            readback_ = renderer.scene->key_mask_readback_bytes();
        }
    }
    {
        std::lock_guard lock(mutex);
        servicing_ = false;
    }
    wake.notify_one();
    return true;
}

void UiPieceService::prepare(ImGuiContext& piece, unsigned int bank, std::uint64_t readback) {
    slots_.clear();
    masks_.clear();
    copies.clear();
    bank_ = bank;
    readback_ = readback;
    image_bytes_ = 0;
    texture_guard_ = false;
    if (!piece.PlatformIO.Platform_ClipboardUserData) return;
    piece.PlatformIO.Platform_ClipboardUserData = this;
    piece.PlatformIO.Platform_GetClipboardTextFn = [](ImGuiContext* ctx) -> const char* {
        auto& self = *static_cast<UiPieceService*>(ctx->PlatformIO.Platform_ClipboardUserData);
        if (!self.copies.empty()) return self.copies.back().c_str();
        self.paste_.clear();
        self.request([&](Renderer& r) {
            UiPieceContextScope saved;
            ImGui::SetCurrentContext(&r.display);
            if (const char* text = ImGui::GetClipboardText()) self.paste_ = text;
        });
        return self.paste_.c_str();
    };
    piece.PlatformIO.Platform_SetClipboardTextFn = [](ImGuiContext* ctx, const char* text) {
        auto& self = *static_cast<UiPieceService*>(ctx->PlatformIO.Platform_ClipboardUserData);
        self.copies.emplace_back(text);
    };
}

// The private draw list records an empty slot. Only the display knows the
// mutable texture record. It binds the slot after the frame returns.
ImTextureData* UiPieceService::bind(Renderer& r, ImTextureData* texture) {
    if (!texture) return nullptr;
    image_bytes_ = r.images.frame_bytes();
    auto* slot = &slots_.emplace_back();
    r.bindings.emplace(slot, texture);
    return slot;
}

ImTextureData* UiPieceService::acquire(int w, int h, const std::uint32_t* pixels) {
    ImTextureData* slot = nullptr;
    request([&](Renderer& r) { slot = bind(r, r.images.acquire(w, h, pixels)); });
    return slot;
}

ImTextureData* UiPieceService::resolve(std::string_view key, const UiSourceImageRequest& req, int* w, int* h) {
    ImTextureData* slot = nullptr;
    request([&](Renderer& r) { slot = bind(r, r.images.resolve(key, req, w, h)); });
    return slot;
}

UiSceneProvider::ResolvedTexture UiPieceService::resolve_source_texture(
    std::string_view panel, std::string_view key, const UiSourceImageRequest& req) {
    ResolvedTexture out;
    request([&](Renderer& r) {
        out = r.scene->resolve_source_texture(panel, key, req);
        r.images.retain_source_texture(std::move(out.cache_lease));
        texture_guard_ = r.scene->source_texture_guard_exceeded();
    });
    return out;
}

UiSceneProvider::BeginResult UiPieceService::begin_viewport(std::string_view panel, std::string_view id,
    ImVec2 min, ImVec2 max, const UiSceneOpts& opts, const UiCanvasInput& input, const UiLookColors& look) {
    BeginResult out;
    panel_.clear();
    request([&](Renderer& r) {
        r.scene->set_next_suppress_left_drag(suppress_);
        out = r.scene->begin_viewport(panel, id, min, max, opts, input, look);
    });
    return out;
}

void UiPieceService::stage_points(std::string_view id, const UiScenePoints& points) {
    request([&](Renderer& r) { r.scene->stage_points(id, points); });
}
void UiPieceService::stage_lines(std::string_view id, const UiSceneLines& lines) {
    request([&](Renderer& r) { r.scene->stage_lines(id, lines); });
}
void UiPieceService::stage_points_source(std::string_view id, const UiSceneSourcePoints& points) {
    request([&](Renderer& r) { r.scene->stage_points_source(id, points); });
}
void UiPieceService::stage_lines_source(std::string_view id, const UiSceneSourceLines& lines) {
    request([&](Renderer& r) { r.scene->stage_lines_source(id, lines); });
}
std::pair<float, float> UiPieceService::world_to_pixels(double x, double y, double z) const {
    std::pair<float, float> out;
    const_cast<UiPieceService*>(this)->request([&](Renderer& r) { out = r.scene->world_to_pixels(x, y, z); });
    return out;
}
std::tuple<double, double, double> UiPieceService::pixels_to_world(float x, float y, double z) const {
    std::tuple<double, double, double> out;
    const_cast<UiPieceService*>(this)->request([&](Renderer& r) { out = r.scene->pixels_to_world(x, y, z); });
    return out;
}
void UiPieceService::suppress_left_drag_camera() {
    request([](Renderer& r) { r.scene->suppress_left_drag_camera(); });
}
void UiPieceService::stage_region_gesture(const UiRegionGesture& gesture) {
    request([&](Renderer& r) { r.scene->stage_region_gesture(gesture); });
}
void UiPieceService::pre_render_writes_ex(std::string_view panel, const std::vector<UiStateWrite>& state,
    const std::vector<UiPickWrite>& picks, const std::vector<UiHoverWrite>& hovers,
    const std::vector<UiCursorWrite>& cursor) {
    panel_ = panel;
    state_ = state;
    picks_ = picks;
    hovers_ = hovers;
    cursor_ = cursor;
}

UiSceneInput UiPieceService::finish_viewport(ImDrawList* list) {
    UiSceneInput out;
    request([&](Renderer& r) {
        // Preview and drawing must use the same display-owned evaluator.
        if (!panel_.empty()) r.scene->pre_render_writes_ex(panel_, state_, picks_, hovers_, cursor_);
        out = r.scene->finish_viewport(list);
        r.images.retain_source_texture(r.scene->take_viewport_texture_lease());
        if (spaces_)
            for (const auto& [name, space] : *spaces_)
                if (auto mask = r.scene->key_mask_snapshot(name)) masks_[name] = std::move(mask);
    });
    return out;
}

void UiPieceService::abort_viewport() {
    request([](Renderer& r) { r.scene->abort_viewport(); });
}

std::shared_ptr<const caliper_pick::MaskSnapshot> UiPieceService::key_mask_snapshot(std::string_view space) {
    const auto it = masks_.find(std::string(space));
    return it == masks_.end() ? nullptr : it->second;
}

} // namespace caliper_ui
