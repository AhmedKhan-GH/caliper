#include "live/live_vulkan.h"
#include "live/live_views_state.h"
#include "embed/render_stats.h"

namespace caliper_live {

bool show_vulkan_slot(CaliperCore* core, const std::string& name,
                      const std::shared_ptr<caliper_host::VulkanSlotFrame>& frame,
                      float low, float high, std::string& error) {
    using namespace caliper_live_views;
    // B1 validates the payload range, shape, scalar type and device before
    // submission. Adopt a replacement only after its Vulkan fence completes.
    if (!frame || !frame->texture() || !frame->payload()) {
        error = "The Vulkan slot has no completed texture.";
        return false;
    }
    const auto& s = frame->slot().snapshot;
    auto* live = find(core, name.c_str());
    auto* image = static_cast<caliper_embed_views::TensorView*>(nullptr);
    for (auto& item : core->views)
        if (item.name == name) image = &item;
    if ((image && !image->slot) || (live && live->kind != int32_t(s.kind))) {
        error = "Another view already uses this live slot name.";
        return false;
    }
    if (!live) {
        if (!core->live_views) core->live_views = new CaliperLiveViewsState;
        auto view = std::make_unique<View>();
        view->name = name;
        view->kind = s.kind;
        live = view.get();
        core->live_views->views.push_back(std::move(view));
    }
    if (!image) {
        image = &core->views.emplace_back();
        image->name = name;
    }
    image->slot = frame;
    image->tex = 0;  // Each UI frame registers its own use before the draw.
    image->mapped = s.kind == CALIPER_LIVE_KIND_HEATMAP;
    image->w = int(s.shape[1]);
    image->h = int(s.shape[0]);
    image->colormap = s.colormap;
    image->vmin = low;
    image->vmax = high;
    image->flags = s.flags & CALIPER_LIVE_SNAP_RAW ? CALIPER_VIEW_FLAG_RAW : 0;
    image->device = CALIPER_DEV_CUDA;
    image->imported = true;
    image->path = "vulkan-host";
    ++image->creates;
    ++image->updates;
    live->owns_v12 = true;
    live->imported = true;
    live->path = image->path;
    live->tex_buf = frame.get();
    live->tex_cpu = static_cast<const uint8_t*>(frame->payload());
    live->vmin = low;
    live->vmax = high;
    live->seq = s.seq;
    live->step = s.step;
    live->stamp_ns = s.stamp_ns;
    ++live->updates;
    caliper_stats::begin_update(core, name);
    return true;
}

}  // namespace caliper_live
