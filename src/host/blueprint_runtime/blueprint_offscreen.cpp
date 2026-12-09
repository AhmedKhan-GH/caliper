#include "ui_piece/ui_clock.h"
// blueprint_offscreen.cpp: a blueprint or one panel drawn into an offscreen canvas
// (blueprint_offscreen.h).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "pick_mask.h"
#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_entities.h"
#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/component_kit.h"

#include "../../caliper_codes.gen.h"
#include "core_lifecycle.h"
#include "export_service.h"
#include "live/live_scene.h"
#include "live/ui_scene_host.h"
#include "renderer/host_renderer.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui_piece/ui_vm.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include <caliper_builder/blueprint/control.h>
#include <caliper_builder/source_gate.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/values.h>

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>

namespace caliper_host {

namespace blueprint = caliper_builder::blueprint;

namespace {
// The canvas whose atlas sternbild::fonts() points into, when one loaded the
// house faces itself.
BlueprintOffscreen* g_font_owner = nullptr;

std::string format_budget_ms(double ms) {
    char buf[64];
    if (ms > 0.0 && ms < 0.001) {
        std::snprintf(buf, sizeof buf, "%.6g", ms);
        return buf;
    }
    std::snprintf(buf, sizeof buf, "%.3f", ms);
    std::string s(buf);
    if (const std::size_t dot = s.find('.'); dot != std::string::npos) {
        while (s.size() > dot + 2 && s.back() == '0') s.pop_back();
    }
    return s;
}

std::string format_measured_ms(double ms) {
    char buf[64];
    if (ms > 0.0 && ms < 0.01) {
        std::snprintf(buf, sizeof buf, "%.4f", ms);
        std::string s(buf);
        if (const std::size_t dot = s.find('.'); dot != std::string::npos) {
            while (s.size() > dot + 3 && s.back() == '0') s.pop_back();
        }
        return s;
    }
    std::snprintf(buf, sizeof buf, "%.2f", ms);
    return buf;
}
}  // namespace

// The caller's contexts, put back on destruction.
struct BlueprintOffscreen::Saved {
    ImGuiContext* imgui = ImGui::GetCurrentContext();
    ImPlotContext* implot = ImPlot::GetCurrentContext();
    ImPlot3DContext* implot3d = ImPlot3D::GetCurrentContext();
    ~Saved() {
        ImGui::SetCurrentContext(imgui);
        ImPlot::SetCurrentContext(implot);
        ImPlot3D::SetCurrentContext(implot3d);
    }
};

struct BlueprintOffscreen::SceneHostHolder {
    std::unique_ptr<caliper_gfx::Backend> gfx;
    caliper_live_views::UiSceneHost host;
    ~SceneHostHolder() {
        host.reset();
        gfx.reset();
    }
};

std::unique_ptr<BlueprintOffscreen> BlueprintOffscreen::create(int width, int height, float text_scale, std::string* why) {
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384) {
        if (why) *why = "the canvas size " + std::to_string(width) + "x" + std::to_string(height) + " is out of range";
        return nullptr;
    }
    Saved saved;
    if (!saved.imgui && g_font_owner) {
        if (why) *why = "another offscreen canvas holds the house faces; draw with that one";
        return nullptr;
    }
    std::unique_ptr<BlueprintOffscreen> c(new BlueprintOffscreen());
    c->w_ = width;
    c->h_ = height;
    // A shared atlas when another context is current: the house faces of
    // sternbild::fonts() live in it.
    ImFontAtlas* shared = saved.imgui ? ImGui::GetIO().Fonts : nullptr;
    c->imgui_ = ImGui::CreateContext(shared);
    ImGui::SetCurrentContext(c->imgui_);
    c->implot_ = ImPlot::CreateContext();
    ImPlot::SetCurrentContext(c->implot_);
    c->implot3d_ = ImPlot3D::CreateContext();
    ImPlot3D::SetCurrentContext(c->implot3d_);
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.AddFocusEvent(true);
    if (!shared) {
        sternbild::FontPaths fonts = sternbild::default_font_paths();
        fonts.display_font.clear();   // the wordmark's face; a blueprint has no wordmark
        sternbild::load_fonts(fonts);
        c->owns_fonts_ = true;
        g_font_owner = c.get();
    } else if (sternbild::fonts().ui) {
        io.FontDefault = sternbild::fonts().ui;
    }
    sternbild::apply_style();
    c->look_ = house_blueprint_look(text_scale);

    // The renderer's offscreen canvas: Metal on macOS, Vulkan on Windows. There
    // is no fallback renderer, so a renderer that is not there or cannot start
    // is refused with its reason, as in `caliper shot`.
    std::string refusal;
    c->renderer_ = core_select_renderer(&refusal);
    if (!c->renderer_) {
        if (why) *why = refusal;
        return nullptr;
    }
    if (!c->renderer_->canvas_init(nullptr, HostRenderer::CANVAS_OFFSCREEN, width, height)) {
        if (why)
            *why = renderer_start_refusal(c->renderer_->name(), c->renderer_->start_error()) + " (a " +
                   std::to_string(width) + "x" + std::to_string(height) + " canvas)";
        return nullptr;
    }
    c->canvas_ = true;
    c->textures_ = std::make_unique<BlueprintTextures>();
    c->scene_holder_ = std::make_unique<SceneHostHolder>();
    void* dev = c->renderer_->native_device();
    void* q = c->renderer_->native_queue();
    SceneHostHolder* holder = c->scene_holder_.get();
    auto opener = [dev, q](std::unique_ptr<caliper_gfx::Backend>* owned,
                           caliper_gfx::Backend** out_gfx,
                           const caliper_gfx::ProgramDesc** out_programs) -> bool {
#if defined(__APPLE__)
        if (!dev || !q || !owned || !out_gfx || !out_programs) return false;
        if (!*owned) *owned = caliper_gfx::make_metal_backend(dev, q);
        if (!*owned) return false;
        *out_gfx = owned->get();
        *out_programs = caliper_gfx::shaders::kMetalPrograms;
        return true;
#else
        (void)dev;
        (void)q;
        (void)owned;
        (void)out_gfx;
        (void)out_programs;
        return false;
#endif
    };
    holder->host.set_backend_opener(
        [holder, opener](caliper_gfx::Backend** out_gfx, const caliper_gfx::ProgramDesc** out_programs) {
            return opener(&holder->gfx, out_gfx, out_programs);
        });
    set_component_scene_provider(&holder->host);
    set_component_backend_opener(opener);
    return c;
}

BlueprintOffscreen::~BlueprintOffscreen() {
    if (g_font_owner == this) g_font_owner = nullptr;
    if (!imgui_) return;
    Saved saved;
    ImGui::SetCurrentContext(imgui_);
    ImPlot::SetCurrentContext(implot_);
    ImPlot3D::SetCurrentContext(implot3d_);
    // Detach and release offscreen scene host before destroying renderer / contexts.
    set_component_scene_provider(nullptr);
    set_component_backend_opener({});
    scene_holder_.reset();
    // In `caliper shot`'s order: the canvas (its ImGui backend destroys the
    // textures it made), then the textures' records, then the contexts.
    if (canvas_) renderer_->canvas_shutdown();
    textures_.reset();
    renderer_.reset();
    if (implot3d_) ImPlot3D::DestroyContext(implot3d_);
    if (implot_) ImPlot::DestroyContext(implot_);
    ImGui::DestroyContext(imgui_);
    // A context of the caller's that was current is put back by `saved`;
    // ours must not be.
    if (saved.imgui == imgui_) saved.imgui = nullptr;
    if (saved.implot == implot_) saved.implot = nullptr;
    if (saved.implot3d == implot3d_) saved.implot3d = nullptr;
}

const char* BlueprintOffscreen::renderer_name() const { return renderer_ ? renderer_->name() : ""; }

void* BlueprintOffscreen::native_device() const { return renderer_ ? renderer_->native_device() : nullptr; }

void* BlueprintOffscreen::native_queue() const { return renderer_ ? renderer_->native_queue() : nullptr; }

bool BlueprintOffscreen::resize(int width, int height) {
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384 || !canvas_) return false;
    if (width == w_ && height == h_) return true;
    Saved saved;
    ImGui::SetCurrentContext(imgui_);
    renderer_->canvas_resize(width, height);
    w_ = width;
    h_ = height;
    return true;
}

void BlueprintOffscreen::with_context(const std::function<void()>& fn) {
    Saved saved;
    ImGui::SetCurrentContext(imgui_);
    ImPlot::SetCurrentContext(implot_);
    ImPlot3D::SetCurrentContext(implot3d_);
    fn();
}

bool BlueprintOffscreen::render_step(float dt, const std::function<void(ImGuiIO&)>& input,
                                     const std::function<void(const ImRect&)>& draw, std::vector<uint8_t>* rgba,
                                     std::string* why) {
    if (!canvas_) {
        if (why) *why = "no canvas";
        return false;
    }
    Saved saved;
    ImGui::SetCurrentContext(imgui_);
    ImPlot::SetCurrentContext(implot_);
    ImPlot3D::SetCurrentContext(implot3d_);
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2((float)w_, (float)h_);
    io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
    io.DeltaTime = std::clamp(std::isfinite(dt) ? dt : (1.0f / 60.0f), 0.001f, 1.0f);
    if (input) input(io);
    textures_->collect();
    renderer_->canvas_new_frame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin("##blueprint.canvas", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar(2);
    draw(ImRect(ImVec2(0, 0), io.DisplaySize));
    ImGui::End();
    renderer_->canvas_render();
    if (rgba) {
        rgba->assign((size_t)w_ * (size_t)h_ * 4, 0);
        if (!renderer_->canvas_read_pixels(rgba->data(), w_ * 4)) {
            if (why) *why = std::string("could not read the frame back from the ") + renderer_->name() + " renderer";
            return false;
        }
        for (size_t i = 3; i < rgba->size(); i += 4) (*rgba)[i] = 255;
    }
    return true;
}

bool BlueprintOffscreen::render(int frames, const std::function<void(const ImRect&)>& draw, std::vector<uint8_t>* rgba,
                                std::string* why) {
    const int n = std::max(1, frames);
    for (int f = 0; f < n; ++f) {
        if (!render_step(1.0f / 60.0f, nullptr, draw, (f + 1 == n) ? rgba : nullptr, why)) return false;
    }
    return true;
}

// ---- panel.render ---------------------------------------------------------------------

OffscreenPanelRenderer::OffscreenPanelRenderer(BlueprintOffscreen* canvas, float text_scale, PrepareLimits limits)
    : shared_(canvas), text_scale_(text_scale), limits_(limits) {}

OffscreenPanelRenderer::~OffscreenPanelRenderer() = default;

PanelPng OffscreenPanelRenderer::render_panel(const blueprint::Blueprint& s, const caliper_builder::PanelData& data, int width,
                                              int height) {
    PanelPng out;
    const blueprint::Panel* panel = s.find_panel(data.panel);
    if (!panel) {
        out.error = "The blueprint has no panel " + data.panel + ".";
        return out;
    }
    std::string why;
    if (!shared_ && !own_) own_ = BlueprintOffscreen::create(width, height, text_scale_, &why);
    BlueprintOffscreen* const canvas_ = shared_ ? shared_ : own_.get();
    if (!canvas_) {
        out.error = "The panel cannot be drawn off screen: " + why + ".";
        return out;
    }
    if (!canvas_->resize(width, height)) {
        out.error = "The size " + std::to_string(width) + "x" + std::to_string(height) + " cannot be drawn.";
        return out;
    }
    BlueprintColorKey key;
    key.reset(s);
    BlueprintPanelView view;
    view.data = prepare_panel(s, *panel, data, limits_);
    view.source_gate = caliper::source_gate(data.sources);
    view.key = &key;
    // The annotations, the cursor line and the bound texts, as the page draws them.
    BlueprintLiveHost host;
    host.values = values_;
    host.history = history_;
    host.blueprint = &s;
    host.sources = sources_;
    view.blueprint_panel = panel;
    view.instruments = &host;
    std::unique_ptr<OffscreenUiSession> ui_session;
    if (panel->primitive == blueprint::Primitive::ui) {
        ui_session = std::make_unique<OffscreenUiSession>(
            s, panel->id, view.data.ui, values_, history_,
            canvas_->native_device(), canvas_->native_queue(), workspace_);
        view.ui = [&ui_session](const ImRect& content, const BlueprintLook& look) {
            return ui_session->draw(content, look);
        };
    }
    std::vector<uint8_t> rgba;
    const bool drawn = canvas_->render(
        3,
        [&](const ImRect& area) {
            const BlueprintPanelFrame f = draw_blueprint_panel(view, area, canvas_->look(), canvas_->textures());
            if (view.source_gate.complete()) draw_panel_overlays(*panel, f.content, canvas_->look(), host);
        },
        &rgba, &why);
    canvas_->with_context([&] {
        view.ui = nullptr;
        ui_session.reset();
        canvas_->textures().release(view.texture);
    });
    if (!drawn) {
        out.error = "The panel could not be drawn: " + why + ".";
        return out;
    }
    if (!export_encode_png(rgba.data(), (uint32_t)width, (uint32_t)height, &out.png)) {
        out.error = "The panel's image could not be encoded as PNG.";
        return out;
    }
    out.width = width;
    out.height = height;
    return out;
}

caliper_builder::CommandOutput panel_render_output(const PanelPng& png) {
    if (!png.ok())
        return caliper_builder::CommandOutput::fail(caliper_builder::Error(caliper_codes::kPanelRenderFailed, png.error));
    return caliper_builder::CommandOutput::ok(
        {{"png_base64", blueprint_base64(png.png)}, {"width", png.width}, {"height", png.height}});
}

namespace {

void push_unique_str(std::vector<std::string>& dst, std::string value) {
    if (value.empty()) return;
    if (std::find(dst.begin(), dst.end(), value) == dst.end()) dst.push_back(std::move(value));
}

std::string check_source_origin(const blueprint::Blueprint& bp, const std::string& source_id) {
    std::string cur = source_id;
    const std::size_t max_hops = bp.sources.size() + 1;
    for (std::size_t hop = 0; hop < max_hops; ++hop) {
        const blueprint::Source* src = bp.find_source(cur);
        if (!src) return {};
        if (src->catalog) return *src->catalog;
        if (!src->from) return {};
        cur = *src->from;
    }
    return {};
}

bool is_eval_origin(const std::string& origin) {
    return caliper::is_on_demand_catalog(origin);
}

std::string binding_root_source(const std::string& binding) {
    const std::size_t dot = binding.find('.');
    return dot == std::string::npos ? binding : binding.substr(0, dot);
}

std::string unwrap_ui_source_slot(const std::string& entry) {
    if (entry.rfind("sources.", 0) == 0) {
        const std::size_t lp = entry.find('(');
        const std::size_t rp = entry.rfind(')');
        if (lp != std::string::npos && rp != std::string::npos && rp > lp + 1) {
            return entry.substr(lp + 1, rp - lp - 1);
        }
    }
    return entry;
}

std::string slot_origin(const blueprint::Blueprint& bp, const blueprint::Panel& panel, const std::string& slot_name) {
    const std::string unwrapped = unwrap_ui_source_slot(slot_name);
    const auto it = panel.bind.find(unwrapped);
    if (it == panel.bind.end() || it->second.bindings.empty()) return {};
    return check_source_origin(bp, binding_root_source(it->second.bindings.front()));
}

// The evaluation source that `text` names. A name in prose can end with the period of its sentence, which is
// dropped, unless the blueprint has a source of that very name: a key may end with a dot.
std::string extract_eval_identifier(const std::string& text, const blueprint::Blueprint* bp = nullptr) {
    constexpr std::string_view kPrefix = caliper::kOnDemandCatalogPrefix;
    const std::size_t pos = text.find(kPrefix);
    if (pos == std::string::npos) return {};
    std::size_t end = pos + kPrefix.size();
    while (end < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[end]);
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.' || c == ':') {
            ++end;
        } else {
            break;
        }
    }
    const std::size_t full = end;
    while (end > pos + kPrefix.size() && text[end - 1] == '.') --end;
    if (bp) {
        for (const auto& source : bp->sources) {
            if (!source.catalog || source.catalog->size() <= end - pos || source.catalog->size() > full - pos) continue;
            if (text.compare(pos, source.catalog->size(), *source.catalog) == 0) return *source.catalog;
        }
    }
    return text.substr(pos, end - pos);
}

std::string eval_error_source(const blueprint::Blueprint& bp,
                              const blueprint::Panel& panel,
                              const caliper_builder::Error& err) {
    if (const std::string id = extract_eval_identifier(err.where, &bp); !id.empty()) return id;
    if (!err.where.empty()) {
        const std::string src_origin = check_source_origin(bp, err.where);
        if (is_eval_origin(src_origin)) return src_origin;
        const std::string bind_origin = slot_origin(bp, panel, err.where);
        if (is_eval_origin(bind_origin)) return bind_origin;
    }
    if (const std::string id = extract_eval_identifier(err.message, &bp); !id.empty()) return id;
    return {};
}

bool is_string_column_type(const std::string& type) {
    std::string up;
    up.reserve(type.size());
    for (unsigned char c : type) up.push_back(static_cast<char>(std::toupper(c)));
    return up.find("CHAR") != std::string::npos || up.find("TEXT") != std::string::npos ||
           up.find("STRING") != std::string::npos || up.find("BLOB") != std::string::npos ||
           up.find("UUID") != std::string::npos || up.find("JSON") != std::string::npos;
}

bool is_nonfinite_token(const std::string& s) {
    return s == "nan" || s == "NaN" || s == "-nan" || s == "-NaN" || s == "inf" || s == "Inf" || s == "-inf" ||
           s == "-Inf" || s == "Infinity" || s == "-Infinity";
}

bool tensor_has_nonfinite(const caliper_builder::TensorData& t) {
    if (!t.valid()) return false;
    const std::size_t n = t.numel();
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(t.element(i))) return true;
    }
    return false;
}

bool cell_is_nonfinite(const nlohmann::json& cell, bool is_string_col) {
    if (cell.is_number()) return !std::isfinite(cell.get<double>());
    if (!is_string_col && cell.is_string()) return is_nonfinite_token(cell.get_ref<const std::string&>());
    return false;
}

void scan_slot_data(const blueprint::Blueprint& bp,
                    const caliper_builder::SlotData& slot,
                    std::vector<std::string>& empty_sources,
                    std::vector<std::string>& nan_sources) {
    const std::string label = !slot.binding.empty() ? slot.binding : slot.slot;
    const std::string origin = check_source_origin(bp, slot.source);
    const bool eval_src = is_eval_origin(origin);

    if (slot.kind == caliper_builder::SlotData::Kind::tensor) {
        if (!slot.tensor.valid() || slot.tensor.numel() == 0) {
            push_unique_str(empty_sources, eval_src ? origin : label);
            return;
        }
        if (tensor_has_nonfinite(slot.tensor) || tensor_has_nonfinite(slot.steps)) {
            push_unique_str(nan_sources, label);
        }
        for (const auto& [gname, gt] : slot.geometry) {
            if (tensor_has_nonfinite(gt)) push_unique_str(nan_sources, label + "." + gname);
        }
        return;
    }

    if (!slot.values.is_array() || slot.values.empty()) {
        push_unique_str(empty_sources, eval_src ? origin : label);
        return;
    }

    if (slot.kind == caliper_builder::SlotData::Kind::column) {
        const bool str_col = !slot.columns.empty() && is_string_column_type(slot.columns.front().type);
        for (const auto& cell : slot.values) {
            if (cell_is_nonfinite(cell, str_col)) {
                push_unique_str(nan_sources, label);
                break;
            }
        }
        return;
    }

    // Kind::table: array of row arrays.
    std::vector<bool> str_cols;
    str_cols.reserve(slot.columns.size());
    for (const auto& col : slot.columns) str_cols.push_back(is_string_column_type(col.type));
    bool found_nan = false;
    for (const auto& row : slot.values) {
        if (!row.is_array()) continue;
        for (std::size_t c = 0; c < row.size(); ++c) {
            const bool str_col = c < str_cols.size() ? str_cols[c] : false;
            if (cell_is_nonfinite(row[c], str_col)) {
                const std::string col_label = c < slot.columns.size() ? (label + "." + slot.columns[c].name) : label;
                push_unique_str(nan_sources, col_label);
                found_nan = true;
                break;
            }
        }
        if (found_nan) break;
    }
}

bool find_tab_choices_for_panel(const blueprint::LayoutNode& node,
                                const std::string& target_id,
                                const std::string& path,
                                BlueprintTabChoice& out,
                                int depth = 0) {
    if (depth > 64) return false;
    if (node.kind == blueprint::LayoutNode::Kind::panel) return node.panel == target_id;
    for (std::size_t i = 0; i < node.children.size(); ++i) {
        const std::string cp = path.empty() ? std::to_string(i) : (path + "." + std::to_string(i));
        if (find_tab_choices_for_panel(node.children[i], target_id, cp, out, depth + 1)) {
            if (node.kind == blueprint::LayoutNode::Kind::tabs) out[path] = static_cast<int>(i);
            return true;
        }
    }
    return false;
}

bool content_area_is_blank(const std::vector<uint8_t>& rgba, int img_w, int img_h, const ImRect& content) {
    if (rgba.size() < static_cast<std::size_t>(img_w) * static_cast<std::size_t>(img_h) * 4u) return false;
    const int x0 = std::clamp(static_cast<int>(std::floor(content.Min.x)) + 1, 0, img_w);
    const int y0 = std::clamp(static_cast<int>(std::floor(content.Min.y)) + 1, 0, img_h);
    const int x1 = std::clamp(static_cast<int>(std::ceil(content.Max.x)) - 1, 0, img_w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(content.Max.y)) - 1, 0, img_h);
    if (x1 - x0 < 2 || y1 - y0 < 2) return false;

    uint8_t min_r = 255, max_r = 0;
    uint8_t min_g = 255, max_g = 0;
    uint8_t min_b = 255, max_b = 0;
    for (int y = y0; y < y1; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(img_w) * 4u;
        for (int x = x0; x < x1; ++x) {
            const std::size_t idx = row + static_cast<std::size_t>(x) * 4u;
            const uint8_t r = rgba[idx + 0];
            const uint8_t g = rgba[idx + 1];
            const uint8_t b = rgba[idx + 2];
            if (r < min_r) min_r = r;
            if (r > max_r) max_r = r;
            if (g < min_g) min_g = g;
            if (g > max_g) max_g = g;
            if (b < min_b) min_b = b;
            if (b > max_b) max_b = b;
            if ((max_r - min_r) > 2 || (max_g - min_g) > 2 || (max_b - min_b) > 2) return false;
        }
    }
    return true;
}

ImGuiKey parse_gesture_key(std::string_view name) {
    if (name.empty()) return ImGuiKey_None;
    if (name == " ") return ImGuiKey_Space;
    std::string low;
    low.reserve(name.size());
    for (unsigned char c : name) low.push_back(static_cast<char>(std::tolower(c)));
    if (low.size() == 1) {
        const char c = low[0];
        if (c >= 'a' && c <= 'z') return static_cast<ImGuiKey>(ImGuiKey_A + (c - 'a'));
        if (c >= '0' && c <= '9') return static_cast<ImGuiKey>(ImGuiKey_0 + (c - '0'));
        if (c == '-') return ImGuiKey_Minus;
        if (c == '=') return ImGuiKey_Equal;
        if (c == '.') return ImGuiKey_Period;
        if (c == ',') return ImGuiKey_Comma;
        if (c == '/') return ImGuiKey_Slash;
        if (c == '[') return ImGuiKey_LeftBracket;
        if (c == ']') return ImGuiKey_RightBracket;
    }
    if (low == "escape" || low == "esc") return ImGuiKey_Escape;
    if (low == "space") return ImGuiKey_Space;
    if (low == "leftarrow" || low == "left") return ImGuiKey_LeftArrow;
    if (low == "rightarrow" || low == "right") return ImGuiKey_RightArrow;
    if (low == "uparrow" || low == "up") return ImGuiKey_UpArrow;
    if (low == "downarrow" || low == "down") return ImGuiKey_DownArrow;
    if (low == "return" || low == "enter") return ImGuiKey_Enter;
    if (low == "tab") return ImGuiKey_Tab;
    if (low == "backspace") return ImGuiKey_Backspace;
    if (low == "delete" || low == "del") return ImGuiKey_Delete;
    if (low == "home") return ImGuiKey_Home;
    if (low == "end") return ImGuiKey_End;
    if (low == "pageup") return ImGuiKey_PageUp;
    if (low == "pagedown") return ImGuiKey_PageDown;
    return ImGuiKey_None;
}

bool rect_pixels_changed(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int img_w, int img_h,
                         const ImRect& rect, const std::vector<ImRect>& excluded = {}) {
    const std::size_t expected = static_cast<std::size_t>(img_w) * static_cast<std::size_t>(img_h) * 4u;
    if (a.size() < expected || b.size() < expected) return false;
    const int x0 = std::clamp(static_cast<int>(std::floor(rect.Min.x)), 0, img_w);
    const int y0 = std::clamp(static_cast<int>(std::floor(rect.Min.y)), 0, img_h);
    const int x1 = std::clamp(static_cast<int>(std::ceil(rect.Max.x)), 0, img_w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(rect.Max.y)), 0, img_h);
    if (x1 <= x0 || y1 <= y0) return false;

    int diff_pixels = 0;
    for (int y = y0; y < y1; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(img_w) * 4u;
        for (int x = x0; x < x1; ++x) {
            if (std::any_of(excluded.begin(), excluded.end(), [&](const ImRect& mask) {
                    return mask.Contains(ImVec2(static_cast<float>(x), static_cast<float>(y)));
                })) continue;
            const std::size_t idx = row + static_cast<std::size_t>(x) * 4u;
            const int dr = std::abs(static_cast<int>(a[idx + 0]) - static_cast<int>(b[idx + 0]));
            const int dg = std::abs(static_cast<int>(a[idx + 1]) - static_cast<int>(b[idx + 1]));
            const int db = std::abs(static_cast<int>(a[idx + 2]) - static_cast<int>(b[idx + 2]));
            if (dr > 2 || dg > 2 || db > 2) {
                if (++diff_pixels >= 4) return true;
            }
        }
    }
    return false;
}

bool same_cursor_state(const caliper_builder::CursorState& a, const caliper_builder::CursorState& b) {
    return a.step == b.step && a.first == b.first && a.latest == b.latest && a.live == b.live &&
           a.playing == b.playing && a.speed == b.speed;
}

std::set<caliper_builder::InputKey> diff_mutated_inputs(
    const std::map<caliper_builder::InputKey, std::uint64_t>& before_ver,
    const std::map<caliper_builder::InputKey, std::uint64_t>& after_ver,
    const caliper_builder::CursorState& before_cur,
    const caliper_builder::CursorState& after_cur) {
    std::set<caliper_builder::InputKey> out;
    for (const auto& [k, v] : after_ver) {
        const auto it = before_ver.find(k);
        if (it == before_ver.end() || it->second != v) out.insert(k);
    }
    if (!same_cursor_state(before_cur, after_cur)) {
        out.insert(caliper_builder::InputKey{caliper_builder::InputKey::Kind::cursor, ""});
    }
    return out;
}

std::string format_mutated_keys(const std::set<caliper_builder::InputKey>& keys,
                                const std::set<std::string>& spaces = {}) {
    std::string out;
    for (const caliper_builder::InputKey& k : keys) {
        if (!out.empty()) out += ", ";
        switch (k.kind) {
            case caliper_builder::InputKey::Kind::state: out += "state." + k.id; break;
            case caliper_builder::InputKey::Kind::control: out += "control." + k.id; break;
            case caliper_builder::InputKey::Kind::selection: out += "selection." + k.id; break;
            case caliper_builder::InputKey::Kind::cursor: out += "cursor"; break;
            case caliper_builder::InputKey::Kind::source: out += "source." + k.id; break;
        }
    }
    for (const std::string& sp : spaces) {
        if (!out.empty()) out += ", ";
        out += "key_space." + sp;
    }
    return out;
}

struct PanelLinkDeps {
    std::set<caliper_builder::InputKey> inputs;
    std::set<std::string> hover_key_spaces;
    std::set<std::string> selection_key_spaces;
    std::set<std::string> hover_panels;
    bool reads_any_hover = false;
    bool reads_any_selection = false;
    bool reads_cursor = false;
};

void add_ref_dep(PanelLinkDeps& deps, const blueprint::Reference& ref, const blueprint::Blueprint& bp) {
    using K = caliper_builder::InputKey::Kind;
    switch (ref.kind) {
        case blueprint::Reference::Kind::state:
            if (ref.target == blueprint::kCursorState) {
                deps.reads_cursor = true;
                deps.inputs.insert({K::cursor, ""});
            } else {
                deps.inputs.insert({K::state, ref.target});
            }
            break;
        case blueprint::Reference::Kind::control:
            deps.inputs.insert({K::control, ref.target});
            if (const blueprint::Control* c = bp.find_control(ref.target)) {
                if (const auto target = blueprint::parse_control_target(c->bind);
                    target && target->kind == blueprint::ControlTarget::Kind::state) {
                    deps.inputs.insert({K::state, target->name});
                }
            }
            break;
        case blueprint::Reference::Kind::selection:
            deps.inputs.insert({K::selection, ref.target});
            break;
    }
}

void add_source_deps(PanelLinkDeps& deps, const blueprint::Blueprint& bp, const std::string& source_id) {
    using K = caliper_builder::InputKey::Kind;
    std::string cur = source_id;
    const std::size_t max_hops = bp.sources.size() + 1;
    for (std::size_t hop = 0; hop < max_hops; ++hop) {
        const blueprint::Source* src = bp.find_source(cur);
        if (!src) return;
        if (src->history && *src->history > 0) {
            deps.reads_cursor = true;
            deps.inputs.insert({K::cursor, ""});
        }
        for (const blueprint::Transform& t : src->transforms) {
            if (t.op == blueprint::TransformOp::window) {
                deps.reads_cursor = true;
                deps.inputs.insert({K::cursor, ""});
            }
            for (const auto& [k, ref] : t.references) add_ref_dep(deps, ref, bp);
        }
        if (!src->from) return;
        cur = *src->from;
    }
}

void add_bound_text_deps(PanelLinkDeps& deps, const blueprint::BoundText& bt, const blueprint::Blueprint& bp) {
    for (const auto& [fname, spec] : bt.fields) {
        if (const auto* r = std::get_if<blueprint::Reference>(&spec)) {
            add_ref_dep(deps, *r, bp);
        } else if (const auto* s = std::get_if<std::string>(&spec)) {
            add_source_deps(deps, bp, binding_root_source(*s));
        }
    }
}

void walk_json_refs(PanelLinkDeps& deps, const nlohmann::json& j, const blueprint::Blueprint& bp, int depth = 0) {
    if (depth > 16 || j.is_null()) return;
    if (j.is_object()) {
        if (const auto r = blueprint::parse_reference(j)) {
            add_ref_dep(deps, *r, bp);
            return;
        }
        for (auto it = j.begin(); it != j.end(); ++it) {
            walk_json_refs(deps, it.value(), bp, depth + 1);
        }
    } else if (j.is_array()) {
        for (const auto& el : j) walk_json_refs(deps, el, bp, depth + 1);
    }
}

std::map<std::string, PanelLinkDeps> collect_panel_link_deps(const blueprint::Blueprint& bp,
                                                             const std::string& workspace,
                                                             std::map<std::string, std::map<std::string, caliper_ui::UiLinkReads>>& area_reads) {
    using K = caliper_builder::InputKey::Kind;
    std::map<std::string, PanelLinkDeps> out;
    for (const blueprint::Panel& panel : bp.panels) {
        PanelLinkDeps& deps = out[panel.id];
        for (const auto& [slot, sv] : panel.bind) {
            if (sv.reference) add_ref_dep(deps, *sv.reference, bp);
            for (const std::string& b : sv.bindings) {
                add_source_deps(deps, bp, binding_root_source(b));
            }
        }
        for (const auto& [k, ref] : panel.options.references) add_ref_dep(deps, ref, bp);
        if (panel.options.bound_text) add_bound_text_deps(deps, *panel.options.bound_text, bp);
        for (const blueprint::Entity& ent : panel.entities) {
            if (ent.source) {
                add_source_deps(deps, bp, *ent.source);
                const std::string rsrc = blueprint_root_source_id(bp, *ent.source);
                deps.hover_key_spaces.insert(rsrc);
                deps.selection_key_spaces.insert(rsrc);
            }
            for (const auto& [slot, val] : ent.slots) {
                if (const auto* r = std::get_if<blueprint::Reference>(&val)) {
                    add_ref_dep(deps, *r, bp);
                } else if (const auto* b = std::get_if<std::string>(&val)) {
                    const std::string root_src = binding_root_source(*b);
                    add_source_deps(deps, bp, root_src);
                    if (!root_src.empty()) {
                        const std::string rsrc = blueprint_root_source_id(bp, root_src);
                        deps.hover_key_spaces.insert(rsrc);
                        deps.selection_key_spaces.insert(rsrc);
                    }
                }
            }
            walk_json_refs(deps, ent.options, bp);
        }
        for (const blueprint::Annotation& ann : panel.annotations) {
            walk_json_refs(deps, ann.value, bp);
            walk_json_refs(deps, ann.range, bp);
            walk_json_refs(deps, ann.at, bp);
            if (ann.text) add_bound_text_deps(deps, *ann.text, bp);
        }
    }
    for (const blueprint::Program& prog : bp.programs) {
        std::string target_panel;
        if (prog.panel && !prog.panel->empty()) {
            target_panel = *prog.panel;
        } else if (prog.output.kind == blueprint::OutputKind::geometry && !prog.output.panel.empty()) {
            target_panel = prog.output.panel;
        }
        if (target_panel.empty()) continue;
        PanelLinkDeps& deps = out[target_panel];
        for (const auto& [pname, val] : prog.params) {
            if (const auto* r = std::get_if<blueprint::Reference>(&val)) {
                add_ref_dep(deps, *r, bp);
            }
        }
        if (prog.piece) {
            const caliper_builder::FoundPiece fp =
                caliper_builder::resolve_pin(caliper_builder::PieceLibrary::builtin(), workspace, bp, *prog.piece);
            if (!fp.error && fp.piece.ui) {
                const auto ui_it = fp.piece.files.find("ui.luau");
                if (ui_it != fp.piece.files.end() && !ui_it->second.empty()) {
                    const blueprint::Panel* panel_ptr = bp.find_panel(target_panel);
                    auto resolve_ui_space = [&](const std::string& raw) -> std::string {
                        if (raw.empty()) return {};
                        if (panel_ptr) {
                            if (const auto pit = panel_ptr->bind.find(raw);
                                pit != panel_ptr->bind.end() && !pit->second.bindings.empty()) {
                                return blueprint_root_source_id(bp, binding_root_source(pit->second.bindings.front()));
                            }
                        }
                        if (const auto bit = prog.bind.find(raw); bit != prog.bind.end()) {
                            if (bit->second.rfind("program:", 0) == 0)
                                return bit->second.substr(8);
                            return blueprint_root_source_id(bp, binding_root_source(bit->second));
                        }
                        return blueprint_root_source_id(bp, raw);
                    };
                    const caliper_ui::UiPieceAnalysis an = caliper_ui::analyze_ui_piece(ui_it->second);
                    area_reads[target_panel] = an.area_reads;
                    for (const std::string& st : an.state_keys_read) deps.inputs.insert({K::state, st});
                    for (const std::string& slot : an.sources_read) {
                        if (panel_ptr) {
                            if (const auto pit = panel_ptr->bind.find(slot);
                                pit != panel_ptr->bind.end() && !pit->second.bindings.empty()) {
                                add_source_deps(deps, bp, binding_root_source(pit->second.bindings.front()));
                                continue;
                            }
                        }
                        if (const auto bit = prog.bind.find(slot); bit != prog.bind.end()) {
                            add_source_deps(deps, bp, binding_root_source(bit->second));
                        } else if (bp.find_source(slot) != nullptr) {
                            add_source_deps(deps, bp, slot);
                        }
                    }
                    for (const std::string& ks : an.highlight_key_spaces) {
                        const std::string resolved = resolve_ui_space(ks);
                        if (!resolved.empty()) {
                            deps.hover_key_spaces.insert(resolved);
                            deps.selection_key_spaces.insert(resolved);
                        }
                    }
                    for (const std::string& hs : an.hover_spaces_read) {
                        if (bp.find_panel(hs) != nullptr) {
                            deps.hover_panels.insert(hs);
                        }
                        const std::string resolved = resolve_ui_space(hs);
                        if (!resolved.empty()) deps.hover_key_spaces.insert(resolved);
                    }
                    for (const std::string& ss : an.selection_spaces_read) {
                        if (bp.find_panel(ss) != nullptr) {
                            deps.inputs.insert({K::selection, ss});
                        }
                        const std::string resolved = resolve_ui_space(ss);
                        if (!resolved.empty()) deps.selection_key_spaces.insert(resolved);
                    }
                    if (an.reads_cursor) {
                        deps.reads_cursor = true;
                        deps.inputs.insert({K::cursor, ""});
                    }
                    if (an.reads_any_hover) deps.reads_any_hover = true;
                    if (an.reads_any_selection) deps.reads_any_selection = true;
                }
            }
        }
    }
    return out;
}

PanelLinkDeps area_link_deps(const blueprint::Blueprint& bp, const std::string& panel_id,
                             const caliper_ui::UiLinkReads& reads) {
    PanelLinkDeps deps;
    using R = caliper_ui::UiLinkReadKind;
    using K = caliper_builder::InputKey::Kind;
    auto resolve_space = [&](const std::string& raw) {
        if (const auto* panel = bp.find_panel(panel_id))
            if (const auto slot = panel->bind.find(raw); slot != panel->bind.end() && !slot->second.bindings.empty())
                return blueprint_root_source_id(bp, binding_root_source(slot->second.bindings.front()));
        for (const auto& program : bp.programs) {
            if (!program.panel || *program.panel != panel_id) continue;
            if (const auto slot = program.bind.find(raw); slot != program.bind.end()) {
                if (slot->second.rfind("program:", 0) == 0) return slot->second.substr(8);
                return blueprint_root_source_id(bp, binding_root_source(slot->second));
            }
        }
        return blueprint_root_source_id(bp, raw);
    };
    for (const auto& [kind, id] : reads) {
        if (kind == R::state) deps.inputs.insert({K::state, id});
        if (kind == R::cursor) deps.reads_cursor = true;
        if (kind == R::hover) {
            if (id.empty()) deps.reads_any_hover = true;
            else {
                deps.hover_key_spaces.insert(resolve_space(id));
                if (bp.find_panel(id)) deps.hover_panels.insert(id);
            }
        }
        if (kind == R::selection) {
            if (id.empty()) deps.reads_any_selection = true;
            else {
                deps.selection_key_spaces.insert(resolve_space(id));
                if (bp.find_panel(id)) deps.inputs.insert({K::selection, id});
            }
        }
        if (kind == R::source) {
            if (const auto* panel = bp.find_panel(panel_id)) {
                if (const auto slot = panel->bind.find(id); slot != panel->bind.end()) {
                    if (slot->second.reference) add_ref_dep(deps, *slot->second.reference, bp);
                    for (const auto& binding : slot->second.bindings)
                        add_source_deps(deps, bp, binding_root_source(binding));
                }
            }
            add_source_deps(deps, bp, id);
        }
        if (kind == R::source || kind == R::param) {
            for (const auto& program : bp.programs) {
                if (!program.panel || *program.panel != panel_id) continue;
                if (kind == R::source) {
                    if (const auto slot = program.bind.find(id); slot != program.bind.end())
                        add_source_deps(deps, bp, binding_root_source(slot->second));
                } else if (const auto param = program.params.find(id); param != program.params.end()) {
                    if (const auto* ref = std::get_if<blueprint::Reference>(&param->second)) add_ref_dep(deps, *ref, bp);
                }
            }
        }
    }
    return deps;
}

bool panel_depends_on_mutated(const PanelLinkDeps& deps,
                              const std::set<caliper_builder::InputKey>& mutated,
                              const std::set<std::string>& mutated_hover_spaces,
                              const std::set<std::string>& mutated_selection_spaces,
                              const std::set<std::string>& frame_writers) {
    using K = caliper_builder::InputKey::Kind;
    for (const caliper_builder::InputKey& k : mutated) {
        if (deps.inputs.count(k)) return true;
        if (deps.reads_cursor && k.kind == K::cursor) return true;
        if (deps.reads_any_selection && k.kind == K::selection) return true;
    }
    if (!mutated_selection_spaces.empty()) {
        if (deps.reads_any_selection) return true;
        for (const std::string& sp : mutated_selection_spaces) {
            if (deps.selection_key_spaces.count(sp)) return true;
        }
    }
    if (!mutated_hover_spaces.empty()) {
        if (deps.reads_any_hover) return true;
        for (const std::string& sp : mutated_hover_spaces) {
            if (deps.hover_key_spaces.count(sp)) return true;
        }
        for (const std::string& w : frame_writers) {
            if (deps.hover_panels.count(w)) return true;
        }
    }
    return false;
}

class ReplayPanelSource final : public BlueprintPanelSource {
public:
    ReplayPanelSource(const std::map<std::string, const caliper_builder::PanelData*>& fallback,
                      const caliper_builder::BlueprintCheckOptions& opts,
                      caliper_builder::ValueStore* rv,
                      caliper_builder::StepHistory* rh,
                      caliper_builder::DataSources* sources)
        : fallback_(fallback), opts_(opts), rv_(rv), rh_(rh), sources_(sources) {}

    caliper_builder::DataSources* frame_sources() override { return sources_; }

    caliper_builder::PanelData resolve(const blueprint::Blueprint& bp, std::string_view panel_id) override {
        if (opts_.resolve_panel) {
            caliper_builder::ChainContext cc;
            cc.values = rv_;
            cc.history = rh_;
            if (rh_) {
                const caliper_builder::CursorState cur = rh_->cursor();
                cc.cursor_step = cur.step;
                cc.cursor_live = cur.live;
            }
            return opts_.resolve_panel(bp, panel_id, cc);
        }
        const auto it = fallback_.find(std::string(panel_id));
        if (it != fallback_.end() && it->second) return *it->second;
        caliper_builder::PanelData empty;
        empty.panel = std::string(panel_id);
        if (const blueprint::Panel* p = bp.find_panel(panel_id)) empty.primitive = p->primitive;
        return empty;
    }

    uint64_t generation(const blueprint::Blueprint& bp, std::string_view panel_id) override {
        if (opts_.panel_generation) {
            caliper_builder::ChainContext cc;
            cc.values = rv_;
            cc.history = rh_;
            if (rh_) {
                const caliper_builder::CursorState cur = rh_->cursor();
                cc.cursor_step = cur.step;
                cc.cursor_live = cur.live;
            }
            return opts_.panel_generation(bp, panel_id, cc);
        }
        if (opts_.resolve_panel) {
            std::uint64_t h = 14695981039346656037ull;
            auto mix = [&](std::uint64_t v) {
                h ^= v;
                h *= 1099511628211ull;
            };
            if (rv_) {
                for (const auto& [k, v] : rv_->version_snapshot()) {
                    mix(static_cast<std::uint64_t>(k.kind));
                    mix(v);
                }
            }
            if (rh_) {
                const caliper_builder::CursorState c = rh_->cursor();
                mix(static_cast<std::uint64_t>(c.step));
                mix(static_cast<std::uint64_t>(c.live ? 1 : 0));
            }
            return h == 0 ? 1ull : h;
        }
        return 0;
    }

private:
    const std::map<std::string, const caliper_builder::PanelData*>& fallback_;
    const caliper_builder::BlueprintCheckOptions& opts_;
    caliper_builder::ValueStore* rv_ = nullptr;
    caliper_builder::StepHistory* rh_ = nullptr;
    caliper_builder::DataSources* sources_ = nullptr;
};

}  // namespace


namespace {

// Use resolved slots, so probes exercise the same source adapters as live data.
// Storage is new: a probe must never alter a tensor held by the live session.
caliper_builder::PanelData probe_data(caliper_builder::PanelData data, std::string_view fixture) {
    auto probe_slot = [&](caliper_builder::SlotData& slot) {
        using Slot = caliper_builder::SlotData;
        slot.truncated = fixture == "oversized";
        ++slot.generation;
        if (slot.kind == Slot::Kind::tensor) {
            auto shape = slot.tensor.shape();
            if (shape.empty()) shape = {1};
            const auto row_width = std::accumulate(shape.begin() + 1, shape.end(), std::int64_t(1),
                                                  std::multiplies<std::int64_t>());
            if (fixture == "empty") shape[0] = 0;
            if (fixture == "oversized") {
                // Model an oversized source after truncation at the script-copy
                // limit. Keep complete rows and expose the truncation flag.
                if (row_width <= 0 || row_width > static_cast<std::int64_t>(caliper_ui::limits::kTensorValuesMax))
                    shape = {static_cast<std::int64_t>(caliper_ui::limits::kTensorValuesMax)};
                else shape[0] = static_cast<std::int64_t>(caliper_ui::limits::kTensorValuesMax) / row_width;
            }
            auto allocated = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, shape);
            if (allocated.error) { data.error = allocated.error; return; }
            auto* values = reinterpret_cast<float*>(allocated.tensor.mutable_data());
            const float value = fixture == "nan" ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
            if (values) std::fill_n(values, allocated.tensor.numel(), value);
            slot.tensor = std::move(allocated.tensor);
        } else {
            if (fixture == "empty") slot.values = nlohmann::json::array();
            else {
                // Tabular readers use the truncation bit for an oversized source.
                for (auto& row : slot.values) {
                    if (row.is_array()) {
                        for (auto& value : row)
                            if (value.is_number()) value = fixture == "nan" ? nlohmann::json(std::numeric_limits<double>::quiet_NaN()) : nlohmann::json(1);
                    } else if (row.is_number()) row = fixture == "nan" ? nlohmann::json(std::numeric_limits<double>::quiet_NaN()) : nlohmann::json(1);
                }
            }
        }
    };
    data.error = {};
    for (auto& slot : data.slots) probe_slot(slot);
    for (auto& entity : data.entities) {
        entity.error = {};
        for (auto& slot : entity.slots) probe_slot(slot);
    }
    ++data.generation;
    return data;
}

void merge_guards(std::map<std::string, caliper_ui::UiGuardEntry>& dst,
                  const std::map<std::string, caliper_ui::UiGuardEntry>& src) {
    for (const auto& [key, usage] : src) {
        auto& peak = dst[key];
        if (usage.used > peak.used || usage.ratio > peak.ratio || peak.limit == 0) peak = usage;
    }
}

}  // namespace

BlueprintCheckResult OffscreenPanelRenderer::check_blueprint(
    const blueprint::Blueprint& s, const std::vector<caliper_builder::PanelData>& panel_data,
    int width, int height, const caliper_builder::BlueprintCheckOptions& options) {
    auto run = [&](int w, int h, std::string_view fixture) {
        auto local = options;
        local.sizes.clear();
        local.check_bad_data = false;
        if (local.replay_values) local.replay_values = options.replay_values->clone();
        if (local.replay_history) local.replay_history = options.replay_history->clone();
        std::vector<caliper_builder::PanelData> data = panel_data;
        if (fixture != "live") {
            for (auto& pd : data) pd = probe_data(std::move(pd), fixture);
            // Probes test defined fallback states. Replay uses real data only.
            local.gestures.clear();
        }
        auto result = check_blueprint_once(s, data, w, h, local);
        result.fixture = fixture;
        result.width = std::clamp(w, 320, 4096);
        result.height = std::clamp(h, 240, 4096);
        return result;
    };
    const auto primary = run(width, height, "live");
    auto out = primary;
    if (!out.ok()) return out;
    std::vector<std::pair<int, int>> sizes = options.sizes;
    if (sizes.empty() && options.check_bad_data) sizes.emplace_back(width, height);
    for (const auto& [w, h] : sizes) {
        std::vector<std::string_view> fixtures{"live"};
        if (options.check_bad_data) fixtures.insert(fixtures.end(), {"empty", "nan", "constant", "oversized"});
        for (auto fixture : fixtures) {
            if (fixture == "live" && w == primary.width && h == primary.height) {
                out.checks.push_back(primary);
                continue;
            }
            auto check = run(w, h, fixture);
            if (!check.ok()) { out.error = check.error; return out; }
            const auto prefix = std::string(fixture) + " " + std::to_string(w) + "x" + std::to_string(h) + ": ";
            for (auto finding : check.lint) {
                finding.message = prefix + finding.message;
                out.lint.push_back(std::move(finding));
            }
            for (const auto& error : check.runtime_errors) out.runtime_errors.push_back(prefix + error);
            for (const auto& text : check.clipped_text) out.clipped_text.push_back(prefix + text);
            for (const auto& text : check.overlapping_text) out.overlapping_text.push_back(prefix + text);
            if (fixture == "live") {
                for (const auto& source : check.missing_sources) out.missing_sources.push_back(prefix + source);
                for (const auto& source : check.empty_sources) out.empty_sources.push_back(prefix + source);
                for (const auto& source : check.nan_values) out.nan_values.push_back(prefix + source);
                for (const auto& p : check.panels) {
                    if (p.loading) push_unique_str(out.missing_sources, prefix + p.id + ": loading");
                    if (p.partial_frame) push_unique_str(out.missing_sources, prefix + p.id + ": partial_frame");
                }
            }
            out.peak_heap_bytes = std::max(out.peak_heap_bytes, check.peak_heap_bytes);
            out.heap_growth_bytes = std::max(out.heap_growth_bytes, check.heap_growth_bytes);
            out.total_frame_ms = std::max(out.total_frame_ms, check.total_frame_ms);
            merge_guards(out.guard_usage, check.guard_usage);
            out.checks.push_back(std::move(check));
        }
    }
    return out;
}

BlueprintCheckResult OffscreenPanelRenderer::check_blueprint_once(
    const blueprint::Blueprint& s,
    const std::vector<caliper_builder::PanelData>& panel_data,
    int width,
    int height,
    const caliper_builder::BlueprintCheckOptions& options) {
    BlueprintCheckResult out;
    const int target_w = std::clamp(width, 320, 4096);
    const int target_h = std::clamp(height, 240, 4096);
    if (s.panels.empty() && s.controls.empty()) return out;

    std::string why;
    if (!shared_ && !own_) own_ = BlueprintOffscreen::create(target_w, target_h, text_scale_, &why);
    BlueprintOffscreen* const canvas_ = shared_ ? shared_ : own_.get();
    if (!canvas_) {
        out.error = "The blueprint cannot be checked off screen: " + why + ".";
        return out;
    }

    // Compute exact panel and control layout rectangles inside target_w x target_h.
    struct PlacedRect {
        BlueprintRect rect;
        bool is_tab = false;
    };
    std::map<std::string, PlacedRect> placed;
    std::map<std::string, BlueprintRect> placed_controls;
    if (const std::optional<blueprint::LayoutNode> root = caliper_builder::effective_layout(s)) {
        BlueprintLayoutMetrics metrics = BlueprintLayoutMetrics::for_text_scale(canvas_->look().text_scale);
        const BlueprintLook& look = canvas_->look();
        metrics.control_height = [&look](const blueprint::Control& c) { return blueprint_control_height(c, look); };
        const BlueprintRect full{0.0f, 0.0f, static_cast<float>(target_w), static_cast<float>(target_h)};
        const BlueprintLayout base_layout = compute_blueprint_layout(*root, s, full, metrics);
        for (const auto& lp : base_layout.panels) {
            if (lp.control) placed_controls[lp.id] = lp.rect;
            else placed[lp.id] = PlacedRect{lp.rect, lp.tab};
        }
        std::map<std::string, double> panel_slow_frame_ms;
    for (const blueprint::Panel& panel : s.panels) {
            if (placed.count(panel.id)) continue;
            BlueprintTabChoice choice;
            if (find_tab_choices_for_panel(*root, panel.id, "", choice)) {
                const BlueprintLayout tab_layout = compute_blueprint_layout(*root, s, full, metrics, choice);
                if (const BlueprintLayoutPanel* lp = tab_layout.find(panel.id)) {
                    placed[panel.id] = PlacedRect{lp->rect, lp->tab};
                }
            }
        }
        for (const blueprint::Control& control : s.controls) {
            if (placed_controls.count(control.id)) continue;
            BlueprintTabChoice choice;
            if (find_tab_choices_for_panel(*root, control.id, "", choice)) {
                const BlueprintLayout tab_layout = compute_blueprint_layout(*root, s, full, metrics, choice);
                if (const BlueprintLayoutPanel* lp = tab_layout.find(control.id)) {
                    placed_controls[control.id] = lp->rect;
                }
            }
        }
    }

    std::map<std::string, const caliper_builder::PanelData*> data_by_panel;
    for (const auto& pd : panel_data) data_by_panel[pd.panel] = &pd;

    BlueprintColorKey key;
    key.reset(s);
    BlueprintLiveHost live_host;
    live_host.values = values_;
    live_host.history = history_;
    live_host.blueprint = &s;
    live_host.sources = sources_;

    std::map<std::string, double> panel_slow_frame_ms;
    for (const blueprint::Panel& panel : s.panels) {
        PanelCheckResult pr;
        pr.id = panel.id;
        pr.primitive = blueprint::to_string(panel.primitive);

        BlueprintRect rect{0.0f, 0.0f, static_cast<float>(target_w), static_cast<float>(target_h)};
        bool is_tab = false;
        if (const auto it = placed.find(panel.id); it != placed.end()) {
            rect = it->second.rect;
            is_tab = it->second.is_tab;
        }
        pr.width = std::clamp(static_cast<int>(std::lround(rect.w)), 64, 4096);
        pr.height = std::clamp(static_cast<int>(std::lround(rect.h)), 64, 4096);

        caliper_builder::PanelData empty_pd;
        empty_pd.panel = panel.id;
        empty_pd.primitive = panel.primitive;
        const auto pd_it = data_by_panel.find(panel.id);
        const caliper_builder::PanelData& pd = pd_it != data_by_panel.end() ? *pd_it->second : empty_pd;

        // Inspect resolved PanelData for missing/empty/NaN sources.
        if (pd.error) {
            const std::string& ec = pd.error.code;
            const bool is_missing_err = (ec == caliper_codes::kResolveUnknownSource ||
                                         ec == caliper_codes::kResolveUnknownColumn ||
                                         ec == caliper_codes::kResolveUnavailable ||
                                         ec == caliper_codes::kResolveWaiting);
            if (is_missing_err) {
                const std::string eval_src =
                    ec == caliper_codes::kResolveUnavailable ? eval_error_source(s, panel, pd.error) : std::string();
                if (!eval_src.empty()) {
                    push_unique_str(pr.empty_sources, eval_src);
                } else {
                    push_unique_str(pr.missing_sources, ec + ": " + pd.error.message);
                }
            } else {
                pr.runtime_error = ec + ": " + pd.error.message;
            }
        }
        std::set<std::string> resolved_slot_names;
        for (const auto& slot : pd.slots) {
            resolved_slot_names.insert(slot.slot);
            scan_slot_data(s, slot, pr.empty_sources, pr.nan_sources);
        }
        for (const auto& ent : pd.entities) {
            if (ent.error) {
                const std::string& ec = ent.error.code;
                if (ec == caliper_codes::kResolveUnknownSource || ec == caliper_codes::kResolveUnknownColumn ||
                    ec == caliper_codes::kResolveUnavailable || ec == caliper_codes::kResolveWaiting) {
                    const std::string eval_src =
                        ec == caliper_codes::kResolveUnavailable ? eval_error_source(s, panel, ent.error)
                                                                 : std::string();
                    if (!eval_src.empty()) {
                        push_unique_str(pr.empty_sources, eval_src);
                    } else {
                        push_unique_str(pr.missing_sources, ent.path + ": " + ec + ": " + ent.error.message);
                    }
                } else if (pr.runtime_error.empty()) {
                    pr.runtime_error = ent.path + ": " + ec + ": " + ent.error.message;
                }
            }
            for (const auto& slot : ent.slots) {
                scan_slot_data(s, slot, pr.empty_sources, pr.nan_sources);
            }
        }

        // For UI panels, verify declared bindings against resolved slots (resolve_panel
        // silently skips unavailable live:* bindings on UI panels via optional_unavailable).
        if (panel.primitive == blueprint::Primitive::ui) {
            for (const auto& [slot_name, sv] : panel.bind) {
                if (sv.bindings.empty()) continue;
                if (resolved_slot_names.count(slot_name)) continue;
                const std::string origin = slot_origin(s, panel, slot_name);
                if (is_eval_origin(origin)) {
                    push_unique_str(pr.empty_sources, origin);
                } else {
                    push_unique_str(pr.missing_sources, slot_name);
                }
            }
        }

        pr.source_gate = caliper::source_gate(pd.sources);
        pr.loading = !pr.source_gate.complete() && !pr.source_gate.unavailable;
        pr.empty_state = pr.source_gate.unavailable;
        pr.shown_step = pr.source_gate.complete() ? pr.source_gate.step : std::nullopt;
        std::vector<uint8_t> rgba;
        BlueprintPanelFrame last_frame;
        bool handled_entities = false;

#if defined(__APPLE__)
        if (panel.primitive == blueprint::Primitive::scene && !panel.entities.empty() &&
            pr.source_gate.complete() && canvas_->native_device()) {
            handled_entities = true;
            auto gfx = caliper_gfx::make_metal_backend(canvas_->native_device(), canvas_->native_queue());
            if (!gfx) {
                out.error = "The scene panel '" + panel.id + "' cannot be drawn off screen: no Metal backend.";
                return out;
            }
            caliper_live_views::SceneView scene_view(*gfx, caliper_gfx::shaders::kMetalPrograms);
            if (!scene_view.init(&why)) {
                out.error = "The scene panel '" + panel.id + "' cannot be drawn off screen: " + why + ".";
                return out;
            }
            scene_view.set_box_fit(true);
            scene_view.set_starting(blueprint_starting_camera(panel));
            std::vector<std::string> drawn_paths;
            const EntityScene scene = build_entity_scene(panel, pd);
            apply_entity_scene(scene_view, scene, &drawn_paths);
            std::vector<std::string> marks;
            apply_annotation_marks(scene_view, scene, scene_annotation_marks(panel, live_host), &marks);
            double last_ms = 0.0;
            for (int f = 0; f < 3; ++f) {
                const auto t0 = caliper_ui::UiClock::now();
                if (!scene_view.render(static_cast<uint32_t>(pr.width), static_cast<uint32_t>(pr.height), 1.0f,
                                       0xff161616u, &why)) {
                    out.error = "The scene panel '" + panel.id + "' could not be drawn: " + why + ".";
                    return out;
                }
                const auto t1 = caliper_ui::UiClock::now();
                last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            if (!scene_view.read_pixels(&rgba, &why)) {
                out.error = "The scene panel '" + panel.id + "' could not be read back: " + why + ".";
                return out;
            }
            pr.frame_ms = last_ms;
            last_frame.content = ImRect(ImVec2(0.0f, 0.0f), ImVec2(static_cast<float>(pr.width), static_cast<float>(pr.height)));
        }
#endif

        if (!handled_entities) {
            if (!canvas_->resize(pr.width, pr.height)) {
                out.error = "The panel '" + panel.id + "' size " + std::to_string(pr.width) + "x" +
                            std::to_string(pr.height) + " cannot be drawn.";
                return out;
            }

            BlueprintPanelView view;
            view.data = prepare_panel(s, panel, pd, limits_);
            view.source_gate = caliper::source_gate(pd.sources);
            view.key = &key;
            view.show_title = !is_tab;
            view.blueprint_panel = &panel;
            view.instruments = &live_host;

            std::unique_ptr<OffscreenUiSession> ui_session;
            if (panel.primitive == blueprint::Primitive::ui) {
                ui_session = std::make_unique<OffscreenUiSession>(
                    s, panel.id, view.data.ui, values_, history_,
                    canvas_->native_device(), canvas_->native_queue(), workspace_);
                view.ui = [&ui_session](const ImRect& content, const BlueprintLook& look) {
                    return ui_session->draw(content, look);
                };
            }

            double last_draw_ms = 0.0;
            int render_frame_idx = 0;
            std::size_t heap_after_warmup = 0;
            bool captured_warmup_heap = false;
            std::vector<std::size_t> heap_samples;
            auto merge_guard_usage = [](std::map<std::string, caliper_ui::UiGuardEntry>& dst,
                                        const std::map<std::string, caliper_ui::UiGuardEntry>& src) {
                for (const auto& [k, v] : src) {
                    auto it = dst.find(k);
                    if (it == dst.end() || v.used > it->second.used || v.ratio > it->second.ratio) {
                        dst[k] = v;
                    }
                }
            };
            std::optional<caliper_ui::UiPanelDrawOutput> comp_out;
            const bool drawn = canvas_->render(
                caliper_ui::limits::kLintHeapSampleFrames * caliper_ui::limits::kLintHeapSamples,
                [&](const ImRect& area) {
                    clear_last_drawn_component_output();
                    const auto t0 = caliper_ui::UiClock::now();
                    last_frame = draw_blueprint_panel(view, area, canvas_->look(), canvas_->textures());
                    if (view.source_gate.complete())
                        draw_panel_overlays(panel, last_frame.content, canvas_->look(), live_host);
                    const auto t1 = caliper_ui::UiClock::now();
                    last_draw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (ui_session && ui_session->has_program()) {
                        const auto& output = ui_session->last_output();
                        if (output.partial_frame)
                            pr.lint.push_back(BlueprintCheckLint{caliper_codes::kBlueprintLintPartialFrame,
                                "Caliper cannot retain a complete view frame.", "panel." + panel.id, 0, 0});
                        merge_guard_usage(pr.guard_usage, output.guard_usage);
                        if ((render_frame_idx + 1) % caliper_ui::limits::kLintHeapSampleFrames == 0) {
                            const auto heap = ui_session->collect_garbage();
                            heap_samples.push_back(heap);
                            if (!captured_warmup_heap) heap_after_warmup = heap;
                            captured_warmup_heap = true;
                        }
                    }
                    comp_out = last_drawn_component_output();
                    if (comp_out) {
                        merge_guard_usage(pr.guard_usage, comp_out->guard_usage);
                        pr.peak_heap_bytes = std::max<std::uint64_t>(pr.peak_heap_bytes, comp_out->peak_memory_bytes);
                        if (auto* host = last_drawn_component_host()) {
                            if ((render_frame_idx + 1) % caliper_ui::limits::kLintHeapSampleFrames == 0) {
                                const auto heap = host->collect_garbage();
                                heap_samples.push_back(heap);
                                if (!captured_warmup_heap) heap_after_warmup = heap;
                                captured_warmup_heap = true;
                                pr.heap_growth_bytes = static_cast<std::int64_t>(heap) -
                                                       static_cast<std::int64_t>(heap_after_warmup);
                            }
                        }
                    }
                    ++render_frame_idx;
                },
                &rgba, &why);

            if (heap_samples.size() == caliper_ui::limits::kLintHeapSamples &&
                std::adjacent_find(heap_samples.begin(), heap_samples.end(), std::greater_equal<std::size_t>()) == heap_samples.end() &&
                heap_samples.back() - heap_samples.front() > caliper_ui::limits::kLintHeapDriftBytes) {
                pr.lint.push_back({caliper_codes::kPieceUiLintHeapGrowth,
                    "Post-GC heap increased at every checkpoint beyond the 2 KiB live-heap allowance.",
                    "panel." + panel.id, 0, 0});
            }
            caliper_ui::UiPanelDrawOutput ui_out;
            bool ui_has_program = false;
            if (ui_session) {
                ui_has_program = ui_session->has_program();
                ui_out = ui_session->last_output();
                pr.frame_ms_cap = ui_session->frame_ms_cap();
                if (ui_has_program) {
                    const std::size_t heap_after_settle = ui_session->collect_garbage();
                    pr.peak_heap_bytes = ui_session->peak_memory_bytes();
                    pr.heap_growth_bytes = captured_warmup_heap
                        ? (static_cast<std::int64_t>(heap_after_settle) - static_cast<std::int64_t>(heap_after_warmup))
                        : 0;
                    if (auto mit = pr.guard_usage.find("memory_bytes"); mit != pr.guard_usage.end()) {
                        mit->second.used = std::max<std::uint64_t>(mit->second.used, pr.peak_heap_bytes);
                        if (mit->second.limit > 0) {
                            mit->second.ratio =
                                static_cast<double>(mit->second.used) / static_cast<double>(mit->second.limit);
                        }
                    }
                }
            }

            canvas_->with_context([&] {
                view.ui = nullptr;
                ui_session.reset();
                canvas_->textures().release(view.texture);
            });

            if (!drawn) {
                out.error = "The panel '" + panel.id + "' could not be drawn: " + why + ".";
                return out;
            }

            if (panel.primitive == blueprint::Primitive::ui) {
                if (!ui_has_program) {
                    pr.blank_render = true;
                    pr.frame_ms = last_draw_ms;
                } else {
                    pr.frame_ms = ui_out.frame_ms > 0.0 ? ui_out.frame_ms : last_draw_ms;
                    pr.source_gate = ui_out.source_gate;
                    pr.loading = ui_out.loading;
                    pr.empty_state = ui_out.empty_state;
                    pr.partial_frame = ui_out.partial_frame;
                    pr.shown_step = ui_out.shown_step;
                    if (!ui_out.source_gate.missing.empty()) {
                        const auto origin = check_source_origin(s, ui_out.source_gate.missing);
                        if (is_eval_origin(origin)) push_unique_str(pr.empty_sources, origin);
                        else push_unique_str(pr.missing_sources, ui_out.source_gate.missing);
                    }
                    for (const auto& bs : pd.sources) {
                        if (bs.on_demand || bs.state == caliper::SourceState::ready) continue;
                        const std::string key = bs.source.empty() ? bs.slot : bs.source;
                        std::string origin = !bs.source.empty()
                            ? check_source_origin(s, binding_root_source(bs.source))
                            : std::string();
                        if (origin.empty() && !bs.slot.empty()) origin = slot_origin(s, panel, bs.slot);
                        if (is_eval_origin(origin)) push_unique_str(pr.empty_sources, origin);
                        else push_unique_str(pr.missing_sources, key);
                    }
                    if (!ui_out.error.ok() && pr.runtime_error.empty()) {
                        pr.runtime_error = ui_out.error.code + ": " + ui_out.error.message;
                    }
                    for (const std::string& slot_name : ui_out.missing_sources) {
                        const std::string origin = slot_origin(s, panel, slot_name);
                        if (is_eval_origin(origin)) {
                            push_unique_str(pr.empty_sources, origin);
                        } else {
                            push_unique_str(pr.missing_sources, slot_name);
                        }
                    }
                    for (const std::string& slot_name : ui_out.empty_sources) {
                        const std::string origin = slot_origin(s, panel, slot_name);
                        push_unique_str(pr.empty_sources, is_eval_origin(origin) ? origin : slot_name);
                    }
                    for (const std::string& ns : ui_out.nan_sources) push_unique_str(pr.nan_sources, ns);
                    for (const std::string& ct : ui_out.clipped_text) push_unique_str(pr.clipped_text, ct);
                    for (const std::string& ot : ui_out.overlapping_text) push_unique_str(pr.overlapping_text, ot);
                }
            } else if (comp_out) {
                const LibraryUiComponent* comp = find_library_ui_component(panel_component_name(panel.primitive));
                if (comp) pr.frame_ms_cap = comp->frame_ms;
                pr.frame_ms = comp_out->frame_ms > 0.0 ? comp_out->frame_ms : last_draw_ms;
                if (!comp_out->error.ok() && pr.runtime_error.empty()) {
                    pr.runtime_error = comp_out->error.code + ": " + comp_out->error.message;
                }
                for (const std::string& ct : comp_out->clipped_text) push_unique_str(pr.clipped_text, ct);
                for (const std::string& ot : comp_out->overlapping_text) push_unique_str(pr.overlapping_text, ot);
            } else {
                pr.frame_ms = last_draw_ms;
            }
        }

        if (!export_encode_png(rgba.data(), static_cast<uint32_t>(pr.width), static_cast<uint32_t>(pr.height),
                               &pr.png)) {
            out.error = "The panel '" + panel.id + "' image could not be encoded as PNG.";
            return out;
        }

        // Check frame budgets: > 100 ms trips runaway guard (program.ui_over_time),
        // while > quality cap (16 ms or declared [ui].frame_ms) emits piece.ui_lint_slow_frame.
        if (pr.runtime_error.empty()) {
            if (pr.frame_ms > caliper_ui::limits::kRunawayFrameMs) {
                pr.runtime_error = std::string(caliper_codes::kProgramUiOverTime) +
                                   ": panel settle frame time " + format_measured_ms(pr.frame_ms) +
                                   " ms exceeded runaway guard " +
                                   format_budget_ms(caliper_ui::limits::kRunawayFrameMs) + " ms";
            } else if (pr.frame_ms > pr.frame_ms_cap) {
                panel_slow_frame_ms[panel.id] = pr.frame_ms;
                const std::string msg = "Panel '" + panel.id + "' settle frame rendered in " +
                                        format_measured_ms(pr.frame_ms) + " ms, exceeding its " +
                                        format_budget_ms(pr.frame_ms_cap) +
                                        " ms quality frame budget (below the " +
                                        format_budget_ms(caliper_ui::limits::kRunawayFrameMs) +
                                        " ms runaway guard); draw less in a frame, or move the work into a program.";
                pr.lint.push_back(BlueprintCheckLint{
                    caliper_codes::kPieceUiLintSlowFrame,
                    msg,
                    "panel." + panel.id, 0, 0, "warning"});
            }
        }

        // Check for blank render when no runtime error already explains the panel state.
        if (pr.runtime_error.empty() &&
            (pr.blank_render || content_area_is_blank(rgba, pr.width, pr.height, last_frame.content))) {
            pr.blank_render = true;
            pr.lint.push_back(BlueprintCheckLint{
                caliper_codes::kBlueprintLintEmptyRender,
                "Panel '" + panel.id + "' rendered a blank content area with no visible primitives or pixel contrast.",
                "panel." + panel.id, 0, 0});
        }
        for (const std::string& ct : pr.clipped_text) {
            pr.lint.push_back(BlueprintCheckLint{
                caliper_codes::kPieceUiLintTextClipped,
                "Panel '" + panel.id + "': " + ct + ".",
                "panel." + panel.id, 0, 0});
        }
        for (const std::string& ot : pr.overlapping_text) {
            pr.lint.push_back(BlueprintCheckLint{
                caliper_codes::kPieceUiLintTextOverlap,
                "Panel '" + panel.id + "': " + ot + ".",
                "panel." + panel.id, 0, 0});
        }

        // Aggregate per-panel telemetry into blueprint-level summaries.
        out.total_frame_ms += pr.frame_ms;
        out.peak_heap_bytes += pr.peak_heap_bytes;
        out.heap_growth_bytes += pr.heap_growth_bytes;
        for (const auto& [gk, gv] : pr.guard_usage) {
            auto it = out.guard_usage.find(gk);
            if (it == out.guard_usage.end() || gv.used > it->second.used || gv.ratio > it->second.ratio) {
                out.guard_usage[gk] = gv;
            }
        }
        if (!pr.runtime_error.empty()) {
            push_unique_str(out.runtime_errors, panel.id + ": " + pr.runtime_error);
        }
        for (const std::string& ms : pr.missing_sources) push_unique_str(out.missing_sources, panel.id + ": " + ms);
        for (const std::string& es : pr.empty_sources) push_unique_str(out.empty_sources, panel.id + ": " + es);
        for (const std::string& nv : pr.nan_sources) push_unique_str(out.nan_values, panel.id + ": " + nv);
        for (const std::string& ct : pr.clipped_text) push_unique_str(out.clipped_text, panel.id + ": " + ct);
        for (const std::string& ot : pr.overlapping_text) push_unique_str(out.overlapping_text, panel.id + ": " + ot);
        for (const auto& l : pr.lint) out.lint.push_back(l);
        out.panels.push_back(std::move(pr));
    }

    caliper_builder::ValueStore local_values;
    if (!values_ && !s.controls.empty()) local_values.reset(s);
    BlueprintLiveHost control_host = live_host;
    if (!control_host.values) control_host.values = &local_values;

    for (const blueprint::Control& control : s.controls) {
        ControlCheckResult cr;
        cr.id = control.id;
        cr.kind = blueprint::control_kind_name(control.kind);
        const LibraryUiComponent* comp = find_library_ui_component(control_component_name(control.kind));
        cr.frame_ms_cap = comp ? comp->frame_ms : 4.0;

        const float default_h = blueprint_control_height(control, canvas_->look());
        BlueprintRect rect{0.0f, 0.0f, static_cast<float>(target_w), default_h};
        if (const auto it = placed_controls.find(control.id); it != placed_controls.end()) {
            rect = it->second;
        }
        cr.width = std::clamp(static_cast<int>(std::lround(rect.w)), 64, 4096);
        cr.height = std::clamp(static_cast<int>(std::lround(rect.h)), 16, 4096);

        if (!canvas_->resize(cr.width, cr.height)) {
            out.error = "The control '" + control.id + "' size " + std::to_string(cr.width) + "x" +
                        std::to_string(cr.height) + " cannot be drawn.";
            return out;
        }

        std::vector<uint8_t> ctrl_rgba;
        std::optional<std::size_t> control_heap_baseline;
        std::size_t control_heap = 0;
        std::uint64_t control_peak_heap = 0;
        double last_draw_ms = 0.0;
        std::optional<caliper_ui::UiPanelDrawOutput> comp_out;
        const bool drawn = canvas_->render(
            3,
            [&](const ImRect& area) {
                clear_last_drawn_component_output();
                const auto t0 = caliper_ui::UiClock::now();
                draw_blueprint_control(control, area, canvas_->look(), control_host);
                const auto t1 = caliper_ui::UiClock::now();
                last_draw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                comp_out = last_drawn_component_output();
                if (comp_out) {
                    control_peak_heap = std::max<std::uint64_t>(control_peak_heap, comp_out->peak_memory_bytes);
                    for (const auto& [key, usage] : comp_out->guard_usage) {
                        auto& peak = out.guard_usage[key];
                        if (usage.used >= peak.used) peak = usage;
                    }
                    if (auto* host = last_drawn_component_host()) {
                        control_heap = host->collect_garbage();
                        if (!control_heap_baseline) control_heap_baseline = control_heap;
                    }
                }
            },
            &ctrl_rgba, &why);
        out.peak_heap_bytes += control_peak_heap;
        if (control_heap_baseline) {
            out.heap_growth_bytes += static_cast<std::int64_t>(control_heap) -
                                     static_cast<std::int64_t>(*control_heap_baseline);
        }
        if (!drawn) {
            out.error = "The control '" + control.id + "' could not be drawn: " + why + ".";
            return out;
        }

        if (comp_out) {
            cr.frame_ms = comp_out->frame_ms > 0.0 ? comp_out->frame_ms : last_draw_ms;
            if (!comp_out->error.ok()) {
                cr.runtime_error = comp_out->error.code + ": " + comp_out->error.message;
            }
            for (const std::string& ct : comp_out->clipped_text) push_unique_str(cr.clipped_text, ct);
            for (const std::string& ot : comp_out->overlapping_text) push_unique_str(cr.overlapping_text, ot);
        } else {
            cr.frame_ms = last_draw_ms;
        }

        if (cr.runtime_error.empty()) {
            if (cr.frame_ms > caliper_ui::limits::kRunawayFrameMs) {
                cr.runtime_error = std::string(caliper_codes::kProgramUiOverTime) +
                                   ": control settle frame time " + format_measured_ms(cr.frame_ms) +
                                   " ms exceeded runaway guard " +
                                   format_budget_ms(caliper_ui::limits::kRunawayFrameMs) + " ms";
            } else if (cr.frame_ms > cr.frame_ms_cap) {
                const std::string msg = "Control '" + control.id + "' settle frame rendered in " +
                                        format_measured_ms(cr.frame_ms) + " ms, exceeding its " +
                                        format_budget_ms(cr.frame_ms_cap) +
                                        " ms quality frame budget (below the " +
                                        format_budget_ms(caliper_ui::limits::kRunawayFrameMs) +
                                        " ms runaway guard); draw less in a frame, or move the work into a program.";
                cr.lint.push_back(BlueprintCheckLint{
                    caliper_codes::kPieceUiLintSlowFrame,
                    msg,
                    "control." + control.id, 0, 0, "warning"});
            }
        }
        for (const std::string& ct : cr.clipped_text) {
            cr.lint.push_back(BlueprintCheckLint{
                caliper_codes::kPieceUiLintTextClipped,
                "Control '" + control.id + "': " + ct + ".",
                "control." + control.id, 0, 0});
        }
        for (const std::string& ot : cr.overlapping_text) {
            cr.lint.push_back(BlueprintCheckLint{
                caliper_codes::kPieceUiLintTextOverlap,
                "Control '" + control.id + "': " + ot + ".",
                "control." + control.id, 0, 0});
        }

        out.total_frame_ms += cr.frame_ms;
        if (!cr.runtime_error.empty()) {
            push_unique_str(out.runtime_errors, control.id + ": " + cr.runtime_error);
        }
        for (const std::string& ct : cr.clipped_text) push_unique_str(out.clipped_text, control.id + ": " + ct);
        for (const std::string& ot : cr.overlapping_text) push_unique_str(out.overlapping_text, control.id + ": " + ot);
        for (const auto& l : cr.lint) out.lint.push_back(l);
        out.controls.push_back(std::move(cr));
    }

    if (!options.gestures.empty()) {
        if (!canvas_->resize(target_w, target_h)) {
            out.error = "The replay size " + std::to_string(target_w) + "x" + std::to_string(target_h) +
                        " cannot be drawn.";
            return out;
        }

        const blueprint::Blueprint& bp_replay = options.raw_blueprint ? *options.raw_blueprint : s;
        std::unique_ptr<caliper_builder::ValueStore> owned_values;
        std::unique_ptr<caliper_builder::StepHistory> owned_history;
        caliper_builder::ValueStore* rv = options.replay_values.get();
        caliper_builder::StepHistory* rh = options.replay_history.get();
        if (!rv) {
            if (values_) {
                owned_values = values_->clone();
            } else {
                owned_values = std::make_unique<caliper_builder::ValueStore>();
                owned_values->reset(bp_replay);
            }
            rv = owned_values.get();
        }
        if (!rh) {
            if (history_) {
                owned_history = history_->clone();
            } else {
                owned_history = std::make_unique<caliper_builder::StepHistory>();
                owned_history->configure(bp_replay);
            }
            rh = owned_history.get();
        }
        if (!options.replay_values && !values_) {
            rv->set_cursor(rh->cursor());
        }

        ReplayPanelSource replay_src(data_by_panel, options, rv, rh, sources_);
        caliper_builder::EventRing replay_events;
        auto rt = std::make_unique<BlueprintRuntime>(canvas_->textures());
        rt->set_isolated(workspace_);
        rt->set_instruments(&replay_events, nullptr);
        rt->set_instrument_state(rv, rh);
        rt->set_source(&replay_src);
#if defined(__APPLE__)
        if (canvas_->native_device()) {
            void* dev = canvas_->native_device();
            void* q = canvas_->native_queue();
            rt->set_scene_layer([dev, q](std::unique_ptr<caliper_gfx::Backend>* owned,
                                         caliper_gfx::Backend** gfx,
                                         const caliper_gfx::ProgramDesc** programs,
                                         std::string* why_err) -> bool {
                *owned = caliper_gfx::make_metal_backend(dev, q);
                if (!*owned) {
                    if (why_err) *why_err = "no Metal backend";
                    return false;
                }
                *gfx = owned->get();
                *programs = caliper_gfx::shaders::kMetalPrograms;
                return true;
            });
        }
#endif
        rt->set_blueprint(bp_replay);

        auto teardown_rt = [&] {
            canvas_->with_context([&] {
                ImGuiIO& io = ImGui::GetIO();
                io.AddMouseButtonEvent(0, false);
                io.AddMouseButtonEvent(1, false);
                io.AddMouseButtonEvent(2, false);
                io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                rt.reset();
            });
        };

        std::map<std::string, std::map<std::string, caliper_ui::UiLinkReads>> static_area_reads;
        const auto panel_deps = collect_panel_link_deps(bp_replay, workspace_, static_area_reads);

        // Retain reads for live area IDs so cached inputs still define a link.
        // Drop disappeared areas each frame to bound retained metadata.
        std::map<std::string, std::vector<caliper_ui::UiAreaLinkRegion>> replay_areas;
        auto draw_replay = [&](const ImRect& area) {
            rt->draw(area, canvas_->look());
            for (const auto& panel : bp_replay.panels) {
                const auto ui = rt->ui_panel_output(panel.id);
                if (!ui) { replay_areas.erase(panel.id); continue; }
                auto current = ui->area_links;
                for (auto& region : current) {
                    if (const auto panel_reads = static_area_reads.find(panel.id); panel_reads != static_area_reads.end())
                        if (const auto reads = panel_reads->second.find(region.name); reads != panel_reads->second.end())
                            region.reads.insert(reads->second.begin(), reads->second.end());
                    for (const auto& previous : replay_areas[panel.id])
                        if (region.id == previous.id) region.reads.insert(previous.reads.begin(), previous.reads.end());
                }
                replay_areas[panel.id] = std::move(current);
            }
        };

        std::vector<uint8_t> curr_rgba;
        for (int w = 0; w < 3; ++w) {
            auto neutral_in = [w](ImGuiIO& io) {
                if (w == 0) {
                    io.ClearInputKeys();
                    io.ClearInputMouse();
                    for (int b = 0; b < IM_ARRAYSIZE(io.MouseClickedTime); ++b) {
                        io.MouseClickedTime[b] = -100.0;
                    }
                    io.AddFocusEvent(true);
                    io.AddMouseButtonEvent(0, false);
                    io.AddMouseButtonEvent(1, false);
                    io.AddMouseButtonEvent(2, false);
                    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                }
            };
            if (!canvas_->render_step(1.0f / 60.0f, neutral_in, draw_replay, (w == 2) ? &curr_rgba : nullptr, &why)) {
                teardown_rt();
                out.error = "Gesture replay warmup failed: " + why + ".";
                return out;
            }
        }

        std::map<std::string, std::vector<std::size_t>> replay_heaps;
        for (const auto& panel : bp_replay.panels)
            if (panel.primitive == blueprint::Primitive::ui)
                replay_heaps[panel.id].push_back(rt->collect_ui_panel_garbage(panel.id));
        int replay_frame_count = 0;

        bool has_ptr = false;
        float ptr_x = 0.0f;
        float ptr_y = 0.0f;

        auto lookup_target_rect = [&](const std::string& id, ImRect* out_rect) -> bool {
            if (id.empty()) return false;
            const auto& links = rt->last_draw_links();
            if (const auto it = links.panel_content_rects.find(id);
                it != links.panel_content_rects.end() && it->second.GetWidth() >= 1.0f && it->second.GetHeight() >= 1.0f) {
                *out_rect = it->second;
                return true;
            }
            if (const auto it = links.panel_rects.find(id);
                it != links.panel_rects.end() && it->second.GetWidth() >= 1.0f && it->second.GetHeight() >= 1.0f) {
                *out_rect = it->second;
                return true;
            }
            if (const auto it = links.control_rects.find(id);
                it != links.control_rects.end() && it->second.GetWidth() >= 1.0f && it->second.GetHeight() >= 1.0f) {
                *out_rect = it->second;
                return true;
            }
            return false;
        };

        auto resolve_point = [&](const caliper_builder::BlueprintGestureStep& st, bool second, float* ox, float* oy) {
            ImRect r;
            const bool has_rect = lookup_target_rect(st.panel, &r);
            if (second) {
                if (st.x2 && st.y2) {
                    *ox = static_cast<float>(*st.x2);
                    *oy = static_cast<float>(*st.y2);
                    return;
                }
                if (has_rect && (st.fx2 || st.fy2)) {
                    const float fx = std::clamp(static_cast<float>(st.fx2.value_or(st.fx.value_or(0.5))), 0.0f, 1.0f);
                    const float fy = std::clamp(static_cast<float>(st.fy2.value_or(st.fy.value_or(0.5))), 0.0f, 1.0f);
                    *ox = r.Min.x + fx * r.GetWidth();
                    *oy = r.Min.y + fy * r.GetHeight();
                    return;
                }
            }
            if (st.x && st.y) {
                *ox = static_cast<float>(*st.x);
                *oy = static_cast<float>(*st.y);
                return;
            }
            if (has_rect) {
                const float fx = std::clamp(static_cast<float>(st.fx.value_or(0.5)), 0.0f, 1.0f);
                const float fy = std::clamp(static_cast<float>(st.fy.value_or(0.5)), 0.0f, 1.0f);
                *ox = r.Min.x + fx * r.GetWidth();
                *oy = r.Min.y + fy * r.GetHeight();
                return;
            }
            if (has_ptr) {
                *ox = ptr_x;
                *oy = ptr_y;
                return;
            }
            *ox = static_cast<float>(target_w) * 0.5f;
            *oy = static_cast<float>(target_h) * 0.5f;
        };

        const std::size_t step_count = std::min(options.gestures.size(), caliper_builder::kBlueprintCheckGesturesMax);
        out.replay.reserve(step_count);
        for (std::size_t si = 0; si < step_count; ++si) {
            const caliper_builder::BlueprintGestureStep& st = options.gestures[si];
            const float step_dt = std::clamp(static_cast<float>(st.dt), 0.001f, 1.0f);
            const int btn = std::clamp(st.button, 0, 2);
            const std::vector<uint8_t> step_start_rgba = curr_rgba;

            bool step_mutated_links = false;
            bool saw_first_expected_link_frame = false;
            bool first_expected_link_updated = true;
            bool any_expected_link_frame = false;
            bool any_expected_link_updated = false;
            bool any_linked_view_changed_on_mutated_frame = false;
            bool broken_on_single_frame = false;
            std::set<caliper_builder::InputKey> step_mutated_keys;
            std::set<std::string> step_mutated_spaces;
            std::set<std::string> last_broken_siblings;
            std::set<caliper_builder::InputKey> last_broken_keys;
            std::set<std::string> last_broken_spaces;

            auto run_frame = [&](float dt, const std::function<void(ImGuiIO&)>& input) -> bool {
                const auto before_ver = rv->version_snapshot();
                const caliper_builder::CursorState before_cur = rh->cursor();
                const auto before_ks = rt->key_space_channel_versions();
                std::vector<uint8_t> prev_rgba = curr_rgba;
                const auto previous_areas = replay_areas;
                if (!canvas_->render_step(dt, input, draw_replay, &curr_rgba, &why)) {
                    return false;
                }
                ++replay_frame_count;
                double replay_frame_ms = 0.0;
                for (const blueprint::Panel& p : bp_replay.panels) {
                    const auto uo = rt->ui_panel_output(p.id);
                    if (uo) {
                        replay_frame_ms += uo->frame_ms;
                        double frame_cap = caliper_ui::limits::kQualityFrameMs;
                        merge_guards(out.guard_usage, uo->guard_usage);
                        if (replay_frame_count % caliper_ui::limits::kLintHeapSampleFrames == 0) {
                            auto& samples = replay_heaps[p.id];
                            samples.push_back(rt->collect_ui_panel_garbage(p.id));
                            if (samples.size() >= caliper_ui::limits::kLintHeapSamples) {
                                const auto begin = samples.end() - caliper_ui::limits::kLintHeapSamples;
                                if (std::adjacent_find(begin, samples.end(), std::greater_equal<std::size_t>()) == samples.end() &&
                                    samples.back() - *begin > caliper_ui::limits::kLintHeapDriftBytes) {
                                    const bool found = std::any_of(out.lint.begin(), out.lint.end(), [&](const auto& lint) {
                                        return lint.code == caliper_codes::kPieceUiLintHeapGrowth && lint.where == "panel." + p.id;
                                    });
                                    if (!found) out.lint.push_back({caliper_codes::kPieceUiLintHeapGrowth,
                                        "Post-GC heap increased across replay checkpoints beyond the 2 KiB allowance.",
                                        "panel." + p.id, 0, 0});
                                }
                            }
                        }
                        for (auto& panel_res : out.panels) {
                            if (panel_res.id != p.id) continue;
                            if (uo->loading) {
                                panel_res.loading = true;
                                panel_res.source_gate = uo->source_gate;
                                panel_res.shown_step = uo->shown_step;
                            }
                            panel_res.partial_frame |= uo->partial_frame;
                            merge_guards(panel_res.guard_usage, uo->guard_usage);
                            const auto old_peak = panel_res.peak_heap_bytes;
                            panel_res.peak_heap_bytes = std::max<std::uint64_t>(old_peak, uo->peak_memory_bytes);
                            out.peak_heap_bytes += panel_res.peak_heap_bytes - old_peak;
                            panel_res.frame_ms = std::max(panel_res.frame_ms, uo->frame_ms);
                            frame_cap = std::min(frame_cap, panel_res.frame_ms_cap);
                        }
                        auto replay_finding = [&](const char* code, const std::string& message,
                                                  const char* severity = "error") {
                            const auto where = "panel." + p.id;
                            const bool exists = std::any_of(out.lint.begin(), out.lint.end(), [&](const auto& item) {
                                return item.code == code && item.where == where && item.message == message;
                            });
                            if (!exists) out.lint.push_back({code, message, where, 0, 0, severity});
                        };
                        for (const auto& text : uo->clipped_text) {
                            push_unique_str(out.clipped_text, p.id + ": " + text);
                            replay_finding(caliper_codes::kPieceUiLintTextClipped, text);
                        }
                        for (const auto& text : uo->overlapping_text) {
                            push_unique_str(out.overlapping_text, p.id + ": " + text);
                            replay_finding(caliper_codes::kPieceUiLintTextOverlap, text);
                        }
                        const bool has_host_error = !uo->error.ok();
                        if (has_host_error) {
                            const std::string err_str = uo->error.code + ": " + uo->error.message;
                            push_unique_str(out.runtime_errors, p.id + ": " + err_str);
                            for (PanelCheckResult& panel_res : out.panels) {
                                if (panel_res.id == p.id && panel_res.runtime_error.empty()) {
                                    panel_res.runtime_error = err_str;
                                }
                            }
                        } else if (uo->frame_ms > caliper_ui::limits::kRunawayFrameMs) {
                            const std::string err_str =
                                std::string(caliper_codes::kProgramUiOverTime) + ": panel replay frame time " +
                                format_measured_ms(uo->frame_ms) + " ms exceeded runaway guard " +
                                format_budget_ms(caliper_ui::limits::kRunawayFrameMs) + " ms";
                            const std::string over_time_prefix =
                                p.id + ": " + std::string(caliper_codes::kProgramUiOverTime);
                            const bool already_over_time = std::any_of(
                                out.runtime_errors.begin(), out.runtime_errors.end(), [&](const std::string& re) {
                                    return re.rfind(over_time_prefix, 0) == 0;
                                });
                            if (!already_over_time) {
                                push_unique_str(out.runtime_errors, p.id + ": " + err_str);
                            }
                            for (PanelCheckResult& panel_res : out.panels) {
                                if (panel_res.id == p.id && panel_res.runtime_error.empty()) {
                                    panel_res.runtime_error = err_str;
                                }
                            }
                        } else if (uo->frame_ms > frame_cap) {
                            const std::string msg =
                                "Panel '" + p.id + "' replay frame rendered in " +
                                format_measured_ms(uo->frame_ms) + " ms, exceeding its " +
                                format_budget_ms(frame_cap) + " ms quality frame budget (below the " +
                                format_budget_ms(caliper_ui::limits::kRunawayFrameMs) +
                                " ms runaway guard); draw less in a frame, or move the work into a program.";
                            const std::string where = "panel." + p.id;
                            auto& worst_ms = panel_slow_frame_ms[p.id];
                            auto existing = std::find_if(
                                out.lint.begin(), out.lint.end(), [&](const BlueprintCheckLint& item) {
                                    return item.code == caliper_codes::kPieceUiLintSlowFrame && item.where == where;
                                });
                            if (existing == out.lint.end()) {
                                worst_ms = uo->frame_ms;
                                out.lint.push_back({caliper_codes::kPieceUiLintSlowFrame, msg, where, 0, 0, "warning"});
                            } else if (uo->frame_ms > worst_ms) {
                                worst_ms = uo->frame_ms;
                                existing->message = msg;
                                existing->severity = "warning";
                            }
                        }
                        if (uo->partial_frame) {
                            out.lint.push_back(BlueprintCheckLint{caliper_codes::kBlueprintLintPartialFrame,
                                "Gesture replay found an incomplete view frame.", "panel." + p.id, 0, 0});
                            return false;
                        }
                    }
                }
                out.total_frame_ms = std::max(out.total_frame_ms, replay_frame_ms);
                const auto after_ver = rv->version_snapshot();
                const caliper_builder::CursorState after_cur = rh->cursor();
                const auto after_ks = rt->key_space_channel_versions();
                const auto mutated = diff_mutated_inputs(before_ver, after_ver, before_cur, after_cur);
                std::set<std::string> mutated_hover_spaces;
                std::set<std::string> mutated_selection_spaces;
                std::set<std::string> mutated_spaces;
                for (const auto& [sp, v] : after_ks) {
                    const auto it = before_ks.find(sp);
                    const std::uint64_t prev_hov = (it != before_ks.end()) ? it->second.hover_version : 0;
                    const std::uint64_t prev_sel = (it != before_ks.end()) ? it->second.selection_version : 0;
                    if (v.hover_version != prev_hov) {
                        mutated_hover_spaces.insert(sp);
                        mutated_spaces.insert(sp);
                    }
                    if (v.selection_version != prev_sel) {
                        mutated_selection_spaces.insert(sp);
                        mutated_spaces.insert(sp);
                    }
                }
                for (const auto& [sp, v] : before_ks) {
                    if (after_ks.find(sp) == after_ks.end()) {
                        if (v.hover_version > 0) {
                            mutated_hover_spaces.insert(sp);
                            mutated_spaces.insert(sp);
                        }
                        if (v.selection_version > 0) {
                            mutated_selection_spaces.insert(sp);
                            mutated_spaces.insert(sp);
                        }
                    }
                }
                if (!mutated.empty() || !mutated_spaces.empty()) {
                    step_mutated_links = true;
                    step_mutated_keys.insert(mutated.begin(), mutated.end());
                    step_mutated_spaces.insert(mutated_spaces.begin(), mutated_spaces.end());
                    const auto& links = rt->last_draw_links();

                    std::set<std::string> frame_writers;
                    for (const std::string& w : links.ui_writers) frame_writers.insert(w);
                    for (const std::string& w : links.control_writers) frame_writers.insert(w);
                    for (const caliper_builder::InputKey& k : mutated) {
                        if (k.kind == caliper_builder::InputKey::Kind::selection && !k.id.empty()) {
                            frame_writers.insert(k.id);
                        }
                    }

                    std::set<std::string> frame_changed;
                    for (const auto& [pid, prect] : links.panel_rects) {
                        if (rect_pixels_changed(prev_rgba, curr_rgba, target_w, target_h, prect)) {
                            frame_changed.insert(pid);
                            if (!frame_writers.count(pid)) {
                                any_linked_view_changed_on_mutated_frame = true;
                            }
                        }
                    }

                    std::set<std::string> expected_siblings;
                    for (const auto& [pid, prect] : links.panel_rects) {
                        if (frame_writers.count(pid)) continue;
                        const auto dep_it = panel_deps.find(pid);
                        if (dep_it != panel_deps.end() &&
                            panel_depends_on_mutated(
                                dep_it->second, mutated, mutated_hover_spaces, mutated_selection_spaces,
                                frame_writers)) {
                            expected_siblings.insert(pid);
                        }
                    }

                    if (!expected_siblings.empty()) {
                        any_expected_link_frame = true;
                        bool updated = false;
                        for (const std::string& sib : expected_siblings) {
                            if (frame_changed.count(sib)) {
                                updated = true;
                                break;
                            }
                        }
                        if (!saw_first_expected_link_frame) {
                            saw_first_expected_link_frame = true;
                            first_expected_link_updated = updated;
                        }
                        if (updated) {
                            any_expected_link_updated = true;
                        } else {
                            last_broken_siblings = expected_siblings;
                            last_broken_keys = mutated;
                            last_broken_spaces = mutated_spaces;
                            if (st.op != "drag") broken_on_single_frame = true;
                        }
                    }
                    if (st.expect_linked_change) {
                        // An explicit link assertion can target areas within one panel.
                        // Exclude each writer's current and previous rectangle,
                        // including nested control regions.
                        // A moving handle alone must never certify a companion view.
                        for (const auto& [pid, areas] : replay_areas) {
                            auto region_rect = [](const caliper_ui::UiAreaLinkRegion& area) {
                                return ImRect(ImVec2(area.rect[0], area.rect[1]), ImVec2(area.rect[2], area.rect[3]));
                            };
                            std::set<std::string> writer_ids;
                            for (const auto& area : areas)
                                if (area.writes_links) writer_ids.insert(area.id);
                            for (const auto& area : areas) {
                                if (area.writes_links) continue;
                                const auto deps = area_link_deps(bp_replay, pid, area.reads);
                                if (!panel_depends_on_mutated(deps, mutated, mutated_hover_spaces,
                                                              mutated_selection_spaces, frame_writers)) continue;
                                // Background writers do not occlude a higher inset.
                                // A nested control still masks pixels inside its parent.
                                std::vector<ImRect> writer_rects;
                                for (const auto& writer : areas)
                                    if (writer.writes_links && writer.stack_order > area.stack_order)
                                        writer_rects.push_back(region_rect(writer));
                                if (const auto old = previous_areas.find(pid); old != previous_areas.end()) {
                                    const auto old_reader = std::find_if(old->second.begin(), old->second.end(),
                                        [&](const auto& previous) { return previous.id == area.id; });
                                    const auto& reader_order = old_reader == old->second.end() ? area.stack_order : old_reader->stack_order;
                                    for (const auto& writer : old->second)
                                        if ((writer.writes_links || writer_ids.count(writer.id)) && writer.stack_order > reader_order)
                                            writer_rects.push_back(region_rect(writer));
                                }
                                const bool updated = rect_pixels_changed(prev_rgba, curr_rgba, target_w, target_h,
                                                                         region_rect(area), writer_rects);
                                any_expected_link_frame = true;
                                if (!saw_first_expected_link_frame) {
                                    saw_first_expected_link_frame = true;
                                    first_expected_link_updated = updated;
                                }
                                if (updated) {
                                    any_expected_link_updated = true;
                                    any_linked_view_changed_on_mutated_frame = true;
                                } else {
                                    // A later update or another area cannot erase this failure.
                                    broken_on_single_frame = true;
                                    last_broken_siblings.insert(pid + "/area." + area.id);
                                    last_broken_keys = mutated;
                                    last_broken_spaces = mutated_spaces;
                                }
                            }
                        }
                    }
                }
                return true;
            };

            auto ensure_hover = [&](float tx, float ty) -> bool {
                if (!has_ptr || std::fabs(tx - ptr_x) > 0.5f || std::fabs(ty - ptr_y) > 0.5f) {
                    if (!run_frame(step_dt, [tx, ty](ImGuiIO& io) { io.AddMousePosEvent(tx, ty); })) return false;
                    has_ptr = true;
                    ptr_x = tx;
                    ptr_y = ty;
                }
                return true;
            };

            auto drain_scene_picks = [&]() -> bool {
                for (int extra = 0; extra < 3 && rt->has_pending_scene_pick(); ++extra) {
                    if (!run_frame(step_dt, nullptr)) return false;
                }
                return true;
            };

            auto all_ui_panels_settled = [&]() -> bool {
                for (const blueprint::Panel& p : bp_replay.panels) {
                    if (p.primitive != blueprint::Primitive::ui) continue;
                    const auto uo = rt->ui_panel_output(p.id);
                    if (uo && (!uo->anim_settled || uo->loading)) return false;
                }
                return true;
            };

            bool ok_step = true;
            if (st.op == "move") {
                float tx = 0.0f, ty = 0.0f;
                resolve_point(st, false, &tx, &ty);
                ok_step = run_frame(step_dt, [tx, ty](ImGuiIO& io) { io.AddMousePosEvent(tx, ty); });
                has_ptr = true;
                ptr_x = tx;
                ptr_y = ty;
            } else if (st.op == "down") {
                float tx = 0.0f, ty = 0.0f;
                resolve_point(st, false, &tx, &ty);
                ok_step = ensure_hover(tx, ty) &&
                          run_frame(step_dt, [btn](ImGuiIO& io) { io.AddMouseButtonEvent(btn, true); });
            } else if (st.op == "up") {
                if ((st.x && st.y) || !st.panel.empty()) {
                    float tx = 0.0f, ty = 0.0f;
                    resolve_point(st, false, &tx, &ty);
                    ok_step = ensure_hover(tx, ty);
                }
                if (ok_step) {
                    ok_step = run_frame(step_dt, [btn](ImGuiIO& io) { io.AddMouseButtonEvent(btn, false); }) &&
                              drain_scene_picks();
                }
            } else if (st.op == "click") {
                float tx = 0.0f, ty = 0.0f;
                resolve_point(st, false, &tx, &ty);
                ok_step = ensure_hover(tx, ty) &&
                          run_frame(step_dt, [btn](ImGuiIO& io) { io.AddMouseButtonEvent(btn, true); }) &&
                          run_frame(step_dt, [btn](ImGuiIO& io) { io.AddMouseButtonEvent(btn, false); }) &&
                          drain_scene_picks();
            } else if (st.op == "drag") {
                float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
                resolve_point(st, false, &x0, &y0);
                resolve_point(st, true, &x1, &y1);
                const int nframes = st.frames > 0
                                        ? std::clamp(st.frames, 1, caliper_builder::kBlueprintCheckGestureDragFramesMax)
                                        : 4;
                ok_step = ensure_hover(x0, y0) &&
                          run_frame(step_dt, [btn](ImGuiIO& io) { io.AddMouseButtonEvent(btn, true); });
                for (int f = 1; ok_step && f <= nframes; ++f) {
                    const float t = static_cast<float>(f) / static_cast<float>(nframes);
                    const float cx = x0 + (x1 - x0) * t;
                    const float cy = y0 + (y1 - y0) * t;
                    ok_step = run_frame(step_dt, [cx, cy](ImGuiIO& io) { io.AddMousePosEvent(cx, cy); });
                    has_ptr = true;
                    ptr_x = cx;
                    ptr_y = cy;
                }
                if (ok_step) {
                    ok_step = run_frame(step_dt, [btn](ImGuiIO& io) { io.AddMouseButtonEvent(btn, false); }) &&
                              drain_scene_picks();
                }
            } else if (st.op == "wheel") {
                float tx = 0.0f, ty = 0.0f;
                resolve_point(st, false, &tx, &ty);
                const float wx = static_cast<float>(st.wheel_x);
                const float wy = static_cast<float>(st.wheel_y);
                ok_step = ensure_hover(tx, ty) &&
                          run_frame(step_dt, [wx, wy](ImGuiIO& io) { io.AddMouseWheelEvent(wx, wy); });
            } else if (st.op == "key") {
                const ImGuiKey key_code = parse_gesture_key(st.key);
                if (key_code != ImGuiKey_None) {
                    ok_step = run_frame(step_dt, [key_code](ImGuiIO& io) { io.AddKeyEvent(key_code, true); }) &&
                              run_frame(step_dt, [key_code](ImGuiIO& io) { io.AddKeyEvent(key_code, false); });
                } else {
                    ok_step = run_frame(step_dt, nullptr);
                }
            } else if (st.op == "settle") {
                const int max_frames =
                    st.frames > 0
                        ? std::clamp(st.frames, 1, caliper_builder::kBlueprintCheckGestureSettleFramesMax)
                        : caliper_builder::kBlueprintCheckGestureSettleFramesDefault;
                for (int f = 0; ok_step && f < max_frames && (f == 0 || !all_ui_panels_settled()); ++f) {
                    ok_step = run_frame(step_dt, nullptr);
                }
            } else {
                // "wait" (or unknown fallback)
                const int nframes = st.frames > 0
                                        ? std::clamp(st.frames, 1, caliper_builder::kBlueprintCheckGestureDragFramesMax)
                                        : 1;
                for (int f = 0; ok_step && f < nframes; ++f) {
                    ok_step = run_frame(step_dt, nullptr);
                }
            }

            if (!ok_step) {
                teardown_rt();
                out.error = "Gesture replay step " + std::to_string(si) + " (" + st.op + ") failed: " + why + ".";
                return out;
            }

            GestureReplayStepResult step_res;
            step_res.step = static_cast<int>(si);
            step_res.op = st.op;
            step_res.mutated_links = step_mutated_links;
            step_res.anim_settled = all_ui_panels_settled();

            const auto& final_links = rt->last_draw_links();
            for (const blueprint::Panel& p : bp_replay.panels) {
                const auto it = final_links.panel_rects.find(p.id);
                if (it != final_links.panel_rects.end() &&
                    rect_pixels_changed(step_start_rgba, curr_rgba, target_w, target_h, it->second)) {
                    step_res.changed_panels.push_back(p.id);
                }
            }

            const auto mask_pending = [&] {
                for (const auto& [space, status] : rt->pick_mask_status())
                    if (status.version != status.snapshot_version) return true;
                return false;
            };
            const auto mask_deadline = std::chrono::steady_clock::now() +
                std::chrono::milliseconds(caliper_pick::kPickSnapshotWaitMs);
            while (mask_pending() && std::chrono::steady_clock::now() < mask_deadline) {
                if (!run_frame(step_dt, nullptr)) {
                    teardown_rt();
                    out.error = "GPU selection snapshot could not complete: " + why;
                    return out;
                }
            }
            if (mask_pending()) {
                out.lint.push_back(BlueprintCheckLint{caliper_codes::kBlueprintLintBrokenLink,
                    "GPU selection snapshot did not complete before the wait deadline.",
                    "replay[" + std::to_string(si) + "]", 0, 0});
            }

            bool linked_ok = true;
            std::string broken_reason;
            if (any_expected_link_frame &&
                (!first_expected_link_updated || !any_expected_link_updated || broken_on_single_frame)) {
                linked_ok = false;
                std::string sibs;
                for (const std::string& sid : last_broken_siblings) {
                    if (!sibs.empty()) sibs += ", ";
                    sibs += sid;
                }
                broken_reason = "Gesture step " + std::to_string(si) + " (" + st.op + ") mutated " +
                                format_mutated_keys(last_broken_keys, last_broken_spaces) +
                                ", but linked panel or area view(s) [" + sibs +
                                "] did not change rendered pixels on the same frame.";
            } else if (st.expect_linked_change) {
                if (!step_mutated_links) {
                    linked_ok = false;
                    broken_reason = "Gesture step " + std::to_string(si) + " (" + st.op +
                                    ") expected a linked update, but no state, pick, hover, or cursor write occurred.";
                } else if (!any_linked_view_changed_on_mutated_frame) {
                    linked_ok = false;
                    broken_reason = "Gesture step " + std::to_string(si) + " (" + st.op + ") mutated " +
                                    format_mutated_keys(step_mutated_keys, step_mutated_spaces) +
                                    ", but no linked panel or area changed rendered pixels on the same frame.";
                }
            }
            step_res.linked_changed = linked_ok;
            if (!linked_ok) {
                out.lint.push_back(BlueprintCheckLint{
                    caliper_codes::kBlueprintLintBrokenLink,
                    broken_reason,
                    "replay[" + std::to_string(si) + "]",
                    0,
                    0,
                });
            }

            if (!export_encode_png(curr_rgba.data(), static_cast<uint32_t>(target_w), static_cast<uint32_t>(target_h),
                                   &step_res.png)) {
                teardown_rt();
                out.error = "Gesture replay step " + std::to_string(si) + " PNG encoding failed.";
                return out;
            }
            out.replay.push_back(std::move(step_res));
        }

        for (const auto& [panel_id, samples] : replay_heaps) {
            if (samples.empty()) continue;
            const auto growth = static_cast<std::int64_t>(rt->collect_ui_panel_garbage(panel_id)) -
                                static_cast<std::int64_t>(samples.front());
            for (auto& panel_res : out.panels) {
                if (panel_res.id != panel_id || growth <= panel_res.heap_growth_bytes) continue;
                out.heap_growth_bytes += growth - panel_res.heap_growth_bytes;
                panel_res.heap_growth_bytes = growth;
            }
        }
        teardown_rt();
    }

    return out;
}

caliper_builder::CommandOutput blueprint_check_output(const BlueprintCheckResult& result) {
    if (!result.ok()) {
        return caliper_builder::CommandOutput::fail(
            caliper_builder::Error(caliper_codes::kPanelRenderFailed, result.error));
    }
    auto guard_usage_to_json = [](const std::map<std::string, caliper_ui::UiGuardEntry>& usage) {
        nlohmann::json obj = nlohmann::json::object();
        for (const auto& [k, v] : usage) {
            obj[k] = {{"used", v.used}, {"limit", v.limit}, {"ratio", v.ratio}};
        }
        return obj;
    };
    nlohmann::json checks = nlohmann::json::array();
    for (const auto& check : result.checks) {
        auto payload = blueprint_check_output(check).result;
        payload.erase("checks");
        payload.erase("guard_usage");
        for (auto& panel : payload["panels"]) {
            panel = {{"id", panel["id"]}, {"width", panel["width"]}, {"height", panel["height"]},
                     {"png_base64", panel["png_base64"]}};
        }
        checks.push_back(std::move(payload));
    }
    nlohmann::json panels = nlohmann::json::array();
    for (const PanelCheckResult& p : result.panels) {
        panels.push_back({
            {"id", p.id},
            {"primitive", p.primitive},
            {"width", p.width},
            {"height", p.height},
            {"png_base64", blueprint_base64(p.png)},
            {"frame_ms", p.frame_ms},
            {"peak_heap_bytes", p.peak_heap_bytes},
            {"heap_growth_bytes", p.heap_growth_bytes},
            {"guard_usage", guard_usage_to_json(p.guard_usage)},
            {"runtime_error", p.runtime_error},
            {"sources_ready", p.source_gate.ready},
            {"sources_bound", p.source_gate.total},
            {"loading", p.loading},
            {"empty_state", p.empty_state},
            {"partial_frame", p.partial_frame},
            {"shown_step", p.shown_step ? nlohmann::json(*p.shown_step) : nlohmann::json(nullptr)},
            {"missing_sources", p.missing_sources},
            {"empty_sources", p.empty_sources},
            {"nan_sources", p.nan_sources},
            {"clipped_text", p.clipped_text},
            {"overlapping_text", p.overlapping_text},
        });
    }
    nlohmann::json replay = nlohmann::json::array();
    for (const GestureReplayStepResult& r : result.replay) {
        replay.push_back({
            {"step", r.step},
            {"op", r.op},
            {"png_base64", blueprint_base64(r.png)},
            {"changed_panels", r.changed_panels},
            {"mutated_links", r.mutated_links},
            {"linked_changed", r.linked_changed},
            {"anim_settled", r.anim_settled},
        });
    }
    nlohmann::json lint = nlohmann::json::array();
    for (const BlueprintCheckLint& l : result.lint) {
        lint.push_back({
            {"severity", l.severity == "warning" ? "warning" : "error"},
            {"code", l.code},
            {"message", l.message},
            {"where", l.where},
            {"line", l.line},
            {"column", l.column},
        });
    }
    return caliper_builder::CommandOutput::ok({
        {"fixture", result.fixture},
        {"width", result.width},
        {"height", result.height},
        {"checks", std::move(checks)},
        {"total_frame_ms", result.total_frame_ms},
        {"peak_heap_bytes", result.peak_heap_bytes},
        {"heap_growth_bytes", result.heap_growth_bytes},
        {"guard_usage", guard_usage_to_json(result.guard_usage)},
        {"panels", std::move(panels)},
        {"replay", std::move(replay)},
        {"runtime_errors", result.runtime_errors},
        {"missing_sources", result.missing_sources},
        {"empty_sources", result.empty_sources},
        {"nan_values", result.nan_values},
        {"clipped_text", result.clipped_text},
        {"overlapping_text", result.overlapping_text},
        {"lint", std::move(lint)},
    });
}

std::string blueprint_base64(const std::string& bytes) {
    static const char* const k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= bytes.size(); i += 3) {
        const uint32_t v = (uint32_t)(uint8_t)bytes[i] << 16 | (uint32_t)(uint8_t)bytes[i + 1] << 8 | (uint8_t)bytes[i + 2];
        out += k[v >> 18];
        out += k[(v >> 12) & 63];
        out += k[(v >> 6) & 63];
        out += k[v & 63];
    }
    if (i + 1 == bytes.size()) {
        const uint32_t v = (uint32_t)(uint8_t)bytes[i] << 16;
        out += k[v >> 18];
        out += k[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == bytes.size()) {
        const uint32_t v = (uint32_t)(uint8_t)bytes[i] << 16 | (uint32_t)(uint8_t)bytes[i + 1] << 8;
        out += k[v >> 18];
        out += k[(v >> 12) & 63];
        out += k[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

}  // namespace caliper_host
