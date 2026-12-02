// blueprint_offscreen.cpp: a blueprint or one panel drawn into an offscreen canvas
// (blueprint_offscreen.h).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_entities.h"
#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/component_kit.h"

#include "../../caliper_codes.gen.h"
#include "core_lifecycle.h"
#include "export_service.h"
#include "live/live_scene.h"
#include "renderer/host_renderer.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/session/values.h>

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <map>
#include <set>

namespace caliper_host {

namespace blueprint = caliper_builder::blueprint;

namespace {
// The canvas whose atlas sternbild::fonts() points into, when one loaded the
// house faces itself.
BlueprintOffscreen* g_font_owner = nullptr;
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
    return c;
}

BlueprintOffscreen::~BlueprintOffscreen() {
    if (g_font_owner == this) g_font_owner = nullptr;
    if (!imgui_) return;
    Saved saved;
    ImGui::SetCurrentContext(imgui_);
    ImPlot::SetCurrentContext(implot_);
    ImPlot3D::SetCurrentContext(implot3d_);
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

bool BlueprintOffscreen::render(int frames, const std::function<void(const ImRect&)>& draw, std::vector<uint8_t>* rgba,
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
    for (int f = 0; f < std::max(1, frames); ++f) {
        io.DisplaySize = ImVec2((float)w_, (float)h_);
        io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
        io.DeltaTime = 1.0f / 60.0f;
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
    }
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
    view.key = &key;
    // The annotations, the cursor line and the bound texts, as the page draws them.
    BlueprintLiveHost host;
    host.values = values_;
    host.history = history_;
    host.blueprint = &s;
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
            draw_panel_overlays(*panel, f.content, canvas_->look(), host);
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

std::string blueprint_source_origin(const blueprint::Blueprint& bp, const std::string& source_id) {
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
    return origin.rfind("live:eval.", 0) == 0;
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
    return blueprint_source_origin(bp, binding_root_source(it->second.bindings.front()));
}

std::string extract_eval_identifier(const std::string& text) {
    constexpr std::string_view kPrefix = "live:eval.";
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
    while (end > pos + kPrefix.size() && text[end - 1] == '.') --end;
    return text.substr(pos, end - pos);
}

std::string eval_error_source(const blueprint::Blueprint& bp,
                              const blueprint::Panel& panel,
                              const caliper_builder::Error& err) {
    if (const std::string id = extract_eval_identifier(err.where); !id.empty()) return id;
    if (!err.where.empty()) {
        const std::string src_origin = blueprint_source_origin(bp, err.where);
        if (is_eval_origin(src_origin)) return src_origin;
        const std::string bind_origin = slot_origin(bp, panel, err.where);
        if (is_eval_origin(bind_origin)) return bind_origin;
    }
    if (const std::string id = extract_eval_identifier(err.message); !id.empty()) return id;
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
    const std::string origin = blueprint_source_origin(bp, slot.source);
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

}  // namespace

BlueprintCheckResult OffscreenPanelRenderer::check_blueprint(
    const blueprint::Blueprint& s,
    const std::vector<caliper_builder::PanelData>& panel_data,
    int width,
    int height) {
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
                                         ec == caliper_codes::kResolveUnavailable);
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
                    ec == caliper_codes::kResolveUnavailable) {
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

        std::vector<uint8_t> rgba;
        BlueprintPanelFrame last_frame;
        bool handled_entities = false;

#if defined(__APPLE__)
        if (panel.primitive == blueprint::Primitive::scene && !panel.entities.empty() && canvas_->native_device()) {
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
                const auto t0 = std::chrono::steady_clock::now();
                if (!scene_view.render(static_cast<uint32_t>(pr.width), static_cast<uint32_t>(pr.height), 1.0f,
                                       0xff161616u, &why)) {
                    out.error = "The scene panel '" + panel.id + "' could not be drawn: " + why + ".";
                    return out;
                }
                const auto t1 = std::chrono::steady_clock::now();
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
            const bool drawn = canvas_->render(
                3,
                [&](const ImRect& area) {
                    const auto t0 = std::chrono::steady_clock::now();
                    last_frame = draw_blueprint_panel(view, area, canvas_->look(), canvas_->textures());
                    draw_panel_overlays(panel, last_frame.content, canvas_->look(), live_host);
                    const auto t1 = std::chrono::steady_clock::now();
                    last_draw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                },
                &rgba, &why);

            caliper_ui::UiPanelDrawOutput ui_out;
            bool ui_has_program = false;
            if (ui_session) {
                ui_has_program = ui_session->has_program();
                ui_out = ui_session->last_output();
                pr.frame_ms_cap = ui_session->frame_ms_cap();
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
            } else {
                pr.frame_ms = last_draw_ms;
            }
        }

        if (!export_encode_png(rgba.data(), static_cast<uint32_t>(pr.width), static_cast<uint32_t>(pr.height),
                               &pr.png)) {
            out.error = "The panel '" + panel.id + "' image could not be encoded as PNG.";
            return out;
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
        double last_draw_ms = 0.0;
        std::optional<caliper_ui::UiPanelDrawOutput> comp_out;
        const bool drawn = canvas_->render(
            3,
            [&](const ImRect& area) {
                clear_last_drawn_component_output();
                const auto t0 = std::chrono::steady_clock::now();
                draw_blueprint_control(control, area, canvas_->look(), control_host);
                const auto t1 = std::chrono::steady_clock::now();
                last_draw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                comp_out = last_drawn_component_output();
            },
            &ctrl_rgba, &why);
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

        if (cr.frame_ms > cr.frame_ms_cap && cr.runtime_error.empty()) {
            cr.runtime_error = std::string(caliper_codes::kProgramUiOverTime) +
                               ": control frame time " + std::to_string(cr.frame_ms) +
                               " ms exceeded cap " + std::to_string(cr.frame_ms_cap) + " ms";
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

    return out;
}

caliper_builder::CommandOutput blueprint_check_output(const BlueprintCheckResult& result) {
    if (!result.ok()) {
        return caliper_builder::CommandOutput::fail(
            caliper_builder::Error(caliper_codes::kPanelRenderFailed, result.error));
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
            {"runtime_error", p.runtime_error},
            {"missing_sources", p.missing_sources},
            {"empty_sources", p.empty_sources},
            {"nan_sources", p.nan_sources},
            {"clipped_text", p.clipped_text},
            {"overlapping_text", p.overlapping_text},
        });
    }
    nlohmann::json lint = nlohmann::json::array();
    for (const BlueprintCheckLint& l : result.lint) {
        lint.push_back({
            {"code", l.code},
            {"message", l.message},
            {"where", l.where},
            {"line", l.line},
            {"column", l.column},
        });
    }
    return caliper_builder::CommandOutput::ok({
        {"total_frame_ms", result.total_frame_ms},
        {"panels", std::move(panels)},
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
