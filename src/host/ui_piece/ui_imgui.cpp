#include "ui_piece/ui_imgui.h"

#include "caliper_codes.gen.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/ui_recovery.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

ImFont* font_or_current(ImFont* font) {
    return font ? font : ImGui::GetFont();
}

bool limits_equal(const UiFrameLimits& a, const UiFrameLimits& b) {
    return a.max_memory_bytes == b.max_memory_bytes &&
           a.max_steps == b.max_steps &&
           a.max_frame_ms == b.max_frame_ms &&
           a.max_widgets == b.max_widgets &&
           a.max_plot_points == b.max_plot_points &&
           a.max_commands == b.max_commands;
}

class ImGuiUiBackend final : public UiBackend {
public:
    ImGuiUiBackend(const UiLookColors& look, std::vector<UiWidgetRect>& widgets)
        : look_(look), widgets_(widgets) {}

    void text(std::string_view content, bool muted, bool mono) override {
        ImFont* font = mono ? look_.mono_font : look_.ui_font;
        const float size = mono ? look_.mono_size : look_.ui_size;
        const ImU32 color = muted
            ? (look_.secondary ? look_.secondary : sternbild::col::secondary)
            : (look_.text ? look_.text : sternbild::col::parchment);

        const bool pushed_font = (font != nullptr);
        if (pushed_font)
            ImGui::PushFont(font, size);
        ImGui::PushStyleColor(ImGuiCol_Text, color);
        ImGui::TextUnformatted(content.data(), content.data() + content.size());
        ImGui::PopStyleColor();
        if (pushed_font)
            ImGui::PopFont();
    }

    bool button(std::string_view label, float width, float height) override {
        const std::string label_str(label);
        const bool clicked = ImGui::Button(label_str.c_str(), ImVec2(width, height));
        record_last_item("button", label_str);
        return clicked;
    }

    std::pair<double, bool> slider(
        std::string_view label,
        double value,
        double min_v,
        double max_v) override {
        const std::string label_str(label);
        double lo = min_v;
        double hi = max_v;
        if (lo > hi)
            std::swap(lo, hi);
        double current = value;
        const bool changed = ImGui::SliderScalar(
            label_str.c_str(),
            ImGuiDataType_Double,
            &current,
            &lo,
            &hi);
        record_last_item("slider", label_str);
        return {current, changed};
    }

    std::pair<bool, bool> checkbox(std::string_view label, bool value) override {
        const std::string label_str(label);
        bool current = value;
        const bool changed = ImGui::Checkbox(label_str.c_str(), &current);
        record_last_item("checkbox", label_str);
        return {current, changed};
    }

    bool plot_begin(std::string_view title, const UiPlotOptions& opts) override {
        const std::string title_str(title);
        const ImU32 ground = look_.ground ? look_.ground : sternbild::col::ground;
        const ImU32 rule_faint = look_.rule_faint ? look_.rule_faint : sternbild::col::rule_faint;
        const ImU32 secondary = look_.secondary ? look_.secondary : sternbild::col::secondary;
        const ImU32 faint = look_.faint ? look_.faint : sternbild::col::faint;

        ImPlot::PushStyleColor(ImPlotCol_FrameBg, IM_COL32_BLACK_TRANS);
        ImPlot::PushStyleColor(ImPlotCol_PlotBg, sternbild::col::deep);
        ImPlot::PushStyleColor(ImPlotCol_PlotBorder, sternbild::col::rule);
        ImPlot::PushStyleColor(ImPlotCol_LegendBg, sternbild::with_alpha(ground, 230));
        ImPlot::PushStyleColor(ImPlotCol_LegendBorder, sternbild::col::rule);
        ImPlot::PushStyleColor(ImPlotCol_LegendText, secondary);
        ImPlot::PushStyleColor(ImPlotCol_InlayText, secondary);
        ImPlot::PushStyleColor(ImPlotCol_AxisText, faint);
        ImPlot::PushStyleColor(ImPlotCol_AxisGrid, rule_faint);
        ImPlot::PushStyleColor(ImPlotCol_AxisTick, sternbild::col::rule);
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(4.0f, 6.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_LabelPadding, ImVec2(5.0f, 4.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_MajorTickLen, ImVec2(4.0f, 4.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_MinorTickLen, ImVec2(2.0f, 2.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.0f, 0.05f));

        plot_pushed_font_ = (look_.mono_font != nullptr);
        if (plot_pushed_font_)
            ImGui::PushFont(look_.mono_font, std::max(10.0f, look_.mono_size - 1.0f));

        const float w = (opts.width == 0.0f) ? -1.0f : opts.width;
        const float h = (opts.height <= 0.0f) ? 180.0f : opts.height;
        const ImPlotFlags flags = ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect;
        const bool opened = ImPlot::BeginPlot(title_str.c_str(), ImVec2(w, h), flags);
        if (!opened) {
            pop_plot_style();
            return false;
        }

        const char* x_lbl = opts.x_label.empty() ? nullptr : opts.x_label.c_str();
        const char* y_lbl = opts.y_label.empty() ? nullptr : opts.y_label.c_str();
        ImPlot::SetupAxes(x_lbl, y_lbl, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);

        active_plot_title_ = title_str;
        plot_style_active_ = true;
        return true;
    }

    void plot_line(
        std::string_view label,
        const double* xs,
        const double* ys,
        std::size_t count) override {
        if (!plot_style_active_ || count == 0 || !xs || !ys)
            return;
        const std::string label_str(label);
        ImPlot::PlotLine(label_str.c_str(), xs, ys, static_cast<int>(count));
    }

    void plot_finish() override {
        if (!plot_style_active_)
            return;
        const ImVec2 plot_pos = ImPlot::GetPlotPos();
        const ImVec2 plot_size = ImPlot::GetPlotSize();
        ImPlot::EndPlot();

        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        if (rmax.x > rmin.x && rmax.y > rmin.y) {
            widgets_.push_back(UiWidgetRect{
                "plot",
                active_plot_title_,
                {rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y},
            });
        } else {
            widgets_.push_back(UiWidgetRect{
                "plot",
                active_plot_title_,
                {plot_pos.x, plot_pos.y, plot_size.x, plot_size.y},
            });
        }

        pop_plot_style();
        plot_style_active_ = false;
        active_plot_title_.clear();
    }

private:
    void pop_plot_style() {
        if (plot_pushed_font_) {
            ImGui::PopFont();
            plot_pushed_font_ = false;
        }
        ImPlot::PopStyleVar(5);
        ImPlot::PopStyleColor(10);
    }

    void record_last_item(const char* kind, const std::string& label) {
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        widgets_.push_back(UiWidgetRect{
            kind,
            label,
            {rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y},
        });
    }

    const UiLookColors& look_;
    std::vector<UiWidgetRect>& widgets_;
    std::string active_plot_title_;
    bool plot_style_active_ = false;
    bool plot_pushed_font_ = false;
};

}  // namespace

UiLookColors sternbild_ui_look() {
    UiLookColors l;
    l.ui_font = sternbild::fonts().ui;
    l.mono_font = sternbild::fonts().mono;
    l.ui_size = sternbild::font_size::ui;
    l.small_size = sternbild::font_size::ui_small;
    l.mono_size = sternbild::font_size::ui_small;
    l.ground = sternbild::col::ground;
    l.plate = sternbild::col::plate;
    l.rule_faint = sternbild::col::rule_faint;
    l.text = sternbild::col::parchment;
    l.secondary = sternbild::col::secondary;
    l.faint = sternbild::col::faint;
    l.accent = sternbild::col::bronze;
    l.line = sternbild::col::parchment;
    return l;
}

void draw_ui_error_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiDiagnostic& diag,
    const UiLookColors& look,
    std::string_view heading) {
    const float w = rect_max.x - rect_min.x;
    const float h = rect_max.y - rect_min.y;
    if (w <= 1.0f || h <= 1.0f)
        return;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (!dl)
        return;

    const ImU32 ground = look.ground ? look.ground : sternbild::col::ground;
    const ImU32 plate = look.plate ? look.plate : sternbild::col::plate;
    const ImU32 secondary = look.secondary ? look.secondary : sternbild::col::secondary;

    ImFont* ui_font = font_or_current(look.ui_font);
    ImFont* mono_font = font_or_current(look.mono_font);
    const float ui_size = look.ui_size > 0.0f ? look.ui_size : 15.0f;
    const float small_size = look.small_size > 0.0f ? look.small_size : 13.0f;
    const float mono_size = look.mono_size > 0.0f ? look.mono_size : 13.0f;

    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(rect_min, rect_max, ground);

    const std::string heading_str = heading.empty() ? std::string("UI piece error") : std::string(heading);
    std::string meta_str = diag.code.empty() ? std::string(caliper_codes::kProgramUiError) : diag.code;
    if (diag.line > 0) {
        meta_str += "  line " + std::to_string(diag.line);
        if (diag.column > 0)
            meta_str += ":" + std::to_string(diag.column);
    }

    const float outer_inset = std::min(16.0f, std::min(w, h) * 0.1f);
    const float max_card_w = std::max(32.0f, std::min(w - 2.0f * outer_inset, 480.0f));
    const float pad_x = 14.0f;
    const float pad_y = 12.0f;
    const float accent_h = 4.0f;
    const float inner_w = std::max(16.0f, max_card_w - 2.0f * pad_x);

    const ImVec2 head_sz = ui_font->CalcTextSizeA(ui_size, FLT_MAX, inner_w, heading_str.c_str());
    const ImVec2 meta_sz = mono_font->CalcTextSizeA(mono_size, FLT_MAX, inner_w, meta_str.c_str());
    const ImVec2 msg_sz = diag.message.empty()
        ? ImVec2(0.0f, 0.0f)
        : ui_font->CalcTextSizeA(small_size, FLT_MAX, inner_w, diag.message.c_str());

    const float gap1 = 6.0f;
    const float gap2 = diag.message.empty() ? 0.0f : 8.0f;
    const float card_w = std::min(
        w - 2.0f * outer_inset,
        std::ceil(std::max({head_sz.x, meta_sz.x, std::min(msg_sz.x, inner_w), 180.0f})) + 2.0f * pad_x + 2.0f);
    const float wrap_w_est = std::max(16.0f, std::round(card_w) - 2.0f * pad_x);
    const ImVec2 msg_sz_final = diag.message.empty()
        ? ImVec2(0.0f, 0.0f)
        : ui_font->CalcTextSizeA(small_size, FLT_MAX, wrap_w_est, diag.message.c_str());
    const float content_h = head_sz.y + gap1 + meta_sz.y + gap2 + std::min(msg_sz_final.y, small_size * 8.0f);
    const float card_h = std::min(
        h - 2.0f * outer_inset,
        std::ceil(accent_h + 2.0f * pad_y + content_h));

    const float card_x = std::round(rect_min.x + std::max(outer_inset, (w - card_w) * 0.5f));
    const float card_y = std::round(rect_min.y + std::max(outer_inset, (h - card_h) * 0.5f));
    const ImVec2 card_min(card_x, card_y);
    const ImVec2 card_max(std::min(rect_max.x - 1.0f, card_x + std::round(card_w)),
                          std::min(rect_max.y - 1.0f, card_y + std::round(card_h)));

    dl->AddRectFilled(card_min, card_max, plate);
    dl->AddRectFilled(
        card_min,
        ImVec2(card_max.x, std::min(card_max.y, card_min.y + accent_h)),
        sternbild::col::status_error);
    dl->AddRect(card_min, card_max, sternbild::col::status_error, 0.0f, 0, 1.0f);

    const float text_x = card_min.x + pad_x;
    const float wrap_w = std::max(16.0f, (card_max.x - card_min.x) - 2.0f * pad_x);
    float y = card_min.y + accent_h + pad_y;

    dl->AddText(ui_font, ui_size, ImVec2(text_x, y), sternbild::col::error_text,
                heading_str.c_str(), heading_str.c_str() + heading_str.size(), wrap_w);
    y += head_sz.y + gap1;

    dl->AddText(mono_font, mono_size, ImVec2(text_x, y), sternbild::col::error_text,
                meta_str.c_str(), meta_str.c_str() + meta_str.size(), wrap_w);
    y += meta_sz.y + gap2;

    if (!diag.message.empty() && y < card_max.y - 4.0f) {
        dl->PushClipRect(ImVec2(text_x, y), ImVec2(card_max.x - pad_x, card_max.y - 4.0f), true);
        dl->AddText(ui_font, small_size, ImVec2(text_x, y), secondary,
                    diag.message.c_str(), diag.message.c_str() + diag.message.size(), wrap_w);
        dl->PopClipRect();
    }

    dl->PopClipRect();
}

struct UiPanelHost::Impl {
    UiVm vm;
    std::string program_id;
    std::string piece_hash;
    std::string source;
    UiFrameLimits limits;
    bool has_piece = false;
    bool refused = false;
    UiDiagnostic refusal;
    std::uint64_t frames = 0;
};

UiPanelHost::UiPanelHost() : impl_(std::make_unique<Impl>()) {}
UiPanelHost::~UiPanelHost() = default;

void UiPanelHost::set_piece(
    std::string program_id,
    std::string piece_hash,
    std::string source,
    const UiFrameLimits& lim) {
    if (impl_->has_piece && !impl_->refused &&
        impl_->program_id == program_id &&
        impl_->piece_hash == piece_hash &&
        impl_->source == source &&
        limits_equal(impl_->limits, lim)) {
        return;
    }

    impl_->program_id = std::move(program_id);
    impl_->piece_hash = std::move(piece_hash);
    impl_->source = std::move(source);
    impl_->limits = lim;
    impl_->has_piece = true;
    impl_->refused = false;
    impl_->refusal = UiDiagnostic{};
    impl_->frames = 0;
    impl_->vm.load(impl_->source, impl_->limits);
}

void UiPanelHost::set_refused(std::string program_id, UiDiagnostic refusal) {
    impl_->program_id = std::move(program_id);
    impl_->has_piece = false;
    impl_->refused = true;
    impl_->refusal = std::move(refusal);
    if (impl_->refusal.code.empty())
        impl_->refusal.code = caliper_codes::kProgramUiError;
}

UiPanelDrawOutput UiPanelHost::draw(
    ImVec2 content_min,
    ImVec2 content_max,
    const UiFrameInput& input,
    const UiLookColors& look) {
    UiPanelDrawOutput out;
    out.frames = impl_->frames;

    if (impl_->refused) {
        draw_ui_error_card(content_min, content_max, impl_->refusal, look);
        out.error = impl_->refusal;
        out.error_card = true;
        return out;
    }

    if (!impl_->vm.ready()) {
        UiDiagnostic diag = impl_->vm.diagnostic();
        if (diag.ok()) {
            diag.code = caliper_codes::kProgramUiError;
            diag.message = "UI piece is not loaded.";
        }
        draw_ui_error_card(content_min, content_max, diag, look);
        out.error = std::move(diag);
        out.error_card = true;
        out.memory_bytes = impl_->vm.current_memory_bytes();
        return out;
    }

    const ImVec2 size(
        std::max(1.0f, content_max.x - content_min.x),
        std::max(1.0f, content_max.y - content_min.y));

    UiFrameInput frame_input = input;
    if (frame_input.width <= 0.0f)
        frame_input.width = size.x;
    if (frame_input.height <= 0.0f)
        frame_input.height = size.y;

    ImGui::SetCursorScreenPos(content_min);

    const caliper_host::UiCheckpoint cp = caliper_host::UiCheckpoint::store();

    ImGui::PushID(impl_->program_id.c_str());
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));
    ImGui::BeginChild(
        "##ui_piece_body",
        size,
        ImGuiChildFlags_AlwaysUseWindowPadding,
        ImGuiWindowFlags_NoBackground);

    ImGuiUiBackend backend(look, out.widgets);
    UiFrameResult res = impl_->vm.frame(frame_input, backend);

    out.steps_used = res.steps_used;
    out.memory_bytes = res.memory_bytes;
    out.widgets_drawn = res.widgets_drawn;
    out.plot_points_drawn = res.plot_points_drawn;

    if (!res.ok()) {
        cp.recover();
        out.widgets.clear();
        out.error = std::move(res.error);
        out.error_card = true;
        draw_ui_error_card(content_min, content_max, out.error, look);
        return out;
    }

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopID();

    ++impl_->frames;
    out.frames = impl_->frames;
    out.state_writes = std::move(res.state_writes);
    return out;
}

const UiDiagnostic& UiPanelHost::diagnostic() const {
    return impl_->refused ? impl_->refusal : impl_->vm.diagnostic();
}

std::uint64_t UiPanelHost::frames_drawn() const {
    return impl_->frames;
}

}  // namespace caliper_ui
