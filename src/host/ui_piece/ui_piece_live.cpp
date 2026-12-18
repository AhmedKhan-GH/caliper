#include "ui_piece/ui_piece_live.h"

#include "caliper_codes.gen.h"
#include "pages/view_loading.h"
#include "ui/sternbild_fonts.h"
#include "ui/ui_recovery.h"
#include "ui_piece/ui_piece_context.h"
#include "ui_piece/ui_snapshot_filter.h"

#include <algorithm>
#include <cstdio>
#include <set>

namespace caliper_ui {
namespace {

// A future from std::async joins on destruction. Keep canceled jobs until
// they exit. The remaining joins happen at shutdown, after cancellation.
void retire(std::future<void> thread) {
    static std::mutex mutex;
    static std::vector<std::future<void>> closing;
    std::lock_guard lock(mutex);
    closing.erase(std::remove_if(closing.begin(), closing.end(), [](auto& job) {
        return job.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }), closing.end());
    closing.push_back(std::move(thread));
}

std::optional<std::int64_t> cursor_step(const UiFrameInput& input) {
    return input.cursor.live ? std::nullopt : std::optional(input.cursor.step);
}

// Resolve on the display, where the history, prepared bindings and their
// callbacks are valid. Retain immutable leases and copy borrowed CPU data.
void snapshot(UiFrameInput& input) {
    if (input.source_resolver) {
        auto resolve = [&](const std::string& slot) {
            UiRawSource raw;
            if (!input.raw_sources.count(slot) && input.source_resolver(slot, &raw))
                input.raw_sources.emplace(slot, std::move(raw));
        };
        for (const auto& source : input.bound_sources) resolve(source.slot);
        for (const auto& [slot, id] : input.slot_to_source) resolve(slot);
        for (const auto& [slot, resource] : input.resources) resolve(slot);
    }
    input.source_resolver = {};
    input.source_read = {};
    input.plot_overlay_hook = {};
    input.scene_delegate_hook = {};
    for (auto& [slot, raw] : input.raw_sources) {
        // The native live path resolves images through the display service.
        // Stock delegates with direct texture references stay synchronous.
        raw.external_texture = nullptr;
        if (raw.owner) continue;
        if (raw.table_rows) {
            auto rows = std::make_shared<nlohmann::json>(*raw.table_rows);
            raw.table_rows = rows.get();
            raw.owner = std::move(rows);
        } else if (raw.data) {
            auto bytes = std::make_shared<std::vector<std::uint8_t>>(raw.data, raw.data + raw.byte_len);
            raw.data = bytes->data();
            raw.owner = std::move(bytes);
        }
    }
}

void record_output(UiPanelDrawOutput& out, UiFrameResult&& result) {
    out.error = std::move(result.error);
    out.memory_bytes = result.memory_bytes;
    out.peak_memory_bytes = result.peak_memory_bytes;
    out.widgets_drawn = result.widgets_drawn;
    out.plot_points_drawn = result.plot_points_drawn;
    out.canvas_primitives_drawn = result.canvas_primitives_drawn;
    out.scene_views_drawn = result.scene_views_drawn;
    out.anim_settled = result.anim_settled;
    out.frame_ms = result.frame_ms;
    out.slow_frame = result.slow_frame;
    out.guard_usage = std::move(result.guard_usage);
    out.missing_sources = std::move(result.missing_sources);
    out.empty_sources = std::move(result.empty_sources);
    out.nan_sources = std::move(result.nan_sources);
    out.state_writes = std::move(result.state_writes);
    out.pick_write = std::move(result.pick_write);
    out.pick_writes = std::move(result.pick_writes);
    out.hover_pick = std::move(result.hover_pick);
    out.hover_writes = std::move(result.hover_writes);
    out.cursor_writes = std::move(result.cursor_writes);
    out.audio_actions = std::move(result.audio_actions);
    out.commands = std::move(result.commands);
    out.commands_queued = result.commands_queued;
}

} // namespace

struct UiLivePanel::Generation {
    // Release/acquire transitions hand the private contexts to exactly one
    // owner. While Drawing, only a synchronous renderer loan can switch them.
    enum Phase { Loading, Idle, Drawing, Complete, Failed };
    std::atomic<Phase> phase{Loading};
    UiPieceService service;
    PieceContext* context = nullptr;
    UiPlotAppearanceHistory plots;
    UiDiagnostic error;
    UiFrameInput input;
    nlohmann::json display_states = nlohmann::json::object();
    UiPanelDrawOutput output;
    std::set<std::string> state_reads;
    std::set<std::string> param_reads;
    std::set<std::string> key_space_reads;
    std::optional<caliper::LoadStage> scan;
    ImGuiWindow* body = nullptr;
    ImVec2 min, max;
    ImFont* table_font = nullptr;
    UiLookColors look;
    bool has_scene = false;
    bool body_visible = false;
    bool collect = false;
    std::uint64_t heap = 0;

    void run(const std::string& id, const std::string& source, const UiFrameLimits& limits) {
        PieceContext local;
        UiVm vm(service.stop);
        try {
            if (!vm.load(source, limits, id)) {
                error = vm.diagnostic();
                phase = Failed;
                return;
            }
            local.create();
            context = &local;
            heap = vm.current_memory_bytes();
            phase = Idle;
            for (;;) {
                std::unique_lock lock(service.mutex);
                service.wake.wait(lock, [&] { return phase == Drawing || service.stop; });
                if (service.stop && phase != Drawing) break;
                lock.unlock();
                if (collect) vm.collect_garbage_and_recover();
                draw(vm);
                heap = vm.current_memory_bytes();
                if (service.stop) break;
                settle(Complete);
            }
        } catch (const std::exception& e) {
            error = {caliper_codes::kProgramUiError, e.what()};
            settle(Failed);
        }
    }

    // The display can wait for the end of a draw inside a frame.
    void settle(Phase next) {
        {
            std::lock_guard lock(service.mutex);
            phase = next;
        }
        service.wake.notify_all();
    }

    void draw(UiVm& vm) {
        UiPieceContextScope saved;
        context->select();
        caliper_host::UiCheckpoint::SceneScope scene_scope;
        const auto checkpoint = caliper_host::UiCheckpoint::store();
        const auto popups = context->imgui->OpenPopupStack;
        std::set<std::string> reads;
        input.source_read = [&](std::string_view slot) { reads.emplace(slot); };
        UiFrameResult result;
        UiPieceBody content;
        body_visible = false;
        {
            ImGuiUiBackend backend(look, min, max, output.widgets, input.panel_id,
                                   has_scene ? &service : nullptr, &service, true);
            backend.set_plot_appearance_history(plots, body->ID);
            backend.plot3d_store = &context->plots3d;
            backend.set_table_font(table_font ? table_font : ImGui::GetFont());
            backend.body_capture.start(*body);
            result = vm.frame(input, backend);
            if (result.ok() && !service.stop) {
                backend.body_capture.pause();
                content = std::move(backend.body_capture);
                backend.finalize_areas();
                output.area_links = std::move(backend.area_links);
                output.plots3d = std::move(backend.plots3d);
                backend.analyze_text_layout(output.clipped_text, output.overlapping_text);
            } else {
                backend.scene_abort();
                backend.canvas_unwind();
                backend.plot_finish();
                checkpoint.recover();
                context->imgui->OpenPopupStack = popups;
            }
        }
        input.source_read = {};
        for (const auto& slot : reads) {
            if (std::any_of(input.bound_sources.begin(), input.bound_sources.end(),
                            [&](const auto& s) { return s.slot == slot; })) continue;
            caliper::BoundSource source{slot, slot, caliper::SourceState::ready, {}};
            if (auto it = input.resources.find(slot); it != input.resources.end())
                source.step = it->second.step;
            else if (auto raw = input.raw_sources.find(slot); raw != input.raw_sources.end())
                source.step = raw->second.step;
            input.bound_sources.push_back(std::move(source));
        }
        scan = std::move(result.scan);
        state_reads = std::move(result.state_reads);
        param_reads = std::move(result.param_reads);
        key_space_reads = std::move(result.key_space_reads);
        record_output(output, std::move(result));
        if (body->DC.IsSetPos) {
            ImGui::SetCursorScreenPos(min);
            ImGui::Dummy({0, 0});
        }
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopID();
        ImGui::PopClipRect();
        ImGui::End();
        if (output.error.ok() && !service.stop && !scan) {
            ImGui::Render();
            body_visible = content.visible(*ImGui::GetDrawData());
        } else ImGui::EndFrame();
    }
};

UiLivePanel::~UiLivePanel() { cancel(); }

void UiLivePanel::set_provider(UiSceneProvider* provider) {
    if (provider_ && provider_ != provider) {
        const bool was_stopped = stopped;
        clear();
        stopped = was_stopped;
    }
    provider_ = provider;
}

void UiLivePanel::finish_masks(bool commit) {
    if (std::exchange(mask_open_, false)) provider_->finish_key_mask_frame(commit);
}

void UiLivePanel::cancel(std::exception_ptr failure) {
    if (worker_) {
        worker_->service.cancel();
        retire(std::move(thread_));
        worker_.reset();
        // A renderer can fail in abort_viewport itself. Complete the other
        // teardown steps and keep the original error or explicit Stop.
        const auto release = [&](auto action) {
            try {
                action();
            } catch (...) {
                if (!failure) failure = std::current_exception();
            }
        };
        if (mask_open_) {
            release([&] { provider_->abort_viewport(); });
            release([&] { finish_masks(false); });
        }
        if (provider_) release([&] { provider_->retire_piece(); });
    }
    input_.reset();
    shown_.pixels.dismiss_overlays();
    candidate_ = {};
    uploads_ = {};
    bindings_.clear();
    images_.discard_pending();
    images_.begin_frame();
    scan_.clear();
    pending_scan_.reset();
    retry_ = false;
    queued_action_ = drawing_action_ = false;
    control_frame_ = -1;
    linked_frame_ = -1;
    if (failure) {
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception& e) {
            diagnostic = {caliper_codes::kProgramUiError, e.what()};
        } catch (...) {
            diagnostic = {caliper_codes::kProgramUiError, "The piece renderer failed."};
        }
    }
}

void UiLivePanel::clear() {
    cancel();
    stopped = false;
    shown_ = {};
    images_.unpin_all();
    frames_ = 0;
    diagnostic = {};
}

void UiLivePanel::stop() {
    cancel();
    diagnostic = {};
    stopped = true;
}

void UiLivePanel::load(const std::string& id, const std::string& source, const UiFrameLimits& limits, bool restart) {
    if (restart) cancel();
    else clear();
    stopped = false;
    diagnostic = {};
    id_ = id;
    limits_ = limits;
    current_memory_bytes = peak_memory_bytes = 0;
    start_ = UiClock::now();
    start_frame_ = ImGui::GetCurrentContext() ? ImGui::GetFrameCount() : -1;
    worker_ = std::make_shared<Generation>();
    thread_ = std::async(std::launch::async, [worker = worker_, id, source, limits] {
        worker->run(id, source, limits);
    });
}

bool UiLivePanel::busy() const {
    if (!worker_) return false;
    const auto phase = worker_->phase.load();
    return phase == Generation::Loading || phase == Generation::Drawing || candidate_.pixels.valid();
}

std::optional<bool> UiLivePanel::compiled() const {
    if (!worker_ || stopped) return std::nullopt;
    const auto phase = worker_->phase.load();
    if (phase == Generation::Failed) return std::nullopt;
    return phase != Generation::Loading;
}

bool UiLivePanel::ready_to_publish() const {
    return candidate_.pixels.valid() || (worker_ && worker_->phase.load() == Generation::Complete);
}

void UiLivePanel::dispatch(const UiPieceContextScope& parent, const ImGuiViewport& viewport, const ImRect& clip,
                           ImVec2 min, ImVec2 max, const UiLookColors& look, UiFrameInput input, bool retained) {
    auto& job = *worker_;
    auto& context = *job.context;
    auto& piece = *context.imgui;
    context.prepare(parent);
    piece.ErrorCallback = nullptr;
    piece.ErrorCallbackUserData = nullptr;
    if (!context.fonts.prepare(*parent.imgui, piece)) {
        diagnostic = {caliper_codes::kProgramUiError, "The piece could not load the panel fonts."};
        return;
    }
    job.look = look;
    job.look.ui_font = context.fonts.remap(look.ui_font);
    job.look.mono_font = context.fonts.remap(look.mono_font);
    job.table_font = context.fonts.remap(sternbild::fonts().ui);
    job.min = min;
    job.max = max;
    job.output = {};
    job.collect = retry_;
    job.output.retried_after_gc = retry_;
    if (input.width <= 0) input.width = max.x - min.x;
    if (input.height <= 0) input.height = max.y - min.y;
    if (scan_.active() && staged_scan_stale(scan_, make_dispatch_snapshot(input)))
        scan_.clear();
    job.display_states = input.states;
    for (const auto& [key, value] : scan_.writes.items()) input.states[key] = value;
    auto gate = caliper::source_gate(input.bound_sources, cursor_step(input));
    if (gate.step) input.step = gate.step;
    snapshot(input);
    job.input = std::move(input);
    job.has_scene = provider_ != nullptr;
    if (provider_) {
        provider_->begin_panel_frame();
        if (retained) provider_->use_source_snapshot(shown_.scene);
        else provider_->use_source_snapshot(provider_->snapshot_sources(job.input.panel_id));
        const auto used = job.heap + provider_->key_mask_memory();
        provider_->set_source_texture_budget(limits_.max_memory_bytes - std::min<std::uint64_t>(used, limits_.max_memory_bytes));
        mask_open_ = provider_->begin_key_mask_frame();
        if (!mask_open_) {
            diagnostic = {caliper_codes::kProgramUiError, "Cannot preserve GPU masks for this frame."};
            return;
        }
    }
    images_.begin_frame();
    bindings_.clear();
    input_.begin(*parent.imgui, piece);
    dismissal_ = input_.dismissal();
    job.service.prepare(piece, images_.source_texture_bank(), provider_ ? provider_->key_mask_readback_bytes() : 0);
    piece.IO.DisplaySize = viewport.Size;
    if (viewport.FramebufferScale.x > 0 && viewport.FramebufferScale.y > 0)
        piece.IO.DisplayFramebufferScale = viewport.FramebufferScale;
    context.select();
    ImGui::NewFrame();
    // NewFrame can leave the release in ImGui's private trickle queue.
    queued_action_ = false;
    for (const auto& event : piece.InputEventsQueue)
        if (event.Type == ImGuiInputEventType_MouseButton || event.Type == ImGuiInputEventType_Key)
            queued_action_ = true;
    ImGui::SetNextWindowPos(viewport.Pos);
    ImGui::SetNextWindowSize(viewport.Size);
    ImGui::Begin("##ui_piece_surface", nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoBringToFrontOnFocus |
        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoScrollWithMouse |
        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMouseInputs);
    ImGui::PushClipRect(clip.Min, clip.Max, true);
    ImGui::SetCursorScreenPos(min);
    ImGui::PushID(id_.c_str());
    begin_piece_body(ImVec2(max.x - min.x, max.y - min.y), job.input.flush_padding, false);
    job.body = ImGui::GetCurrentWindow();
    input_.prepare_body(piece, *job.body);
    parent.restore();
    start_ = UiClock::now();
    start_frame_ = parent.imgui->FrameCount;
    wait_left_ = std::chrono::duration<double, std::milli>(limits_.quality_frame_ms);
    {
        std::lock_guard lock(job.service.mutex);
        job.phase = Generation::Drawing;
    }
    job.service.wake.notify_one();
}

void UiLivePanel::receive(ImGuiContext& display, UiPanelDrawOutput& out, Placement* placement) {
    drawing_action_ = false;
    auto& job = *worker_;
    auto& result = job.output;
    auto& input = job.input;
    job.phase = Generation::Idle;
    current_memory_bytes = result.memory_bytes;
    peak_memory_bytes = std::max(peak_memory_bytes, result.peak_memory_bytes);
    if (provider_) {
        const auto total = result.memory_bytes + provider_->source_texture_memory(input.panel_id) +
                           provider_->key_mask_memory();
        auto& memory = result.guard_usage["memory_bytes"];
        memory.used = std::max<std::uint64_t>(memory.used, total);
        memory.limit = limits_.max_memory_bytes;
        memory.ratio = memory.limit ? double(memory.used) / double(memory.limit) : 0;
        if (result.error.ok() && (total > limits_.max_memory_bytes || provider_->source_texture_guard_exceeded()))
            result.error = {caliper_codes::kProgramUiOverMemory,
                            "Source textures and GPU masks exceed the cache or UI memory guard."};
        auto sources = provider_->frame_sources();
        input.bound_sources.insert(input.bound_sources.end(), sources.begin(), sources.end());
    }
    auto reject = [&] {
        finish_masks(false);
        images_.end_frame(true, false);
        input_.finish(display, *job.context->imgui, false);
    };
    if (!result.error.ok()) {
        reject();
        if (!retry_ && is_ui_runaway_guard_code(result.error.code)) {
            retry_ = true;
            if (placement && input.props.contains("stroke") && input.props.at("stroke").contains("square")) {
                input_.cancel_actions();
                queued_action_ = false;
            }
            out.error = result.error;
        } else {
            diagnostic = result.error;
        }
        return;
    }
    // An input edge belongs to the successful invocation, even when its
    // image cannot be used. Remove it before checking the replay.
    if (placement && placement->intake) placement->intake(input, result);
    result.source_gate = caliper::source_gate(input.bound_sources, cursor_step(input));
    if (!result.missing_sources.empty()) {
        result.source_gate.total += result.missing_sources.size();
        result.source_gate.missing = result.missing_sources.front();
        result.source_gate.fault = result.source_gate.unavailable = true;
    }
    if (!result.source_gate.complete()) {
        reject();
        out.source_gate = result.source_gate;
        return;
    }
    if (job.scan) {
        reject();
        pending_scan_ = PendingScan{
            *job.scan,
            std::move(input),
            std::move(job.display_states),
            std::move(result.state_writes),
            std::move(result.commands),
            std::move(job.state_reads),
            std::move(job.param_reads),
            std::move(job.key_space_reads),
        };
        return;
    }
    const bool new_source = result.source_gate.total &&
        (!shown_.sources || shown_.sources->source_revision != input.source_revision ||
         shown_.output.shown_step != result.source_gate.step);
    UiPieceReplay pixels;
    {
        UiPieceContextScope parent;
        job.context->select();
        for (auto* list : ImGui::GetDrawData()->CmdLists)
            for (auto& command : list->CmdBuffer) {
                auto it = bindings_.find(command.TexRef._TexData);
                if (it != bindings_.end()) command.TexRef = it->second->GetTexRef();
            }
        pixels.capture(job.body, job.min, &display);
    }
    if (!pixels.valid() || ((placement || new_source) && (!job.body_visible || !pixels.cacheable()))) {
        reject();
        out.partial_frame = true;
        out.source_gate.unavailable = out.source_gate.fault = true;
        out.source_gate.missing = "View Frame Cache Unavailable";
        return;
    }

    result.recovered_after_gc = retry_;
    result.shown_step = result.source_gate.step;
    if (placement && input.can_evaluate && !input.viewer_only && input.props.contains("stroke") &&
        input.props.at("stroke").contains("square")) {
        for (const auto& widget : result.widgets) {
            if (widget.kind != "canvas" || widget.label != "digit_pad") continue;
            const auto& r = widget.rect;
            ImRect rect(r[0], r[1], r[0] + r[2], r[1] + r[3]);
            rect.ClipWith(job.body->InnerClipRect);
            rect.Translate({-job.min.x, -job.min.y});
            candidate_.pen = {rect.Min, rect.Max};
            break;
        }
    }
    candidate_.pixels = std::move(pixels);
    candidate_.output = std::move(result);
    candidate_.sources = std::make_shared<UiFrameInput>(std::move(input));
    candidate_.display_states = std::move(job.display_states);
    candidate_.state_reads = std::move(job.state_reads);
    candidate_.param_reads = std::move(job.param_reads);
    candidate_.key_space_reads = std::move(job.key_space_reads);
    candidate_.mutated_mask_spaces = provider_ ? provider_->mutated_key_mask_spaces() : std::set<std::string>{};
    candidate_.dismissal = dismissal_;
    if (provider_) {
        candidate_.scene = provider_->snapshot_sources(candidate_.sources->panel_id);
        uploads_ = provider_->end_panel_frame();
    }
    images_.end_frame(true, true);
}

bool UiLivePanel::pressed() {
    const auto& io = ImGui::GetIO();
    if (control_frame_ < 0 || ImGui::GetFrameCount() != control_frame_ + 1 ||
        !io.MouseClicked[ImGuiMouseButton_Left] || !button_.Contains(io.MousePos)) return false;
    // A display popup owns its part of the button. A replayed piece popup
    // has no window in this context and stays below the control.
    const auto* hovered = ImGui::GetCurrentContext()->HoveredWindow;
    if (hovered && (hovered->RootWindow->Flags & ImGuiWindowFlags_Popup)) return false;
    UiPieceInput::claim_control(*ImGui::GetCurrentContext());
    return true;
}

void UiLivePanel::control(ImVec2 min, ImVec2 max, const UiLookColors& look, UiPanelDrawOutput& out) {
    auto* list = UiPieceReplay::control_draw_list();
    const char* action = stopped ? "Restart" : "Stop";
    char status[80];
    if (stopped) std::snprintf(status, sizeof(status), "Stopped");
    else std::snprintf(status, sizeof(status), "Held  %.0f ms", out.elapsed_ms);
    const auto& style = ImGui::GetStyle();
    const float pad = style.FramePadding.x;
    const float height = ImGui::GetFrameHeight();
    const float width = ImGui::CalcTextSize(action).x + 2 * pad;
    const float left = std::max(min.x, max.x - width - pad);
    const float top = min.y + std::max(0.f, (std::min(max.y - min.y, height + 2 * pad) - height) / 2);
    button_ = ImRect(left, top, std::min(max.x, left + width), top + height);
    control_frame_ = ImGui::GetFrameCount();
    const ImU32 plate = look.plate ? look.plate : ImGui::GetColorU32(ImGuiCol_FrameBg);
    const ImU32 ink = look.text ? look.text : ImGui::GetColorU32(ImGuiCol_Text);
    const ImU32 accent = look.accent ? look.accent : ImGui::GetColorU32(ImGuiCol_ButtonActive);
    const float label = left - 2 * pad - ImGui::CalcTextSize(status).x;
    list->AddRectFilled({std::max(min.x, label - pad), top}, button_.Max, plate | IM_COL32_A_MASK);
    if (label >= min.x) list->AddText({label, top + style.FramePadding.y}, ink, status);
    list->AddRectFilled(button_.Min, button_.Max, accent, style.FrameRounding);
    list->AddText({left + pad, top + style.FramePadding.y}, look.deep ? look.deep : IM_COL32_BLACK, action);
    out.widgets.push_back({"button", action, {left, top, button_.GetWidth(), height}});
}

void UiLivePanel::discard() {
    finish_masks(false);
    candidate_ = {};
    uploads_ = {};
    images_.discard_pending();
    scan_.clear();
    pending_scan_.reset();
}

UiPiecePopup UiLivePanel::project(const UiPieceReplay& pixels, ImVec2 min, const ImRect& surface, bool publish) {
    std::vector<UiPieceOverlay> overlays;
    auto popup = pixels.recorded_popup(min, surface, overlays);
    std::vector<UiPieceInput::HitRect> hits;
    for (const auto& overlay : overlays) hits.push_back({overlay.rect.Min, overlay.rect.Max});
    if (publish) input_.accept_hits(hits, popup);
    else input_.update_popup_hits(hits, popup);
    return popup;
}

void UiLivePanel::promote(ImVec2 min, const ImRect& surface, const UiFrameInput& now, UiPanelDrawOutput& out) {
    const auto& source = *candidate_.sources;
    uploads_ = {};
    images_.promote_pending();
    // Keep display edits made after dispatch. Compare against pre-overlay
    // display states and keep staged scan writes separate from final-frame writes.
    const auto filter = filter_published_outputs(
        make_dispatch_snapshot(source, candidate_.display_states),
        make_dispatch_snapshot(now),
        candidate_.state_reads,
        candidate_.param_reads,
        candidate_.key_space_reads,
        scan_.active() ? &scan_ : nullptr,
        candidate_.output.state_writes,
        candidate_.output.pick_writes,
        candidate_.output.pick_write,
        candidate_.output.cursor_writes,
        candidate_.output.commands,
        candidate_.output.commands_queued,
        candidate_.mutated_mask_spaces);
    const bool commit_masks = !(filter.dropped_effects || filter.dropped_picks || filter.key_space_conflict);
    finish_masks(commit_masks);
    if (provider_) {
        if (!commit_masks) provider_->skip_key_mask_merge({""});
        if (!filter.skipped_mask_spaces.empty())
            provider_->skip_key_mask_merge(filter.skipped_mask_spaces);
    }
    shown_ = std::move(candidate_);
    candidate_ = {};
    std::vector<UiPieceOverlay> overlays;
    if (shown_.pixels.recorded_popup(min, surface, overlays) == UiPiecePopup::Clipped)
        input_.discard_hits();
    if (shown_.dismissal != input_.dismissal()) shown_.pixels.dismiss_overlays();
    out = std::move(shown_.output);
    shown_.output.widgets = out.widgets;
    shown_.output.shown_step = out.shown_step;
    out.published = true;
    ++frames_;
    retry_ = false;
    scan_.clear();
    for (const auto& text : worker_->service.copies) ImGui::SetClipboardText(text.c_str());
    out.frames = frames_;
}

static bool linked_selection_key(const std::string& key) {
    return key == "selected_layer" || key == "selected_channel";
}

bool UiLivePanel::Placement::active() const {
    return panel && !panel->stopped && panel->diagnostic.ok() && anchor.visible();
}

bool UiLivePanel::Placement::pending() const {
    return panel && (panel->drawing_action_ || panel->queued_action_ || panel->input_.pending_action());
}

bool UiLivePanel::Placement::ready(std::uint64_t revision) const {
    return active() && uploaded && panel->candidate_.sources &&
           panel->candidate_.sources->source_revision == revision && panel->candidate_.pixels.fits(anchor);
}

void UiLivePanel::Placement::discard() {
    if (panel && panel->candidate_.sources) panel->discard();
    uploaded = false;
}

const UiFrameInput* UiLivePanel::Placement::stage(std::uint64_t revision) {
    if (!active()) return nullptr;
    publish = ready(revision);
    if (publish) {
        if (panel->candidate_.dismissal != panel->input_.dismissal())
            panel->candidate_.pixels.dismiss_overlays();
        panel->candidate_.pixels.install(anchor);
    } else {
        if (revision != current || fallback == Fallback::none || !panel->shown_.pixels.fits(anchor)) return nullptr;
        panel->shown_.pixels.install(anchor);
        mark_previous = fallback == Fallback::previous;
    }
    placed = true;
    return publish ? nullptr : panel->shown_.sources.get();
}

void UiLivePanel::Placement::commit(UiPanelDrawOutput& out, const UiFrameInput& now) {
    if (!panel) return;
    if (!placed) {
        panel->input_.discard_hits();
        out.kept_last_good_frame = false;
        out.loading = !out.empty_state;
        if (!out.running) out.widgets.clear();
        out.shown_step.reset();
        return;
    }
    // A cursor miss keeps the current controls. Only a returning panel
    // must wait for a fresh body before it can accept input again.
    const bool rejoining = !publish && fallback == Fallback::previous;
    if (!rejoining) panel->linked_frame_ = ImGui::GetFrameCount();
    if (publish) {
        panel->promote(anchor.origin, anchor.surface, now, out);
        if (frame_count) *frame_count = out.frames;
    }
    // A new draw can publish pixels that still belong to the previous evaluation.
    if (mark_previous) {
        if (!publish) {
            out.kept_last_good_frame = true;
            out.shown_step = panel->shown_.output.shown_step;
        }
        out.held_mark = true;
        out.held_stage = {caliper::LoadStageId::frame, "Previous"};
    }
    if (mark_previous && !held_mark_in_chrome) {
        const auto* label = out.held_stage.label.c_str();
        const auto pad = ImGui::GetStyle().FramePadding;
        const auto size = ImGui::CalcTextSize(label);
        const auto& clip = anchor.clip;
        const ImVec2 pos(std::max(clip.Min.x, clip.Max.x - size.x - 2 * pad.x),
                         std::max(clip.Min.y, clip.Max.y - size.y - 2 * pad.y));
        auto* list = anchor.window->DrawList;
        list->PushClipRect(clip.Min, clip.Max, true);
        list->AddRectFilled(pos, clip.Max, ImGui::GetColorU32(ImGuiCol_FrameBg) | IM_COL32_A_MASK);
        list->AddText({pos.x + pad.x, pos.y + pad.y}, ImGui::GetColorU32(ImGuiCol_Text), label);
        list->PopClipRect();
    }
    if (rejoining) return;
    const auto& shown = panel->shown_;
    out.kept_last_good_frame = !out.published;
    panel->project(shown.pixels, anchor.origin, anchor.surface, true);
    panel->input_.accept_pen(shown.pen);
    if (out.published)
        panel->input_.finish(*ImGui::GetCurrentContext(), *panel->worker_->context->imgui,
                             shown.dismissal == panel->input_.dismissal(), anchor.window);
}

bool UiLivePanel::kick(ImVec2 min, ImVec2 max, const UiFrameInput& input, const UiLookColors& look) {
    if (stopped || !diagnostic.ok() || !worker_ || candidate_.pixels.valid()) return false;
    if (worker_->phase.load() != Generation::Idle) return false;
    if (linked_frame_ >= 0 && (queued_action_ || input_.pending_action())) return false;
    UiPieceContextScope parent;
    auto& display = *parent.imgui;
    ImGuiWindow* host_window = display.CurrentWindow;
    if (!host_window || host_window->Hidden || host_window->SkipItems || host_window->Collapsed ||
        display.Style.Alpha <= 0.0f || display.IO.AppFocusLost) {
        return false;
    }
    const ImVec2 pos = ImTrunc(min);
    const ImVec2 size = ImTrunc(ImVec2(std::max(1.f, max.x - min.x), std::max(1.f, max.y - min.y)));
    ImRect clip(pos, ImVec2(pos.x + size.x, pos.y + size.y));
    clip.ClipWith(host_window->ClipRect);
    if (clip.GetWidth() <= 0 || clip.GetHeight() <= 0) return false;
    // Defer to draw() whenever input routing, focus, navigation, popups, or geometry
    // require observe() to run before begin().
    if (!input_.can_kick(display, min, clip.Min, clip.Max)) return false;
    UiPieceRenderOwner owner(&display);
    const auto& viewport = *ImGui::GetWindowViewport();
    const ImRect surface(viewport.Pos, ImVec2(viewport.Pos.x + viewport.Size.x, viewport.Pos.y + viewport.Size.y));
    images_.prepare(&display);
    if (shown_.pixels.valid() && !shown_.pixels.belongs_to(&display)) shown_ = {};
    if (shown_.pixels.valid()) {
        std::vector<UiPieceOverlay> overlays;
        if (shown_.pixels.recorded_popup(min, surface, overlays) != UiPiecePopup::None) return false;
    }
    auto bindings = input.bound_sources;
    bool external = false;
    if (provider_) {
        auto panel = provider_->panel_sources(input.panel_id);
        if (shown_.scene) {
            auto prior = provider_->current_sources(shown_.scene);
            panel.insert(panel.end(), prior.begin(), prior.end());
        }
        external = !panel.empty();
        bindings.insert(bindings.end(), panel.begin(), panel.end());
    }
    const auto gate = caliper::source_gate(bindings, cursor_step(input));
    if (gate.unavailable) return false;
    const bool retained = !gate.complete();
    if (retained && !(shown_.sources && (!external || shown_.scene))) return false;
    auto next = input;
    next.bound_sources = std::move(bindings);
    if (retained) {
        const auto& prior = *shown_.sources;
        next.bound_sources = prior.bound_sources;
        next.series = prior.series;
        next.tensors = prior.tensors;
        next.tables = prior.tables;
        next.resources = prior.resources;
        next.raw_sources = prior.raw_sources;
        next.source_resolver = {};
        next.step = prior.step;
        next.source_revision = prior.source_revision;
    }
    dispatch(parent, viewport, clip, min, max, look, std::move(next), retained);
    return worker_ && worker_->phase.load() != Generation::Idle;
}

UiPanelDrawOutput UiLivePanel::draw(ImVec2 min, ImVec2 max, const UiFrameInput& input, const UiLookColors& look,
                                    UiLiveFrameBudget* display_budget, Placement* placement) {
    UiPanelDrawOutput out;
    UiPieceContextScope parent;
    auto& display = *parent.imgui;
    UiPieceRenderOwner owner(&display);
    const auto& viewport = *ImGui::GetWindowViewport();
    const ImRect surface(viewport.Pos, ImVec2(viewport.Pos.x + viewport.Size.x, viewport.Pos.y + viewport.Size.y));
    ImGui::SetCursorScreenPos(min);
    ImGui::PushID(id_.c_str());
    begin_piece_body({std::max(1.f, max.x - min.x), std::max(1.f, max.y - min.y)}, input.flush_padding, true);
    ImGuiWindow* anchor = ImGui::GetCurrentWindow();
    const ImRect clip = anchor->OuterRectClipped;
    const bool hidden = anchor->Hidden || clip.GetWidth() <= 0 || clip.GetHeight() <= 0;
    images_.prepare(&display);
    if ((shown_.pixels.valid() && !shown_.pixels.belongs_to(&display)) ||
        (placement && shown_.sources && shown_.sources->run != input.run)) shown_ = {};

    // A fresh VM or a panel that missed the group vote cannot take input
    // against its old body, even if the selection itself did not change.
    const bool rejoining = placement && shown_.sources &&
        (linked_frame_ != display.FrameCount - 1 || shown_.sources->source_revision != placement->current);
    // Every display frame goes through the same route, including first load,
    // missing sources, renderer requests and promotion of a previous upload.
    if (!stopped && diagnostic.ok()) {
        input_.observe(display, *anchor, min);
        const bool clipped = rejoining || project(shown_.pixels, min, surface, false) == UiPiecePopup::Clipped;
        input_.collect_live(display, hidden || clipped);
        if (rejoining) queued_action_ = false;
        if (shown_.dismissal != input_.dismissal()) shown_.pixels.dismiss_overlays();
    }
    auto bindings = input.bound_sources;
    bool external = false;
    if (provider_ && !stopped) {
        auto panel = provider_->panel_sources(input.panel_id);
        if (shown_.scene) {
            auto prior = provider_->current_sources(shown_.scene);
            panel.insert(panel.end(), prior.begin(), prior.end());
        }
        external = !panel.empty();
        bindings.insert(bindings.end(), panel.begin(), panel.end());
    }
    out.source_gate = caliper::source_gate(bindings, cursor_step(input));
    const auto generation = worker_;
    const auto action_waits = [&] { return queued_action_ || input_.pending_action(); };
    if (placement && candidate_.sources &&
        (action_waits() || candidate_.sources->source_revision != input.source_revision)) {
        // A routed click belongs to the visible pair. Its write still needs
        // ordinary promotion, even if its own upload takes another frame.
        const auto& writes = candidate_.output.state_writes;
        if (candidate_.sources->source_revision != placement->current ||
            std::none_of(writes.begin(), writes.end(), [](const auto& w) { return linked_selection_key(w.id); }))
            discard();
    }
    // A submission uses the latest display snapshot. The caller applied the
    // effects of the previous draw before this frame.
    const auto submit = [&](bool keep_bindings) {
        const bool retained = !out.source_gate.complete();
        if (retained && (rejoining || !shown_.sources || (external && !shown_.scene))) return;
        auto next = input;
        if (keep_bindings) next.bound_sources = bindings;
        else next.bound_sources = std::move(bindings);
        if (retained) {
            const auto& prior = *shown_.sources;
            next.bound_sources = prior.bound_sources;
            next.series = prior.series;
            next.tensors = prior.tensors;
            next.tables = prior.tables;
            next.resources = prior.resources;
            next.raw_sources = prior.raw_sources;
            next.source_resolver = {};
            next.step = prior.step;
            next.source_revision = prior.source_revision;
        }
        if (placement) {
            drawing_action_ = action_waits();
            if ((drawing_action_ || placement->draw_previous) && placement->controls) {
                const auto* shown = shown_.sources.get();
                placement->controls(next, shown && shown->source_revision == placement->current ? shown : nullptr);
            }
        }
        dispatch(parent, viewport, clip, min, max, look, std::move(next), retained);
    };
    if (generation) {
        // An idle piece draws for this display frame. A draw that ends
        // within the wait below publishes in the same frame.
        auto phase = generation->phase.load();
        if (!hidden && diagnostic.ok() && phase == Generation::Idle && !candidate_.pixels.valid() &&
            !out.source_gate.unavailable) {
            submit(true);
            if (generation->phase != Generation::Idle) phase = Generation::Drawing;
        }
        if (phase == Generation::Drawing) {
            UiPieceService::Renderer renderer{provider_, images_, display, bindings_};
            // A draw posts one renderer request for each scene or texture
            // call. Serve them in this frame while the draw runs, and take a
            // finished draw in the same frame. The display time for one draw,
            // serving and waiting together, stays within the frame quality
            // budget of the piece. After that a slower draw gets one request
            // per frame and the display holds the last frame. A hidden panel
            // and a budget below one clock tick get no wait.
            using Wait = std::chrono::steady_clock;
            struct DisplayFrameWait {
                int frame = -1;
                double spent_ms = 0.0;

                static void new_frame(ImGuiContext* context, ImGuiContextHook* hook) {
                    auto* wait = static_cast<DisplayFrameWait*>(hook->UserData);
                    wait->frame = context->FrameCount;
                    wait->spent_ms = 0.0;
                }

                static void shutdown(ImGuiContext*, ImGuiContextHook* hook) {
                    delete static_cast<DisplayFrameWait*>(hook->UserData);
                }

                static DisplayFrameWait& get(ImGuiContext& context) {
                    for (const auto& hook : context.Hooks) {
                        if (hook.Type == ImGuiContextHookType_NewFramePost && hook.Callback == new_frame) {
                            auto& wait = *static_cast<DisplayFrameWait*>(hook.UserData);
                            if (wait.frame != context.FrameCount) {
                                wait.frame = context.FrameCount;
                                wait.spent_ms = 0.0;
                            }
                            return wait;
                        }
                    }
                    auto* wait = new DisplayFrameWait{context.FrameCount, 0.0};
                    ImGuiContextHook hook;
                    hook.UserData = wait;
                    hook.Type = ImGuiContextHookType_NewFramePost;
                    hook.Callback = new_frame;
                    ImGui::AddContextHook(&context, &hook);
                    hook.Type = ImGuiContextHookType_Shutdown;
                    hook.Callback = shutdown;
                    ImGui::AddContextHook(&context, &hook);
                    return *wait;
                }
            };
            auto& ctx_wait = DisplayFrameWait::get(display);
            const double context_left_ms = std::max(0.0, limits_.quality_frame_ms - ctx_wait.spent_ms);
            const double shared_left_ms = display_budget
                ? std::min(std::max(0.0, display_budget->remaining_ms), context_left_ms)
                : context_left_ms;
            const double panel_left_ms = std::max(0.0, wait_left_.count());
            const double allowed_ms = hidden ? 0.0 : std::min(panel_left_ms, shared_left_ms);
            const auto budget = std::chrono::duration_cast<Wait::duration>(
                std::chrono::duration<double, std::milli>(allowed_ms));
            UiLiveWaitClock* const wait_clock = UiLiveWaitClock::current();
            const auto wait_now = [&] {
                return wait_clock && wait_clock->now ? wait_clock->now() : Wait::now();
            };
            const auto entered = wait_now();
            bool waited = false;
            for (;;) {
                if (auto failure = generation->service.poll(renderer)) {
                    if (generation == worker_) cancel(failure);
                    break;
                }
                const auto spent = wait_now() - entered;
                if (generation != worker_ || budget <= budget.zero() || spent >= budget) break;
                const auto remaining = budget - spent;
                if (wait_clock && wait_clock->on_await && !wait_clock->on_await(remaining)) break;
                const auto deadline = wait_clock ? (Wait::now() + wait_clock->await_grace) : (entered + budget);
                const bool more = generation->service.await_request(
                    deadline, [&] { return generation->phase != Generation::Drawing; });
                waited = true;
                if (!more) break;
            }
            const auto elapsed = std::max(Wait::duration::zero(), wait_now() - entered);
            const auto elapsed_ms = std::chrono::duration<double, std::milli>(elapsed);
            if (elapsed_ms.count() > 0.0) {
                wait_left_ = std::max(std::chrono::duration<double, std::milli>::zero(), wait_left_ - elapsed_ms);
                ctx_wait.spent_ms += elapsed_ms.count();
                if (display_budget)
                    display_budget->remaining_ms = std::max(0.0, display_budget->remaining_ms - elapsed_ms.count());
            }
            if (waited && generation == worker_) phase = generation->phase.load();
        }
        if (phase == Generation::Failed) diagnostic = generation->error;
        if (phase == Generation::Complete) receive(display, out, placement);
    }
    if (candidate_.pixels.valid()) {
        const auto& source = *candidate_.sources;
        // A click on the visible pair can change the selection after this
        // panel drew the next pair. Check its pixels before the group vote.
        const bool stale_selection = placement && source.source_revision != placement->current &&
            std::any_of(candidate_.state_reads.begin(), candidate_.state_reads.end(), [&](const auto& key) {
                return linked_selection_key(key) && state_key_changed(source.states, input.states, key);
            });
        const bool stale = !candidate_.pixels.belongs_to(&display) || out.source_gate.unavailable ||
            cursor_step(input) != cursor_step(source) || input.run != source.run ||
            (placement ? (stale_selection || source.width != max.x - min.x || source.height != max.y - min.y ||
                          (source.source_revision != input.source_revision &&
                           source.source_revision != placement->current)) :
             (!input.cursor.live && out.source_gate.complete() && out.source_gate.step != candidate_.output.shown_step));
        const bool renderer = display.IO.BackendFlags & ImGuiBackendFlags_RendererHasTextures;
        if (stale) {
            discard();
        } else if (!hidden && (!uploads_ || uploads_()) && images_.uploads_ready() &&
                   (!renderer || candidate_.pixels.uploads_ready())) {
            if (placement) placement->uploaded = true;
            else promote(min, surface, input, out);
        }
    }
    if (pending_scan_) {
        auto scan = std::move(*pending_scan_);
        pending_scan_.reset();
        out.held_stage = scan.stage;
        out.held_mark = true;
        const auto stage_snapshot = make_dispatch_snapshot(scan.source, scan.display_states);
        if (scan_stage_stale(
                stage_snapshot,
                make_dispatch_snapshot(input),
                scan_.active() ? &scan_ : nullptr,
                scan.state_reads,
                scan.param_reads,
                scan.key_space_reads,
                scan.state_writes)) {
            scan_.clear();
        } else {
            scan_.record_stage(stage_snapshot, scan.state_reads, scan.param_reads,
                               scan.key_space_reads, scan.state_writes);
            for (auto& command : scan.commands)
                if (command.name == "run.eval") out.commands.push_back(std::move(command));
            out.commands_queued = out.commands.size();
        }
    }
    if (!diagnostic.ok()) {
        out.error = diagnostic;
        out.error_card = true;
        input_.release();
    } else if (!out.published) {
        out.widgets = shown_.output.widgets;
        out.shown_step = shown_.output.shown_step;
        out.loading = !stopped && (!shown_.pixels.valid() || !out.source_gate.complete() || out.held_mark);
        out.empty_state = !stopped && out.source_gate.unavailable;
        out.stopped = stopped;
        out.running = busy() && display.FrameCount > start_frame_;
        if (out.running) out.elapsed_ms = std::chrono::duration<double, std::milli>(UiClock::now() - start_).count();
    }
    out.frames = frames_;
    if (placement && !hidden && !out.error_card && !stopped) {
        placement->panel = this;
        placement->held_mark_in_chrome = input.held_mark_in_chrome;
        placement->anchor = UiPieceReplay::reserve(anchor, min, clip, surface);
        if (shown_.sources && shown_.pixels.fits(placement->anchor)) {
            placement->fallback = rejoining ? Placement::Fallback::previous : Placement::Fallback::current;
            out.kept_last_good_frame = true;
            out.empty_state = out.loading = false;
            if (rejoining) out.widgets.clear();
        }
        if (placement->uploaded) out.loading = out.running = false;
    } else if (!hidden && !out.error_card && shown_.pixels.valid()) {
        if (shown_.pixels.replay(anchor, min, clip, surface)) {
            out.kept_last_good_frame = !out.published;
            if (!stopped) {
                project(shown_.pixels, min, surface, true);
                if (out.published)
                    input_.finish(display, *generation->context->imgui, shown_.dismissal == input_.dismissal());
            }
        } else {
            input_.release();
        }
    }
    if (out.published && !shown_.pixels.retainable()) shown_.pixels.clear();
    if (out.slow_frame) draw_ui_slow_frame_mark(min, max, out.frame_ms, look, anchor->DrawList);

    // A draw that was refused or became stale in this frame leaves the piece
    // idle. Do not post a second draw before the caller applies the effects
    // of a published one.
    if (!placement && !hidden && !out.published && !out.error_card && generation && generation == worker_ &&
        generation->phase == Generation::Idle && !candidate_.pixels.valid() && !out.source_gate.unavailable)
        submit(false);
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopID();
    if (out.error_card) draw_ui_error_card(min, max, out.error, look);
    else if (out.loading && !out.empty_state) {
        const caliper::LoadStage stage{caliper::LoadStageId::frame, "Waiting for the first frame"};
        if (out.kept_last_good_frame && !out.held_mark)
            caliper_host::ViewLoading::observe(out.source_gate, true);
        else draw_ui_loading_state(min, max, out.source_gate, look, out.held_mark ? &out.held_stage : &stage,
                                   out.kept_last_good_frame);
    } else if (out.empty_state) draw_ui_loading_state(min, max, out.source_gate, look);
    if (!hidden && (out.running || out.stopped)) {
        // Blueprint panels put the title at the top of the parent child.
        // A hidden strip or a clipped title falls back to the visible body.
        const auto& panel = *ImGui::GetCurrentWindow();
        auto bounds = clip;
        if (input.held_mark_in_chrome && min.y - panel.Pos.y >= ImGui::GetFrameHeight()) {
            ImRect strip(panel.Pos, ImVec2(panel.Pos.x + panel.Size.x, min.y));
            strip.ClipWith(panel.OuterRectClipped);
            if (strip.GetHeight() >= ImGui::GetFrameHeight()) bounds = strip;
        }
        control(bounds.Min, bounds.Max, look, out);
        out.held_mark |= out.running;
    } else control_frame_ = -1;
    return out;
}

} // namespace caliper_ui
