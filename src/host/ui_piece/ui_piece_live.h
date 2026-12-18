#pragma once

#include "ui_piece/ui_clock.h"
#include "ui_piece/ui_piece_input.h"
#include "ui_piece/ui_piece_replay.h"
#include "ui_piece/ui_piece_service.h"
#include "ui_piece/ui_snapshot_filter.h"

#include <future>
#include <optional>

namespace caliper_ui {

// All members except the generation belong to the display thread.
class UiLivePanel {
public:
    explicit UiLivePanel(UiPieceInput& router) : input_(router) {}
    ~UiLivePanel();
    void set_provider(UiSceneProvider* provider);
    void load(const std::string& id, const std::string& source, const UiFrameLimits& limits, bool restart = false);
    void stop();
    void clear();
    bool pressed();
    bool busy() const;
    std::optional<bool> compiled() const;
    // A placement lives only across the current display pass. The worker
    // receives a snapshot, never a reference to this decision or its callbacks.
    struct Placement {
        std::uint64_t current = 0;
        std::function<void(UiFrameInput&, const UiFrameInput*)> controls;
        std::function<void(const UiFrameInput&, UiPanelDrawOutput&)> intake;
        bool draw_previous = false;
        bool mark_previous = false;
        bool publishing() const { return publish; }
        bool pending() const;
        bool active() const;
        bool ready(std::uint64_t revision) const;
        // Return the retained input only when the old body occupies this anchor.
        const UiFrameInput* stage(std::uint64_t revision);
        void commit(UiPanelDrawOutput& out, const UiFrameInput& now);
        void discard();

    private:
        friend class UiLivePanel;
        UiLivePanel* panel = nullptr;
        std::uint64_t* frame_count = nullptr;
        UiPieceReplay::Anchor anchor;
        enum class Fallback { none, current, previous };
        Fallback fallback = Fallback::none;
        bool uploaded = false;
        bool held_mark_in_chrome = false;
        bool publish = false;
        bool placed = false;
    };

    static void cancel_actions(UiPanelHost& host);
    // Borrow the displayed input only for a frame that installed this replay.
    static const UiFrameInput* linked_frame(const UiPanelHost& host, int frame);
    static UiPanelDrawOutput draw_linked(UiPanelHost& host, ImVec2 min, ImVec2 max, const UiFrameInput& input,
                                         const UiLookColors& look, Placement& placement,
                                         UiLiveFrameBudget* display_budget = nullptr);
    bool ready_to_publish() const;
    bool kick(ImVec2 min, ImVec2 max, const UiFrameInput& input, const UiLookColors& look);
    UiPanelDrawOutput draw(ImVec2 min, ImVec2 max, const UiFrameInput& input, const UiLookColors& look,
                           UiLiveFrameBudget* display_budget = nullptr, Placement* placement = nullptr);

    UiDiagnostic diagnostic;
    std::size_t current_memory_bytes = 0;
    std::size_t peak_memory_bytes = 0;
    bool stopped = false;

private:
    struct Generation;
    struct Frame {
        UiPieceReplay pixels;
        UiPieceInput::HitRect pen{};
        UiPanelDrawOutput output;
        std::shared_ptr<UiFrameInput> sources;
        nlohmann::json display_states = nlohmann::json::object();
        std::shared_ptr<const UiSceneProvider::SourceSnapshot> scene;
        std::set<std::string> state_reads;
        std::set<std::string> param_reads;
        std::set<std::string> key_space_reads;
        std::set<std::string> mutated_mask_spaces;
        std::uint64_t dismissal = 0;
    };
    struct PendingScan {
        caliper::LoadStage stage{caliper::LoadStageId::scan, {}};
        UiFrameInput source;
        nlohmann::json display_states = nlohmann::json::object();
        std::vector<UiStateWrite> state_writes;
        std::vector<UiCommandCall> commands;
        std::set<std::string> state_reads;
        std::set<std::string> param_reads;
        std::set<std::string> key_space_reads;
    };

    void cancel(std::exception_ptr failure = {});
    void finish_masks(bool commit);
    void dispatch(const UiPieceContextScope& parent, const ImGuiViewport& viewport, const ImRect& body_clip,
                  ImVec2 min, ImVec2 max, const UiLookColors& look, UiFrameInput input, bool retained);
    void receive(ImGuiContext& display, UiPanelDrawOutput& out, Placement* placement);
    void discard();
    void promote(ImVec2 min, const ImRect& surface, const UiFrameInput& now, UiPanelDrawOutput& out);
    UiPiecePopup project(const UiPieceReplay& pixels, ImVec2 min, const ImRect& surface, bool publish);
    void control(ImVec2 min, ImVec2 max, const UiLookColors& look, UiPanelDrawOutput& out);

    UiPieceInput& input_;
    UiSceneProvider* provider_ = nullptr;
    std::shared_ptr<Generation> worker_;
    std::future<void> thread_;
    UiImageTexturePool images_;
    std::map<ImTextureData*, ImTextureData*> bindings_;
    std::string id_;
    UiFrameLimits limits_;
    UiClock::Clock::time_point start_;
    ImRect button_;
    int control_frame_ = -1;
    int linked_frame_ = -1;
    int start_frame_ = -1;
    std::chrono::duration<double, std::milli> wait_left_{};
    std::uint64_t frames_ = 0;
    std::uint64_t dismissal_ = 0;
    Frame shown_;
    Frame candidate_;
    std::function<bool()> uploads_;
    bool mask_open_ = false;
    bool retry_ = false;
    bool queued_action_ = false;
    bool drawing_action_ = false;
    UiStagedScan scan_;
    std::optional<PendingScan> pending_scan_;
};

} // namespace caliper_ui
