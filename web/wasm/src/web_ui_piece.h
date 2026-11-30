// web_ui_piece.h: controller for one Luau UI piece hosted inside a WebAssembly
// blueprint panel (feed "ui" / kind "ui"). Wraps caliper_ui::UiPanelHost,
// decodes panel.data series WireArrays, merges blueprint state with in-session
// state writes, and formats diagnostic JSON for Module["caliperStats"]["ui"].
#pragma once

#include "ui_piece/ui_imgui.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace caliper_web {

class WebUiPieceController {
public:
    WebUiPieceController();
    ~WebUiPieceController();
    WebUiPieceController(const WebUiPieceController&) = delete;
    WebUiPieceController& operator=(const WebUiPieceController&) = delete;

    // Loads or updates the panel's UI piece from panel.data's "ui_piece" JSON:
    // {id, piece: {name, version, from, hash}, state, error, frame_ms, params, source},
    // or null to clear the active piece. Returns true when valid JSON was accepted.
    bool feed_piece(const char* piece_json);

    // Updates bound series slots and active step from JSON:
    // {"series": {slot: {"x": WireArray, "y": WireArray}}, "step": int|null}.
    bool feed_data(const char* data_json);

    // Merges blueprint state values from JSON {"<state_id>": value, ...} into
    // the panel's active state map.
    bool feed_state(const char* state_json);

    // Executes and renders one frame inside [content_min, content_max], applies
    // any emitted state writes locally, populates state_writes_out, and updates
    // stats_json(). Returns true if published diagnostics changed.
    bool draw(ImVec2 content_min, ImVec2 content_max, float dt,
              std::vector<caliper_ui::UiStateWrite>* state_writes_out);

    const std::string& stats_json() const { return stats_json_; }
    bool has_piece() const { return has_piece_; }

private:
    void rebuild_stats(const caliper_ui::UiPanelDrawOutput* out);

    caliper_ui::UiPanelHost host_;
    bool has_piece_ = false;
    std::string program_id_;
    std::string piece_hash_;
    std::string piece_state_;
    std::string piece_source_;
    nlohmann::json states_ = nlohmann::json::object();
    std::map<std::string, double> params_;
    std::map<std::string, caliper_ui::UiSeriesData> series_;
    std::optional<std::int64_t> step_;
    caliper_ui::UiPanelDrawOutput last_output_;
    std::uint64_t rendered_frames_ = 0;
    bool has_drawn_ = false;
    std::string stats_json_;
};

}  // namespace caliper_web
