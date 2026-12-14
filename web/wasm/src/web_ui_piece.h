// web_ui_piece.h: controller for one Luau UI piece hosted inside a WebAssembly
// blueprint panel (feed "ui" / kind "ui"). Wraps caliper_ui::UiPanelHost,
// decodes panel.data series WireArrays, merges blueprint state with in-session
// state writes, and formats diagnostic JSON for Module["caliperStats"]["ui"].
#pragma once

#include "live/ui_scene_host.h"
#include "ui_piece/ui_imgui.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace caliper_gfx {
class Backend;
struct ProgramDesc;
}

namespace caliper_web {

class WebPrograms;

class WebUiPieceController {
public:
    WebUiPieceController();
    ~WebUiPieceController();
    WebUiPieceController(const WebUiPieceController&) = delete;
    WebUiPieceController& operator=(const WebUiPieceController&) = delete;

    void set_panel_id(std::string panel_id);

    // Configures the shared GPU scene viewport provider and optional WebPrograms
    // feed resolver for embedded scene.begin viewports inside this UI piece.
    void configure_gpu(caliper_gfx::Backend* gfx,
                       const caliper_gfx::ProgramDesc* programs,
                       WebPrograms* web_programs,
                       std::string panel_id);

    // Releases all embedded SceneView GPU resources before WebPrograms and the
    // WebGPU backend are destroyed.
    void reset_gpu();

    // Loads or updates the panel's UI piece from panel.data's "ui_piece" JSON:
    // {id, panel_id?, piece: {name, version, from, hash}, state, error, frame_ms, params, source, resources?},
    // or null to clear the active piece. Returns true when valid JSON was accepted.
    bool feed_piece(const char* piece_json);

    // Keeps the bytes of a compiled module by the SHA-256 hex that the descriptor's "modules"
    // entries name ({name, hash}); the page feeds each module before the piece that uses it.
    void feed_module(std::string hash, std::string bytes);

    // Updates bound series, tensors, tables, resources, selections, hovered, and active step from JSON.
    bool feed_data(const char* data_json);

    // Merges blueprint state values from JSON {"<state_id>": value, ...} into
    // the panel's active state map.
    bool feed_state(const char* state_json);

    // Executes and renders one frame inside [content_min, content_max], applies
    // any emitted state, pick, and cursor writes locally, populates the output
    // parameters, and updates stats_json(). Returns true if published diagnostics changed.
    bool draw(ImVec2 content_min, ImVec2 content_max, float dt, float pixel_scale,
              std::vector<caliper_ui::UiStateWrite>* state_writes_out,
              std::optional<caliper_ui::UiPickWrite>* pick_write_out = nullptr,
              std::vector<caliper_ui::UiCursorWrite>* cursor_writes_out = nullptr);

    std::string cursor_json() const;
    const std::string& stats_json() const { return stats_json_; }
    bool has_piece() const { return has_piece_; }

private:
    void rebuild_stats(const caliper_ui::UiPanelDrawOutput* out);

    caliper_live_views::UiSceneHost scene_host_;
    caliper_ui::UiPanelHost host_;
    WebPrograms* web_programs_ = nullptr;
    bool has_piece_ = false;
    std::string panel_id_;
    std::string program_id_;
    std::string piece_hash_;
    std::string piece_state_;
    std::string piece_source_;
    std::map<std::string, std::string> module_bytes_;  // compiled modules by SHA-256 hex
    nlohmann::json states_ = nlohmann::json::object();
    nlohmann::json selections_ = nlohmann::json::object();
    nlohmann::json hovered_ = nullptr;
    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> key_spaces_;
    std::map<std::string, bool> hover_explicit_;
    std::uint64_t picks_global_version_ = 0;
    std::uint64_t picks_next_seq_ = 0;
    std::map<std::string, double> params_;
    std::map<std::string, caliper_ui::UiSeriesData> series_;
    std::map<std::string, caliper_ui::UiTensorData> tensors_;
    std::map<std::string, caliper_ui::UiRawSource> raw_sources_;
    std::uint64_t source_serial_ = 0;
    std::map<std::string, caliper_ui::UiTableData> tables_;
    std::map<std::string, caliper_ui::UiResourceData> resources_;
    std::vector<caliper::BoundSource> bound_sources_;
    std::uint64_t source_revision_ = 0;
    std::optional<std::int64_t> step_;
    caliper_ui::UiCursorInfo cursor_;
    bool can_evaluate_ = true;
    std::optional<std::string> run_state_;
    caliper_ui::UiPanelDrawOutput last_output_;
    std::uint64_t rendered_frames_ = 0;
    bool has_drawn_ = false;
    std::string stats_json_;
};

}  // namespace caliper_web
