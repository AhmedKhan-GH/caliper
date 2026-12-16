#pragma once

#include "ui_piece/ui_anim.h"
#include "ui_piece/ui_audio_vm.h"
#include "ui_piece/ui_vm.h"

#include "lua.h"
#include "lualib.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Luau {
class AstStatBlock;
}

namespace caliper_ui {

struct MemoryBudget {
    std::size_t current_bytes = 0;
    std::size_t peak_bytes = 0;
    std::size_t max_bytes = limits::kMemoryBytesMax;
    std::size_t last_collected_live_bytes = 0;
    bool exceeded = false;
};

struct UiVm::Impl {
    // Declared first so lua_close() inside ~Impl() always runs while memory is valid.
    MemoryBudget memory;
    UiFrameLimits limits;
    UiDiagnostic diagnostic;

    lua_State* L = nullptr;
    lua_State* T = nullptr;
    int thread_ref = LUA_NOREF;
    int draw_ref = LUA_NOREF;
    bool ready = false;

    std::atomic_bool* stop = nullptr;
    bool canceled = false;
    bool interrupted() {
        if (stop && stop->load(std::memory_order_relaxed)) canceled = true;
        return canceled;
    }
    std::uint64_t synchronous_steps = 0;

    struct CursorFrameState {
        Impl* owner = nullptr;
        UiCursorInfo working_cursor;
        std::optional<UiCursorWrite> folded_write;
        UiCursorWrite area_cursor;
        std::size_t write_count = 0;
    };
#ifdef __EMSCRIPTEN__
    double deadline_ms = 0;
    double late_slice_ms = 0;
    bool resume_instruction = false;
    int prepare_ref = LUA_NOREF;
    int export_ref = LUA_NOREF;
    CursorFrameState cursor;
    ScopedUiAudioFrame::State audio;
    std::chrono::steady_clock::time_point paused_at{};
#endif

    // Active frame execution state.
    std::chrono::steady_clock::time_point frame_start{};
    bool limits_exceeded = false;
    std::string limits_error_msg;
    // The frame host memory guard covers the native memory that one frame allocates.
    bool host_check_pending = false;
    bool host_memory_exceeded = false;
    std::size_t state_bytes_used = 0;

    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
    std::size_t canvas_primitives_drawn = 0;
    std::size_t heatmap_cells_drawn = 0;
    std::size_t image_pixels_drawn = 0;
    std::size_t scene_views_drawn = 0;
    std::size_t scene_points_drawn = 0;
    std::size_t commands_count = 0;
    std::size_t cmd_array_values_max_used = 0;
    std::size_t cmd_buffer_bytes_used = 0;
    std::size_t tensor_values_max_used = 0;
    std::size_t table_rows_max_used = 0;
    std::size_t resource_elements_max_used = 0;
    std::size_t pick_mask_bytes_used = 0;
    std::uint64_t pick_mask_readback_start = 0;
    std::size_t loaded_source_bytes = 0;
    std::uint64_t area_depth_max_used = 0;
    std::uint64_t source_texture_side_max_used = 0;
    std::uint64_t source_texture_texels_max_used = 0;
    std::uint64_t source_scene_points_max_used = 0;
    bool plot_open = false;
    bool scene_open = false;
    bool canvas_reserved = false;
    bool canvas_explicit_scope = false;
    std::string active_canvas_id;
    std::string active_plot_hit_key;
    std::string active_scene_hit_key;
    std::string active_canvas_cached_hit;
    float active_canvas_cached_hit_x = 0.0f;
    float active_canvas_cached_hit_y = 0.0f;
    bool active_canvas_cached_hit_has_pos = false;
    UiCoordSpace active_coord_space = UiCoordSpace::Pixels;
    std::size_t canvas_transform_depth = 0;

    bool path_has_bounds = false;
    float path_min_x = 0.0f;
    float path_max_x = 0.0f;
    float path_min_y = 0.0f;
    float path_max_y = 0.0f;

    struct RecordedPathCmd {
        enum class Kind {
            MoveTo,
            LineTo,
            QuadTo,
            CubicTo,
            Arc,
            ClosePath,
        };
        Kind kind = Kind::MoveTo;
        UiCoordSpace space = UiCoordSpace::Pixels;
        double x0 = 0.0;
        double y0 = 0.0;
        double z0 = 0.0;
        double x1 = 0.0;
        double y1 = 0.0;
        double z1 = 0.0;
        double x2 = 0.0;
        double y2 = 0.0;
        double z2 = 0.0;
        bool has_z0 = false;
        bool has_z1 = false;
        bool has_z2 = false;
        bool ccw = false;
    };
    std::vector<RecordedPathCmd> recorded_path;
    std::size_t recorded_path_subpaths = 0;
    bool recorded_path_has_open_subpath = false;
    bool path_has_geometry = false;
    std::optional<UiCoordSpace> path_materialized_space;
    double path_materialized_z = 0.0;
    std::optional<UiCoordSpace> path_explicit_space;
    double path_explicit_z = 0.0;

    struct CachedCanvasHit {
        std::string id;
        float local_x = 0.0f;
        float local_y = 0.0f;
        bool has_pos = false;
    };

    std::unordered_map<std::string, CachedCanvasHit> last_canvas_hits;
    std::unordered_map<std::string, CachedCanvasHit> staged_canvas_hits;
    UiAnimTable anim;
    UiGestureStore gestures;
    std::uint64_t pen_epoch = 0;
    int table_depth = 0;
    int tab_bar_depth = 0;
    int tab_item_depth = 0;
    int disabled_depth = 0;
    int area_depth = 0;

    struct ImplicitHoverRun {
        std::size_t write_index = 0;
        std::optional<UiPickData> base_hovered;
        std::uint64_t base_version = 0;
        std::uint64_t base_hover_seq = 0;
        bool bumped = false;
    };

    const UiFrameInput* active_input = nullptr;
    UiBackend* active_backend = nullptr;
    nlohmann::json working_states = nlohmann::json::object();
    nlohmann::json working_panel_selections = nlohmann::json::object();
    nlohmann::json working_legacy_hovered = nullptr;
    std::map<std::string, UiKeySpaceSnapshot> working_key_spaces;
    std::map<std::string, UiPickData> working_prior_implicit_hovers;
    std::map<std::string, ImplicitHoverRun> active_implicit_hover_runs;
    std::set<std::string> cleared_selection_spaces;
    std::set<std::string> cleared_hover_spaces;
    bool cleared_all_selections = false;
    bool cleared_all_hovers = false;
    std::uint64_t working_picks_global_version = 0;
    std::uint64_t working_picks_next_seq = 0;
    std::vector<UiStateWrite> state_writes;
    std::set<std::string> state_reads;
    std::set<std::string> param_reads;
    std::set<std::string> key_space_reads;
    std::optional<UiPickWrite> pending_pick_write;
    std::vector<UiPickWrite> pending_pick_writes;
    std::optional<UiPickData> pending_hover_pick;
    std::vector<UiHoverWrite> pending_hover_writes;
    std::vector<UiCommandCall> pending_commands;
    std::optional<caliper::LoadStage> pending_scan;
    std::vector<std::string> missing_sources;
    std::vector<std::string> empty_sources;
    std::vector<std::string> nan_sources;

    ~Impl();
    void close();

    void record_missing_source(std::string slot, std::string label = {});
    void record_empty_source(std::string label);
    void record_nan_source(std::string label);
    void record_state_read(const std::string& key) {
        if (state_reads.insert(key).second)
            state_bytes_used += key.size() + sizeof(std::string) + 4 * sizeof(void*);
    }
    void record_param_read(const std::string& key) {
        if (param_reads.insert(key).second)
            state_bytes_used += key.size() + sizeof(std::string) + 4 * sizeof(void*);
    }
    void record_key_space_read(const std::string& space) {
        if (key_space_reads.insert(space).second)
            state_bytes_used += space.size() + sizeof(std::string) + 4 * sizeof(void*);
    }

    std::string resolve_key_space(std::string_view raw, std::string_view fallback = "default") const;
    void apply_local_pick_write(UiPickWrite w);
    void apply_local_hover_write(UiHoverWrite w);
    void ingest_mark_pick(const UiSourceMarkPick& mp, bool selectable = true);
    void ingest_backend_mark_pick(bool selectable = true);

    static Impl* from_state(lua_State* state) {
        return static_cast<Impl*>(lua_callbacks(state)->userdata);
    }

    bool has_active_vector_surface() const {
        return canvas_reserved || plot_open || scene_open;
    }

    std::string active_surface_scope_key() const {
        if (scene_open)
            return active_scene_hit_key;
        if (plot_open)
            return active_plot_hit_key;
        if (canvas_reserved)
            return "canvas:" + active_canvas_id;
        return {};
    }

    void reset_path_recording() {
        recorded_path.clear();
        recorded_path_subpaths = 0;
        recorded_path_has_open_subpath = false;
        path_has_geometry = false;
        path_materialized_space.reset();
        path_materialized_z = 0.0;
        path_explicit_space.reset();
        path_explicit_z = 0.0;
        path_has_bounds = false;
        path_min_x = path_max_x = path_min_y = path_max_y = 0.0f;
    }

    void expand_path_bounds(float px, float py) {
        if (!path_has_bounds) {
            path_min_x = path_max_x = px;
            path_min_y = path_max_y = py;
            path_has_bounds = true;
        } else {
            if (px < path_min_x) path_min_x = px;
            if (px > path_max_x) path_max_x = px;
            if (py < path_min_y) path_min_y = py;
            if (py > path_max_y) path_max_y = py;
        }
    }

    void require_frame(lua_State* state, bool reserve_text = true);
    void require_outside_explicit_canvas(lua_State* state);
    void before_ui_or_plot_call(lua_State* state);
    void consume_widget(lua_State* state);
    void consume_plot_points(lua_State* state, std::size_t count);
    void consume_canvas_primitives(lua_State* state, std::size_t count = 1);
    void consume_heatmap_cells(lua_State* state, std::size_t count);
    void consume_image_pixels(lua_State* state, std::size_t count);
    void consume_scene_view(lua_State* state);
    void consume_scene_points(lua_State* state, std::size_t count);
    void notify_scene_pre_render();
    void consume_command(lua_State* state);
    void check_guard(lua_State* state, std::uint64_t used, std::uint64_t limit,
                     std::uint64_t& peak, const char* label);
    void consume_guard(lua_State* state, std::size_t count, std::size_t limit,
                       std::size_t& used, const char* label);
    void fail_guard(lua_State* state, const std::string& message);
    void source_image_dims(lua_State* state, const UiRawSource& raw, bool scalar_only,
                           int* w, int* h, int* channels, bool* chw, const char* fn_name);

    void reclaim_if_pressured(lua_State* state, std::size_t upcoming_bytes);

    static void guard_interrupt(lua_State* state, int gc);
    std::size_t frame_native_bytes(bool exact) const;
    void check_host_memory(lua_State* state);
    void reserve_host_bytes(lua_State* state, std::size_t bytes);
    void reserve_plot_markers(lua_State* state, UiPlotSpec& style, std::size_t count, bool scatter);
    void reserve_heatmap_labels(lua_State* state, UiHeatmapOptions& opts, std::size_t cells);
    UiDiagnostic classify_runtime_error(int rc, lua_State* err_state);
};

struct DecodedUiImage {
    int width = 0;
    int height = 0;
    std::vector<std::uint32_t> rgba;
    UiImageOptions opts;
};

void register_table_funcs(lua_State* L, const char* global_name, const luaL_Reg* funcs);
void push_json_value(lua_State* L, const nlohmann::json& v, int depth = 0, bool freeze = false);
bool validate_ui_numeric_format(std::string_view fmt);
bool validate_ui_int_format(std::string_view fmt);
void push_pick_key(lua_State* state, const UiPickKey& k);
bool parse_lua_pick_key(lua_State* state, int idx, UiPickKey* out, const char* err_ctx);
std::vector<UiPickKey> parse_lua_pick_keys_array(lua_State* state, int idx, const char* err_ctx);
void push_pick_data_table_ex(lua_State* state, const UiPickData& p, bool ensure_keys);
void push_pick_data_table(lua_State* state, const UiPickData& p);
void push_canvas_input_table(lua_State* state, const UiCanvasInput& inp, bool include_tex);
void push_scene_input_table(lua_State* state, const UiSceneInput& inp);
void push_canvas_local_pointer_table(lua_State* state, const UiCanvasLocalPointer& lp);
UiImageOptions parse_ui_image_opts(
    lua_State* state,
    int opts_idx,
    const char* fn_name,
    const char* default_colormap = "greys");
DecodedUiImage parse_and_rasterize_ui_image(
    lua_State* state,
    UiVm::Impl* self,
    int first_arg,
    const char* fn_name);

// Implemented in ui_vm_widgets.cpp: registers global `ui` table.
void register_ui_module(lua_State* L);

// Implemented in ui_vm_graphics.cpp: registers global `plot`, `canvas`, and `theme` tables.
void register_plot_canvas_theme_modules(lua_State* L);

// Implemented in ui_lint.cpp: static AST UI lint and interaction analysis.
UiPieceAnalysis analyze_ui_piece_ast(Luau::AstStatBlock* root);

}  // namespace caliper_ui
