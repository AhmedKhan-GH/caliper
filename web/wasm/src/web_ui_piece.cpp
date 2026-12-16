// web_ui_piece.cpp: WebAssembly host controller for a single UI piece panel.
#include "web_ui_piece.h"
#include "audio/audio_gate.h"
#include "draw/key_mask.h"
#include "ui_piece/ui_imgui_internal.h"

#include "caliper_codes.gen.h"
#include "web_programs.h"

#include <emscripten/emscripten.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

namespace caliper_web {

namespace {

constexpr std::size_t kMaxPieceJsonBytes = 4u << 20;
constexpr std::size_t kMaxDataJsonBytes = 64u << 20;
constexpr std::size_t kMaxStateJsonBytes = 4u << 20;
constexpr std::size_t kMaxAudioJsonBytes = 1u << 20;
constexpr std::size_t kMaxBase64Bytes = 32u << 20;

std::vector<std::uint8_t> decode_base64(std::string_view s) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<std::uint8_t> out;
    out.reserve((s.size() / 4) * 3);
    unsigned acc = 0;
    int bits = 0;
    for (char c : s) {
        if (c == '=') break;
        const int v = val(c);
        if (v < 0) continue;
        acc = (acc << 6) | static_cast<unsigned>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xffu));
        }
    }
    return out;
}

// Decodes a panel.data WireArray ({"dtype": "f64"|"f32", "shape": [...], "base64": "..."})
// or a plain JSON number array into doubles (WebAssembly is little-endian).
std::vector<double> decode_wire_doubles(const nlohmann::json& a) {
    std::vector<double> out;
    if (a.is_array()) {
        out.reserve(a.size());
        for (const auto& v : a) {
            if (v.is_number()) out.push_back(v.get<double>());
        }
        return out;
    }
    if (!a.is_object()) return out;
    const auto b64_it = a.find("base64");
    if (b64_it == a.end() || !b64_it->is_string()) return out;
    const std::string& b64 = b64_it->get_ref<const std::string&>();
    if (b64.size() > kMaxBase64Bytes) return out;
    const std::vector<std::uint8_t> bytes = decode_base64(b64);
    std::string dtype = "f64";
    if (const auto dt_it = a.find("dtype"); dt_it != a.end() && dt_it->is_string()) {
        dtype = dt_it->get_ref<const std::string&>();
    }
    if (dtype == "f64") {
        const std::size_t count = bytes.size() / sizeof(double);
        out.resize(count);
        if (count > 0) std::memcpy(out.data(), bytes.data(), count * sizeof(double));
    } else if (dtype == "f32") {
        const std::size_t count = bytes.size() / sizeof(float);
        std::vector<float> tmp(count);
        if (count > 0) std::memcpy(tmp.data(), bytes.data(), count * sizeof(float));
        out.assign(tmp.begin(), tmp.end());
    }
    return out;
}

std::string string_field(const nlohmann::json& obj, const char* key, std::string fallback = {}) {
    const auto it = obj.find(key);
    if (it != obj.end() && it->is_string()) return it->get<std::string>();
    return fallback;
}

int int_field(const nlohmann::json& obj, const char* key, int fallback = 0) {
    const auto it = obj.find(key);
    if (it == obj.end()) return fallback;
    if (it->is_number_integer()) return static_cast<int>(it->get<std::int64_t>());
    if (it->is_number_float()) {
        const double d = it->get<double>();
        if (std::isfinite(d)) return static_cast<int>(d);
    }
    return fallback;
}

std::int64_t int64_field(const nlohmann::json& obj, const char* key, std::int64_t fallback = 0) {
    const auto it = obj.find(key);
    if (it == obj.end()) return fallback;
    if (it->is_number_integer()) return it->get<std::int64_t>();
    if (it->is_number_unsigned()) {
        const std::uint64_t u = it->get<std::uint64_t>();
        return u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
            ? static_cast<std::int64_t>(u)
            : fallback;
    }
    if (it->is_number_float()) {
        const double d = it->get<double>();
        if (std::isfinite(d)) return static_cast<std::int64_t>(d);
    }
    return fallback;
}

std::uint32_t uint32_field(const nlohmann::json& obj, const char* key, std::uint32_t fallback = 0) {
    const std::int64_t v = int64_field(obj, key, static_cast<std::int64_t>(fallback));
    if (v < 0 || v > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) return fallback;
    return static_cast<std::uint32_t>(v);
}

std::uint64_t uint64_field(const nlohmann::json& obj, const char* key, std::uint64_t fallback = 0) {
    const auto it = obj.find(key);
    if (it == obj.end()) return fallback;
    if (it->is_number_unsigned()) return it->get<std::uint64_t>();
    if (it->is_number_integer()) {
        const std::int64_t v = it->get<std::int64_t>();
        return v >= 0 ? static_cast<std::uint64_t>(v) : fallback;
    }
    if (it->is_number_float()) {
        const double d = it->get<double>();
        if (std::isfinite(d) && d >= 0.0) return static_cast<std::uint64_t>(d);
    }
    return fallback;
}

bool bool_field(const nlohmann::json& obj, const char* key, bool fallback = false) {
    const auto it = obj.find(key);
    if (it != obj.end() && it->is_boolean()) return it->get<bool>();
    return fallback;
}

std::int64_t snap_cursor_step(const std::vector<std::int64_t>& steps, std::int64_t target) {
    if (steps.empty()) return target;
    const auto hi = std::lower_bound(steps.begin(), steps.end(), target);
    if (hi == steps.end()) return steps.back();
    if (*hi == target || hi == steps.begin()) return *hi;
    const std::int64_t below = *(hi - 1);
    const std::uint64_t down = static_cast<std::uint64_t>(target) - static_cast<std::uint64_t>(below);
    const std::uint64_t up = static_cast<std::uint64_t>(*hi) - static_cast<std::uint64_t>(target);
    return down <= up ? below : *hi;
}

void apply_cursor_write(caliper_ui::UiCursorInfo& cur, const caliper_ui::UiCursorWrite& w) {
    if (w.kind == caliper_ui::UiCursorWrite::Kind::step_delta) {
        if (w.delta == 0 || !cur.has_history || cur.steps.empty()) return;
        const std::int64_t n = static_cast<std::int64_t>(cur.steps.size());
        std::int64_t target = 0;
        if (w.delta < 0) {
            const std::int64_t lo =
                std::lower_bound(cur.steps.begin(), cur.steps.end(), cur.step) - cur.steps.begin();
            target = lo + w.delta;
        } else {
            const std::int64_t up =
                std::upper_bound(cur.steps.begin(), cur.steps.end(), cur.step) - cur.steps.begin();
            target = up + w.delta - 1;
        }
        target = std::clamp<std::int64_t>(target, 0, n - 1);
        cur.step = cur.steps[static_cast<std::size_t>(target)];
        cur.live = false;
        cur.playing = false;
        return;
    }
    double next_speed = cur.speed;
    if (w.speed.has_value() && std::isfinite(*w.speed) && *w.speed > 0.0) {
        next_speed = std::clamp(*w.speed, 0.1, 1000.0);
    }
    bool want_live = cur.live;
    bool want_playing = cur.playing;
    if (w.step.has_value() && !w.live.has_value()) {
        want_live = false;
        if (!w.playing.has_value()) want_playing = false;
    } else if (w.playing.has_value() && *w.playing && !w.live.has_value()) {
        want_live = false;
    }
    if (w.playing.has_value()) want_playing = *w.playing;
    if (w.live.has_value()) want_live = *w.live;
    if (want_live) want_playing = false;

    const bool holds_or_moves =
        w.step.has_value() || w.playing.has_value() || (w.live.has_value() && !*w.live);
    if (holds_or_moves && !want_live && !cur.has_history) {
        return;
    }

    cur.speed = next_speed;
    if (want_live) {
        cur.live = true;
        cur.playing = false;
        cur.step = cur.latest;
    } else {
        cur.live = false;
        cur.playing = want_playing;
        if (w.step.has_value()) {
            cur.step = snap_cursor_step(cur.steps, *w.step);
        }
    }
}

void decode_cursor_object(const nlohmann::json& obj, caliper_ui::UiCursorInfo* cur) {
    if (!obj.is_object() || !cur) return;
    const auto steps_it = obj.find("steps");
    if (steps_it != obj.end() && steps_it->is_array()) {
        std::vector<std::int64_t> steps;
        steps.reserve(steps_it->size());
        for (const auto& entry : *steps_it) {
            if (entry.is_number_integer()) {
                steps.push_back(entry.get<std::int64_t>());
            } else if (entry.is_number_unsigned()) {
                const std::uint64_t u = entry.get<std::uint64_t>();
                if (u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                    steps.push_back(static_cast<std::int64_t>(u));
            } else if (entry.is_number_float()) {
                const double d = entry.get<double>();
                if (std::isfinite(d)) steps.push_back(static_cast<std::int64_t>(std::llround(d)));
            }
        }
        std::sort(steps.begin(), steps.end());
        steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
        if (steps.size() > caliper_ui::limits::kResourceElementsMax) {
            steps.erase(steps.begin(),
                        steps.begin() + static_cast<std::ptrdiff_t>(steps.size() - caliper_ui::limits::kResourceElementsMax));
        }
        cur->steps = std::move(steps);
    }
    if (const auto hit = obj.find("has_history"); hit != obj.end() && hit->is_boolean()) {
        cur->has_history = hit->get<bool>();
    } else if (steps_it != obj.end() && steps_it->is_array()) {
        cur->has_history = !cur->steps.empty();
    }
    if (obj.contains("first")) {
        cur->first = int64_field(obj, "first", cur->first);
    } else if (!cur->steps.empty()) {
        cur->first = cur->steps.front();
    }
    if (obj.contains("latest")) {
        cur->latest = int64_field(obj, "latest", cur->latest);
    } else if (!cur->steps.empty()) {
        cur->latest = cur->steps.back();
    }
    if (const auto lit = obj.find("live"); lit != obj.end() && lit->is_boolean()) {
        cur->live = lit->get<bool>();
    }
    if (const auto pit = obj.find("playing"); pit != obj.end() && pit->is_boolean()) {
        cur->playing = pit->get<bool>();
    }
    if (const auto spit = obj.find("speed"); spit != obj.end() && spit->is_number()) {
        const double d = spit->get<double>();
        if (std::isfinite(d) && d > 0.0) cur->speed = std::clamp(d, 0.1, 1000.0);
    }
    if (cur->live) {
        cur->playing = false;
        cur->step = cur->latest;
    } else if (obj.contains("step")) {
        cur->step = int64_field(obj, "step", cur->step);
    }
}

nlohmann::json cursor_info_json(const caliper_ui::UiCursorInfo& cur) {
    nlohmann::json steps = nlohmann::json::array();
    const std::size_t n = std::min<std::size_t>(cur.steps.size(), caliper_ui::limits::kResourceElementsMax);
    const std::size_t start = cur.steps.size() > n ? (cur.steps.size() - n) : 0;
    for (std::size_t i = start; i < cur.steps.size(); ++i) steps.push_back(cur.steps[i]);
    return {
        {"step", cur.step},
        {"first", cur.first},
        {"latest", cur.latest},
        {"live", cur.live},
        {"playing", cur.playing},
        {"speed", cur.speed},
        {"has_history", cur.has_history},
        {"steps", std::move(steps)},
    };
}

std::map<std::string, caliper_ui::UiResourceData> decode_resources_map(const nlohmann::json& obj) {
    std::map<std::string, caliper_ui::UiResourceData> out;
    if (!obj.is_object()) return out;
    for (const auto& [name, entry] : obj.items()) {
        if (!entry.is_object()) continue;
        caliper_ui::UiResourceData rd;
        rd.step = int64_field(entry, "step", 0);
        rd.count = uint32_field(entry, "count", 0);
        rd.stride = uint32_field(entry, "stride", 0);
        rd.width = uint32_field(entry, "width", 0);
        rd.height = uint32_field(entry, "height", 0);
        rd.truncated = bool_field(entry, "truncated", false);
        if (const auto fit = entry.find("fields"); fit != entry.end() && fit->is_array()) {
            rd.fields.reserve(fit->size());
            for (const auto& f : *fit) {
                if (f.is_string()) rd.fields.push_back(f.get<std::string>());
            }
        }
        if (const auto vit = entry.find("values"); vit != entry.end() && vit->is_array()) {
            const std::size_t n = vit->size();
            const std::size_t shown = std::min(n, caliper_ui::limits::kResourceElementsMax);
            if (shown < n) rd.truncated = true;
            rd.values = nlohmann::json::array();
            for (std::size_t i = 0; i < shown; ++i) {
                rd.values.push_back((*vit)[i]);
            }
        }
        out[name] = std::move(rd);
    }
    return out;
}

}  // namespace

// A viewport can borrow a feed at scene.begin and read it at scene.finish
// on a later tick. Keep its address stable and pin the inputs on the first
// break. An uninterrupted frame still uses the normal WebGPU resource path.
struct WebUiPieceController::FrameFeed final : caliper_draw::DrawFeed {
    explicit FrameFeed(caliper_draw::DrawFeed& feed) : live(feed) {}
    caliper_draw::DrawFeed& live;
    std::shared_ptr<caliper_draw::DrawFeed> pinned;

    caliper_draw::DrawFeed& current() const { return pinned ? *pinned : live; }
    std::uint64_t revision() const override { return current().revision(); }
    std::vector<caliper_draw::PanelProgram> programs() const override { return current().programs(); }
    std::vector<caliper::BoundSource> sources() const override { return current().sources(); }
    std::shared_ptr<caliper_draw::DrawFeed> snapshot() const override {
        return pinned ? pinned : live.snapshot();
    }
    void frame(caliper_draw::DrawRuntime& runtime, caliper_draw::FrameInputs* inputs) override {
        current().frame(runtime, inputs);
    }
    void status(const caliper_draw::DrawRuntime& runtime) override {
        if (revision() == live.revision()) live.status(runtime);
    }
};

WebUiPieceController::WebUiPieceController() {
    host_.set_scene_provider(&scene_host_);
    rebuild_stats(nullptr);
}

WebUiPieceController::~WebUiPieceController() {
    reset_gpu();
    host_.set_scene_provider(nullptr);
}

void WebUiPieceController::set_panel_id(std::string panel_id) {
    panel_id_ = std::move(panel_id);
}

void WebUiPieceController::configure_gpu(caliper_gfx::Backend* gfx,
                                         const caliper_gfx::ProgramDesc* programs,
                                         WebPrograms* web_programs,
                                         std::string panel_id) {
    if (!panel_id.empty()) {
        panel_id_ = std::move(panel_id);
    }
    web_programs_ = web_programs;
    scene_host_.set_backend(gfx, programs);
    scene_host_.set_draw_feed_resolver([this](const std::string& pid) -> caliper_draw::DrawFeed* {
        if (!web_programs_) return nullptr;
        auto& feed = feeds_[pid];
        if (!feed) {
            feed = std::make_unique<FrameFeed>(*web_programs_->feed(pid));
            // A program that first arrived after the snapshot belongs to the next draw.
            if (activity_ && activity_->running)
                feed->pinned = std::make_shared<caliper_draw::RetainedDrawFeed>();
        }
        return feed.get();
    });
}

void WebUiPieceController::reset_piece() {
    // The suspended backend must recover before its scene, input or feeds go away.
    host_.reset_frames();
    active_input_.reset();
    pending_states_.reset();
    activity_.reset();
    scene_host_.reset();
    feeds_.clear();
    key_spaces_.clear();
    hover_explicit_.clear();
    hovered_ = nullptr;
    displayed_masks_.clear();
    picks_global_version_ = 0;
    picks_next_seq_ = 0;
    last_output_ = {};
    rendered_frames_ = 0;
    has_drawn_ = false;
}

void WebUiPieceController::reset_gpu() {
    reset_piece();
    scene_host_.set_draw_feed_resolver({});
    scene_host_.set_backend(nullptr, nullptr);
    web_programs_ = nullptr;
}

bool WebUiPieceController::feed_piece(const char* piece_json) {
    if (!piece_json) return false;
    const std::size_t len = std::strlen(piece_json);
    if (len > kMaxPieceJsonBytes) return false;
    const nlohmann::json j = nlohmann::json::parse(piece_json, piece_json + len, nullptr, false);
    if (j.is_discarded()) return false;

    if (j.is_null()) {
        reset_piece();
        has_piece_ = false;
        program_id_.clear();
        piece_hash_.clear();
        piece_state_.clear();
        piece_source_.clear();
        params_.clear();
        rebuild_stats(nullptr);
        return true;
    }
    if (!j.is_object()) return false;

    const std::string id = string_field(j, "id");
    if (const std::string pid = string_field(j, "panel_id"); !pid.empty()) {
        panel_id_ = pid;
    }
    if (const auto rit = j.find("resources"); rit != j.end() && rit->is_object()) {
        resources_ = decode_resources_map(*rit);
    }
    std::string hash;
    if (const auto pit = j.find("piece"); pit != j.end() && pit->is_object()) {
        hash = string_field(*pit, "hash");
    }
    if (hash.empty()) {
        hash = string_field(j, "hash");
    }
    const std::string state = string_field(j, "state", "ready");
    const std::string source = string_field(j, "source");

    params_.clear();
    if (const auto pmit = j.find("params"); pmit != j.end() && pmit->is_object()) {
        for (const auto& [k, v] : pmit->items()) {
            if (v.is_number()) {
                const double d = v.get<double>();
                if (std::isfinite(d)) params_[k] = d;
            }
        }
    }

    const bool changed_piece = !has_piece_ || id != program_id_ || hash != piece_hash_ ||
                               state != piece_state_ || source != piece_source_;
    if (has_piece_ && changed_piece) reset_piece();
    program_id_ = id;
    piece_hash_ = hash;
    piece_state_ = state;
    piece_source_ = source;
    has_piece_ = true;

    if (state == "review" || state == "refused") {
        caliper_ui::UiDiagnostic diag;
        if (const auto eit = j.find("error"); eit != j.end() && eit->is_object()) {
            diag.code = string_field(*eit, "code");
            diag.message = string_field(*eit, "message");
            diag.line = int_field(*eit, "line", 0);
            diag.column = int_field(*eit, "column", 0);
        }
        if (diag.code.empty()) {
            diag.code = (state == "review") ? caliper_codes::kProgramNeedsReview : caliper_codes::kPieceMissing;
        }
        if (diag.message.empty()) {
            diag.message = (state == "review")
                ? "UI piece requires review before running."
                : "UI piece was refused.";
        }
        host_.set_refused(id, std::move(diag));
    } else {
        caliper_ui::UiFrameLimits limits{};
        limits.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
        host_.set_piece(id, hash, source, limits);
    }

    rebuild_stats(has_drawn_ ? &last_output_ : nullptr);
    return true;
}

bool WebUiPieceController::feed_data(const char* data_json) {
    if (!data_json) return false;
    const std::size_t len = std::strlen(data_json);
    if (len > kMaxDataJsonBytes) return false;
    const nlohmann::json j = nlohmann::json::parse(data_json, data_json + len, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return false;

    ++source_revision_;
    if (const auto it = j.find("can_evaluate"); it != j.end() && it->is_boolean())
        can_evaluate_ = it->get<bool>();
    run_state_.reset();
    if (const auto it = j.find("run_state"); it != j.end() && it->is_string())
        run_state_ = it->get<std::string>();
    if (const auto it = j.find("bound_sources"); it != j.end() && it->is_array()) {
        bound_sources_.clear();
        for (const auto& value : *it) {
            if (!value.is_object()) continue;
            caliper::BoundSource source;
            source.source = string_field(value, "source");
            source.slot = string_field(value, "slot");
            const auto state = string_field(value, "state");
            source.state = state == "ready" ? caliper::SourceState::ready :
                           state == "pending" ? caliper::SourceState::pending : caliper::SourceState::unavailable;
            if (value.contains("step") && value["step"].is_number_integer())
                source.step = value["step"].get<std::int64_t>();
            source.on_demand = bool_field(value, "on_demand", false);
            source.no_history = bool_field(value, "no_history", false);
            source.evaluation_id = string_field(value, "evaluation_id");
            source.parent_evaluation = string_field(value, "parent_evaluation");
            bound_sources_.push_back(std::move(source));
        }
    }

    if (const auto sit = j.find("step"); sit != j.end()) {
        if (sit->is_number_integer()) {
            step_ = sit->get<std::int64_t>();
        } else if (sit->is_number_float()) {
            const double d = sit->get<double>();
            if (std::isfinite(d)) step_ = static_cast<std::int64_t>(d);
            else step_.reset();
        } else {
            step_.reset();
        }
    }

    if (const auto ser_it = j.find("series"); ser_it != j.end() && ser_it->is_object()) {
        std::map<std::string, caliper_ui::UiSeriesData> next_series;
        for (const auto& [slot, entry] : ser_it->items()) {
            if (!entry.is_object()) continue;
            caliper_ui::UiSeriesData sd;
            if (const auto xit = entry.find("x"); xit != entry.end()) {
                sd.x = decode_wire_doubles(*xit);
            }
            if (const auto yit = entry.find("y"); yit != entry.end()) {
                sd.y = decode_wire_doubles(*yit);
            }
            next_series[slot] = std::move(sd);
        }
        series_ = std::move(next_series);
    }

    const auto ten_it = j.find("tensors");
    const bool has_tensors = ten_it != j.end() && ten_it->is_object();
    if (has_tensors) {
        std::map<std::string, caliper_ui::UiTensorData> next_tensors;
        for (const auto& [slot, entry] : ten_it->items()) {
            if (!entry.is_object()) continue;
            caliper_ui::UiTensorData td;
            td.generation = entry.value("generation", std::uint64_t{0});
            td.dtype = string_field(entry, "dtype");
            td.truncated = bool_field(entry, "truncated", false);
            if (const auto shit = entry.find("shape"); shit != entry.end() && shit->is_array()) {
                td.shape.reserve(shit->size());
                for (const auto& dim : *shit) {
                    if (dim.is_number_integer()) td.shape.push_back(dim.get<std::int64_t>());
                    else if (dim.is_number_float() && std::isfinite(dim.get<double>()))
                        td.shape.push_back(static_cast<std::int64_t>(dim.get<double>()));
                }
            }
            if (const auto vit = entry.find("values"); vit != entry.end()) {
                td.values = decode_wire_doubles(*vit);
                if (td.values.size() > caliper_ui::limits::kTensorValuesMax) {
                    td.values.resize(caliper_ui::limits::kTensorValuesMax);
                    td.truncated = true;
                }
            }
            if (const auto steps = entry.find("steps"); steps != entry.end() &&
                !td.shape.empty() && td.shape.front() > 0) {
                auto stamps = decode_wire_doubles(*steps);
                if (stamps.size() == static_cast<std::uint64_t>(td.shape.front()) &&
                    std::all_of(stamps.begin(), stamps.end(), [](double step) { return std::isfinite(step); }))
                    td.steps = std::move(stamps);
            }
            next_tensors[slot] = std::move(td);
        }
        tensors_ = std::move(next_tensors);
    }

    if (const auto raw = j.find("raw_sources"); raw != j.end() && raw->is_object()) {
        raw_sources_.clear();
        for (const auto& [slot, value] : raw->items()) {
            if (!value.is_object()) continue;
            const auto text = value.find("base64");
            if (text == value.end() || !text->is_string() || text->get_ref<const std::string&>().size() > kMaxBase64Bytes) continue;
            static const std::map<std::string, caliper_ui::UiRawDType> types{
                {"f32", caliper_ui::UiRawDType::f32}, {"f64", caliper_ui::UiRawDType::f64},
                {"f16", caliper_ui::UiRawDType::f16}, {"i8", caliper_ui::UiRawDType::i8},
                {"u8", caliper_ui::UiRawDType::u8}, {"i16", caliper_ui::UiRawDType::i16},
                {"u16", caliper_ui::UiRawDType::u16}, {"i32", caliper_ui::UiRawDType::i32},
                {"u32", caliper_ui::UiRawDType::u32}, {"i64", caliper_ui::UiRawDType::i64},
                {"u64", caliper_ui::UiRawDType::u64}, {"bool", caliper_ui::UiRawDType::boolean}};
            const std::string dtype = string_field(value, "dtype");
            const auto type = types.find(dtype);
            if (type == types.end() || !value.contains("shape") || !value["shape"].is_array()) continue;
            caliper_ui::UiRawSource source;
            source.dtype = type->second;
            const std::size_t element_size = caliper_ui::ui_raw_dtype_size(source.dtype);
            std::uint64_t bytes = element_size;
            bool valid = true;
            for (const auto& dim : value["shape"]) {
                if (!dim.is_number_integer() || dim.get<std::int64_t>() < 0) { valid = false; break; }
                const auto n = dim.get<std::uint64_t>();
                if (n && bytes > kMaxBase64Bytes / n) { valid = false; break; }
                bytes *= n;
                source.shape.push_back(std::int64_t(n));
            }
            if (!valid || source.shape.empty()) continue;
            auto storage = std::make_shared<std::vector<std::uint8_t>>(decode_base64(text->get_ref<const std::string&>()));
            if (storage->size() != bytes) continue;

            // Use tensor metadata from this payload to complete a stamped window.
            const auto tensor = has_tensors ? tensors_.find(slot) : tensors_.end();
            if (tensor != tensors_.end()) {
                auto& td = tensor->second;
                const std::size_t count = storage->size() / element_size;
                if (td.truncated && !td.steps.empty() && td.dtype == dtype &&
                    td.shape == source.shape && count > td.values.size() &&
                    count <= caliper_ui::limits::kTensorValuesMax) {
                    td.values.resize(count);
                    for (std::size_t i = 0; i < count; ++i) {
                        td.values[i] = caliper_ui::ui_raw_read_scalar(storage->data() + i * element_size, source.dtype);
                    }
                    td.truncated = false;
                }
            }

            source.source_id = string_field(value, "source", slot);
            const auto binding = std::find_if(bound_sources_.begin(), bound_sources_.end(),
                [&slot_name = slot](const auto& bound) { return bound.slot == slot_name; });
            source.step = binding == bound_sources_.end() ? int64_field(value, "step", 0) : binding->step.value_or(0);
            source.serial = ++source_serial_;
            source.data = storage->data();
            source.byte_len = storage->size();
            source.owner = std::move(storage);
            raw_sources_[slot] = std::move(source);
        }
    }

    if (const auto tab_it = j.find("tables"); tab_it != j.end() && tab_it->is_object()) {
        std::map<std::string, caliper_ui::UiTableData> next_tables;
        for (const auto& [slot, entry] : tab_it->items()) {
            if (!entry.is_object()) continue;
            caliper_ui::UiTableData td;
            td.truncated = bool_field(entry, "truncated", false);
            if (const auto cit = entry.find("columns"); cit != entry.end() && cit->is_array()) {
                td.columns.reserve(cit->size());
                for (const auto& c : *cit) {
                    if (c.is_string()) td.columns.push_back(c.get<std::string>());
                    else if (c.is_object()) {
                        const std::string cname = string_field(c, "name");
                        if (!cname.empty()) td.columns.push_back(cname);
                    }
                }
            }
            if (const auto rit = entry.find("rows"); rit != entry.end() && rit->is_array()) {
                const std::size_t n = rit->size();
                const std::size_t shown = std::min(n, caliper_ui::limits::kTableRowsMax);
                if (shown < n) td.truncated = true;
                td.rows = nlohmann::json::array();
                for (std::size_t i = 0; i < shown; ++i) {
                    td.rows.push_back((*rit)[i]);
                }
            }
            td.total_rows = uint64_field(entry, "total_rows", static_cast<std::uint64_t>(td.rows.size()));
            next_tables[slot] = std::move(td);
        }
        tables_ = std::move(next_tables);
    }

    if (const auto res_it = j.find("resources"); res_it != j.end() && res_it->is_object()) {
        resources_ = decode_resources_map(*res_it);
    }

    if (const auto sel_it = j.find("selections"); sel_it != j.end() && sel_it->is_object()) {
        selections_ = *sel_it;
    }

    if (const auto hov_it = j.find("hovered"); hov_it != j.end()) {
        hovered_ = hov_it->is_object() ? *hov_it : nlohmann::json(nullptr);
    }

    auto cur_it = j.find("cursor");
    if (cur_it == j.end() || !cur_it->is_object()) {
        cur_it = j.find("cursor_info");
    }
    if (cur_it != j.end() && cur_it->is_object()) {
        decode_cursor_object(*cur_it, &cursor_);
        if (cursor_.has_history || cursor_.latest > 0 || cursor_.step > 0) {
            step_ = cursor_.live ? cursor_.latest : cursor_.step;
        }
    } else if (step_.has_value()) {
        cursor_.step = *step_;
        if (!cursor_.has_history) {
            cursor_.first = *step_;
            cursor_.latest = *step_;
        }
    }

    rebuild_stats(has_drawn_ ? &last_output_ : nullptr);
    return true;
}

bool WebUiPieceController::feed_state(const char* state_json) {
    if (!state_json) return false;
    const std::size_t len = std::strlen(state_json);
    if (len > kMaxStateJsonBytes) return false;
    const nlohmann::json j = nlohmann::json::parse(state_json, state_json + len, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return false;

    if (!states_.is_object()) states_ = nlohmann::json::object();
    for (const auto& [k, v] : j.items()) {
        if (k == "__selections" && v.is_object()) {
            selections_ = v;
        } else {
            states_[k] = v;
        }
    }
    rebuild_stats(has_drawn_ ? &last_output_ : nullptr);
    return true;
}

bool parse_ui_audio(const char* audio_json, caliper_ui::UiAudioInfo* out) {
    if (!audio_json || !out) return false;
    const std::size_t len = std::strlen(audio_json);
    if (len > kMaxAudioJsonBytes) return false;
    const nlohmann::json j = nlohmann::json::parse(audio_json, audio_json + len, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return false;

    caliper_ui::UiAudioInfo next;
    next.enabled = caliper_audio::enabled() && bool_field(j, "enabled", false);
    if (next.enabled) {
        next.playing = bool_field(j, "playing", false);
        if (const auto pit = j.find("position_s"); pit != j.end() && pit->is_number()) {
            const double pos = pit->get<double>();
            if (std::isfinite(pos) && pos >= 0.0) next.position_s = pos;
        }
        next.active_source = string_field(j, "active_source");
        if (const auto cit = j.find("clips"); cit != j.end() && cit->is_object()) {
            for (const auto& [slot, entry] : cit->items()) {
                if (slot.empty() || !entry.is_object()) continue;
                caliper_ui::UiAudioClipMeta meta;
                meta.sample_rate = uint32_field(entry, "sample_rate", 0);
                meta.channels = uint32_field(entry, "channels", 0);
                meta.frames = uint64_field(entry, "frames", 0);
                if (meta.sample_rate == 0 || (meta.channels != 1 && meta.channels != 2) || meta.frames == 0) {
                    continue;
                }
                if (const auto dit = entry.find("duration_s"); dit != entry.end() && dit->is_number()) {
                    const double dur = dit->get<double>();
                    if (std::isfinite(dur) && dur >= 0.0) meta.duration_s = dur;
                }
                if (meta.duration_s <= 0.0) {
                    meta.duration_s = static_cast<double>(meta.frames) / static_cast<double>(meta.sample_rate);
                }
                next.clips[slot] = meta;
            }
        }
    }
    *out = std::move(next);
    return true;
}

bool WebUiPieceController::feed_audio(const char* audio_json) {
    return parse_ui_audio(audio_json, &audio_);
}

void emit_ui_audio(const std::string& panel, const std::vector<caliper_ui::UiAudioAction>& actions) {
    if (actions.empty()) return;
    nlohmann::json arr = nlohmann::json::array();
    for (const caliper_ui::UiAudioAction& act : actions) {
        const char* kind = "play";
        if (act.kind == caliper_ui::UiAudioAction::Kind::pause) kind = "pause";
        else if (act.kind == caliper_ui::UiAudioAction::Kind::seek) kind = "seek";
        arr.push_back({
            {"kind", kind},
            {"source", act.source},
            {"seconds", std::isfinite(act.seconds) ? act.seconds : 0.0},
        });
    }
    const std::string audio_json = arr.dump();
    EM_ASM({
        var cb = Module["onUiAudio"];
        if (cb) cb(UTF8ToString($0), UTF8ToString($1));
    }, panel.c_str(), audio_json.c_str());
}

std::string WebUiPieceController::cursor_json() const {
    return cursor_info_json(cursor_).dump();
}

caliper_ui::UiFrameInput WebUiPieceController::frame_input(ImVec2 content_min, ImVec2 content_max, float dt) {
    caliper_ui::UiFrameInput input;
    input.bound_sources = bound_sources_;
    input.source_revision = source_revision_;
    input.panel_id = panel_id_;
    input.width = std::max(0.0f, content_max.x - content_min.x);
    input.height = std::max(0.0f, content_max.y - content_min.y);
    input.dt = (dt > 0.0f && std::isfinite(dt)) ? dt : (1.0f / 60.0f);
    input.frame = host_.frames_drawn();
    input.step = step_;
    input.viewer_only = true;
    input.can_evaluate = can_evaluate_;
    input.run_state = run_state_;
    input.states = states_.is_object() ? states_ : nlohmann::json::object();
    input.params = params_;
    input.series = series_;
    input.tensors = tensors_;
    input.raw_sources = raw_sources_;
    input.tables = tables_;
    input.resources = resources_;
    if (!cursor_.live) {
        input.step = cursor_.step;
        for (auto& source : input.bound_sources) {
            // An on-demand evaluation answers the present model, thus its reply is in range at any
            // cursor (source_gate.h), as in the app. A newest-only source is also in range.
            if (source.on_demand || source.no_history || !source.step || *source.step <= cursor_.step) continue;
            input.series.erase(source.slot);
            input.tensors.erase(source.slot);
            input.raw_sources.erase(source.slot);
            input.tables.erase(source.slot);
            input.resources.erase(source.slot);
            source.state = caliper::SourceState::pending;
            source.step.reset();
        }
        for (auto it = input.resources.begin(); it != input.resources.end();) {
            if (it->second.step > cursor_.step) it = input.resources.erase(it);
            else ++it;
        }
    }
    input.selections = selections_.is_object() ? selections_ : nlohmann::json::object();
    scene_host_.merge_key_masks(&key_spaces_);
    input.key_spaces = key_spaces_;
    for (auto& [sp, snap] : input.key_spaces) {
        if (!snap.hovered.has_value()) continue;
        const auto eit = hover_explicit_.find(sp);
        const bool is_explicit = (eit != hover_explicit_.end() && eit->second);
        if (!is_explicit) {
            input.prior_implicit_hovers[sp] = *snap.hovered;
            snap.hovered.reset();
        }
    }
    input.hovered = nullptr;
    if (hovered_.is_object()) {
        const std::string hsp = (hovered_.contains("space") && hovered_["space"].is_string())
            ? hovered_["space"].get<std::string>()
            : std::string("default");
        if (input.prior_implicit_hovers.count(hsp) == 0) {
            input.hovered = hovered_;
        }
    }
    input.picks_global_version = picks_global_version_;
    input.picks_next_seq = picks_next_seq_;
    input.cursor = cursor_;
    if (caliper_audio::enabled()) {
        input.audio = audio_;
        input.audio.enabled = true;
        if (!bound_sources_.empty()) {
            for (auto it = input.audio.clips.begin(); it != input.audio.clips.end();) {
                const bool bound = std::any_of(
                    input.bound_sources.begin(), input.bound_sources.end(),
                    [&slot = it->first](const caliper::BoundSource& bs) {
                        return bs.slot == slot && bs.state == caliper::SourceState::ready;
                    });
                if (!bound) it = input.audio.clips.erase(it);
                else ++it;
            }
        }
    }
    return input;
}

bool WebUiPieceController::draw(ImVec2 content_min, ImVec2 content_max, float dt, float pixel_scale,
                                std::vector<caliper_ui::UiStateWrite>* state_writes_out,
                                std::optional<caliper_ui::UiPickWrite>* pick_write_out,
                                std::vector<caliper_ui::UiCursorWrite>* cursor_writes_out,
                                std::vector<caliper_ui::UiAudioAction>* audio_actions_out) {
    if (state_writes_out) state_writes_out->clear();
    if (pick_write_out) pick_write_out->reset();
    if (cursor_writes_out) cursor_writes_out->clear();
    if (audio_actions_out) audio_actions_out->clear();
    if (!has_piece_) return false;
    if (content_max.x <= content_min.x || content_max.y <= content_min.y) {
        // A collapsed canvas keeps the current draw and takes no new snapshot.
        host_.draw(content_min, content_max, {}, {});
        return false;
    }

    const bool resuming = active_input_.has_value();
    if (!resuming) {
        active_input_ = frame_input(content_min, content_max, dt);
        scene_host_.set_key_spaces(&active_input_->key_spaces);
        scene_host_.set_pixel_scale(pixel_scale);
    }
    const auto look = caliper_ui::sternbild_ui_look();
    auto out = host_.draw(content_min, content_max, *active_input_, look);

    // An upload can defer the writes of a draw with complete sources. Promotion
    // keeps its private ImGui frame. A new draw, even a scan pass, advances it.
    auto& writes = out.state_writes;
    const bool may_defer = out.loading && out.source_gate.total > 0 && out.source_gate.complete();
    if (may_defer || (pending_states_ && !writes.empty())) {
        const caliper_ui::UiPieceContextScope piece(host_);
        const int frame = ImGui::GetFrameCount();
        if (pending_states_ && pending_states_->frame != frame) pending_states_.reset();
        if (may_defer && !pending_states_)
            pending_states_ = PendingStates{frame, std::move(active_input_->states)};
    }

    // Filter before the first local write so repeated writes see the same page input.
    if (!writes.empty() && (resuming || pending_states_)) {
        const auto& input = pending_states_ ? pending_states_->states : active_input_->states;
        const auto changed = [&](const caliper_ui::UiStateWrite& write) {
            const auto before = input.find(write.id);
            const auto now = states_.find(write.id);
            if (before == input.end()) return now != states_.end();
            return now == states_.end() || *before != *now;
        };
        writes.erase(std::remove_if(writes.begin(), writes.end(), changed), writes.end());
    }
    if (!out.loading) pending_states_.reset();

    if (out.running) {
        if (web_programs_ && (!activity_ || !activity_->running)) {
            // Include panels that the script might first use after a break.
            for (const auto& panel : web_programs_->panels()) {
                auto& feed = feeds_[panel];
                if (!feed) feed = std::make_unique<FrameFeed>(*web_programs_->feed(panel));
            }
            for (auto& [_, feed] : feeds_) feed->pinned = feed->live.snapshot();
        }
    } else {
        scene_host_.set_key_spaces(nullptr);
        active_input_.reset();
        for (auto& [_, feed] : feeds_) feed->pinned.reset();
    }
    if (out.running || out.stopped) {
        if (out.stopped && (!activity_ || !activity_->stopped)) {
            key_spaces_.clear();
            hover_explicit_.clear();
            hovered_ = nullptr;
            displayed_masks_.clear();
        }
        activity_ = std::move(out);
        const std::string prev = stats_json_;
        rebuild_stats(has_drawn_ ? &last_output_ : nullptr);
        return stats_json_ != prev;
    }
    activity_.reset();

    if (!out.state_writes.empty()) {
        if (!states_.is_object()) states_ = nlohmann::json::object();
        for (const auto& sw : out.state_writes) {
            states_[sw.id] = sw.value;
        }
        if (state_writes_out) {
            *state_writes_out = out.state_writes;
        }
    }

    auto same_pick_key_set = [](const caliper_ui::UiPickData& a, const caliper_ui::UiPickData& b) {
        if (a.key != b.key || a.keys != b.keys || a.index != b.index) return false;
        if (!a.key.has_value() && a.keys.empty() && !a.index.has_value()) {
            return a.entity == b.entity && a.row == b.row && a.column == b.column;
        }
        return true;
    };
    const std::string local_panel = !panel_id_.empty() ? panel_id_ : program_id_;
    auto apply_local_pick = [&](const caliper_ui::UiPickWrite& pw) {
        if (pw.clear) {
            if (pw.space.empty()) {
                bool any = false;
                for (auto& kv : key_spaces_) {
                    if (kv.second.selection.has_value() || kv.second.mask) {
                        kv.second.selection.reset();
                        kv.second.selection_gpu = false;
                        kv.second.selection_seq = ++picks_next_seq_;
                        ++kv.second.version;
                        any = true;
                    }
                }
                if (any) ++picks_global_version_;
                if (selections_.is_object()) selections_ = nlohmann::json::object();
            } else {
                if (const auto sit = key_spaces_.find(pw.space); sit != key_spaces_.end()) {
                    if (sit->second.selection.has_value() || sit->second.mask) {
                        if (sit->second.selection && sit->second.selection->panel.has_value() && selections_.is_object())
                            selections_.erase(*sit->second.selection->panel);
                        sit->second.selection.reset();
                        sit->second.selection_gpu = false;
                        sit->second.selection_seq = ++picks_next_seq_;
                        ++sit->second.version;
                        ++picks_global_version_;
                    }
                }
                if (selections_.is_object()) {
                    std::vector<std::string> to_erase;
                    for (const auto& [pid, val] : selections_.items()) {
                        if (!val.is_object()) continue;
                        const std::string sp = (val.contains("space") && val["space"].is_string())
                            ? val["space"].get<std::string>()
                            : std::string("default");
                        if (sp == pw.space) to_erase.push_back(pid);
                    }
                    for (const std::string& pid : to_erase) selections_.erase(pid);
                }
            }
        } else {
            const std::string sp = pw.space.empty() ? std::string("default") : pw.space;
            caliper_ui::UiPickData pk = caliper_ui::ui_pick_data_from_json(pw.fields);
            pk.space = sp;
            if (!pk.panel.has_value() || pk.panel->empty()) pk.panel = local_panel;
            caliper_ui::normalize_ui_pick_data(pk, sp);
            if (pk.key.has_value() && pk.keys.empty()) pk.keys.push_back(*pk.key);
            auto& snap = key_spaces_[sp];
            if (!snap.selection.has_value() || !same_pick_key_set(*snap.selection, pk) || snap.mask_selection_differs(pk)) {
                ++snap.version;
                ++picks_global_version_;
                snap.selection_seq = ++picks_next_seq_;
            }
            pk.version = snap.version;
            snap.selection = pk;
            snap.selection_gpu = pw.gpu_origin;
            if (!local_panel.empty()) {
                if (!selections_.is_object()) selections_ = nlohmann::json::object();
                selections_[local_panel] = caliper_ui::ui_pick_data_to_json(pk);
            }
        }
    };
    if (!out.pick_writes.empty()) {
        for (const auto& pw : out.pick_writes) apply_local_pick(pw);
        if (pick_write_out) *pick_write_out = out.pick_writes.back();
    } else if (out.pick_write.has_value()) {
        apply_local_pick(*out.pick_write);
        if (pick_write_out) *pick_write_out = out.pick_write;
    }

    if (out.error.ok()) {
        // Coalesce consecutive implicit hover writes per key space so overlapping keyed marks
        // apply only the topmost hit without oscillating version numbers.
        std::vector<const caliper_ui::UiHoverWrite*> ordered;
        ordered.reserve(out.hover_writes.size());
        for (const auto& hw : out.hover_writes) {
            if (!hw.explicit_write && !hw.clear) {
                const std::string sp = hw.space.empty() ? std::string("default") : hw.space;
                bool replaced = false;
                for (std::size_t j = ordered.size(); j > 0; --j) {
                    const caliper_ui::UiHoverWrite* prev = ordered[j - 1];
                    if (prev->explicit_write || prev->clear) break;
                    const std::string prev_sp = prev->space.empty() ? std::string("default") : prev->space;
                    if (prev_sp == sp) {
                        ordered[j - 1] = &hw;
                        replaced = true;
                        break;
                    }
                }
                if (!replaced) ordered.push_back(&hw);
            } else {
                ordered.push_back(&hw);
            }
        }

        std::vector<std::string> touched_spaces;
        for (const caliper_ui::UiHoverWrite* hwp : ordered) {
            const auto& hw = *hwp;
            if (hw.clear || !hw.pick.has_value()) {
                if (hw.space.empty()) {
                    bool any = false;
                    for (auto& kv : key_spaces_) {
                        if (kv.second.hovered.has_value() ||
                            (hw.explicit_write && kv.second.mask)) {
                            kv.second.hovered.reset();
                            kv.second.hover_seq = ++picks_next_seq_;
                            if (hw.explicit_write) kv.second.hover_gpu = false;
                            ++kv.second.version;
                            hover_explicit_[kv.first] = false;
                            any = true;
                        }
                    }
                    if (any) ++picks_global_version_;
                } else if (const auto sit = key_spaces_.find(hw.space); sit != key_spaces_.end()) {
                    if (sit->second.hovered.has_value() ||
                        (hw.explicit_write && sit->second.mask)) {
                        sit->second.hovered.reset();
                        sit->second.hover_seq = ++picks_next_seq_;
                        if (hw.explicit_write) sit->second.hover_gpu = false;
                        ++sit->second.version;
                        ++picks_global_version_;
                        hover_explicit_[hw.space] = false;
                    }
                }
            } else {
                const std::string sp = hw.space.empty() ? std::string("default") : hw.space;
                touched_spaces.push_back(sp);
                caliper_ui::UiPickData pk = *hw.pick;
                pk.space = sp;
                if (!pk.panel.has_value() || pk.panel->empty()) pk.panel = local_panel;
                caliper_ui::normalize_ui_pick_data(pk, sp);
                auto& snap = key_spaces_[sp];
                if (!snap.hovered.has_value() || !same_pick_key_set(*snap.hovered, pk) ||
                    (!pk.gpu_origin && snap.mask_hover_differs(pk))) {
                    ++snap.version;
                    ++picks_global_version_;
                    snap.hover_seq = ++picks_next_seq_;
                }
                pk.version = snap.version;
                snap.hover_gpu = pk.gpu_origin;
                snap.hovered = std::move(pk);
                hover_explicit_[sp] = hw.explicit_write;
            }
        }
        bool any_auto_clear = false;
        for (auto& kv : key_spaces_) {
            const auto eit = hover_explicit_.find(kv.first);
            const bool is_explicit = (eit != hover_explicit_.end() && eit->second);
            if (kv.second.hovered.has_value() && !is_explicit &&
                std::find(touched_spaces.begin(), touched_spaces.end(), kv.first) == touched_spaces.end()) {
                kv.second.hovered.reset();
                ++kv.second.version;
                any_auto_clear = true;
            }
        }
        if (any_auto_clear) ++picks_global_version_;
        hovered_ = out.hover_pick.has_value() ? caliper_ui::ui_pick_data_to_json(*out.hover_pick) : nlohmann::json(nullptr);
    }

    if (!out.cursor_writes.empty()) {
        const caliper_ui::UiCursorInfo before = cursor_;
        for (const auto& cw : out.cursor_writes) {
            apply_cursor_write(cursor_, cw);
        }
        const bool cursor_changed =
            cursor_.step != before.step || cursor_.live != before.live ||
            cursor_.playing != before.playing || cursor_.speed != before.speed;
        if (cursor_changed) {
            const std::int64_t eff_step = cursor_.live ? cursor_.latest : cursor_.step;
            if (cursor_.has_history || step_.has_value() || cursor_.step > 0 || cursor_.latest > 0) {
                step_ = eff_step;
            }
            if (web_programs_) {
                web_programs_->set_cursor(eff_step, cursor_.live);
            }
            if (cursor_writes_out) {
                *cursor_writes_out = out.cursor_writes;
            }
        }
    }

    // Viewer mode never forwards outbound commands to the host.
    out.commands.clear();

    // Audio playback stays local to the browser viewer and is kept separate
    // from out.commands; emit only when the frame finished completely so
    // suspended slices or failed frames never trigger audio actions.
    if (audio_actions_out && caliper_audio::enabled() &&
        out.error.ok() && !out.error_card && !out.partial_frame && out.frames > 0 &&
        !out.audio_actions.empty()) {
        *audio_actions_out = out.audio_actions;
    }

    last_output_ = std::move(out);
    ++rendered_frames_;
    has_drawn_ = true;

    const std::string prev = stats_json_;
    rebuild_stats(&last_output_);
    return stats_json_ != prev;
}

void WebUiPieceController::rebuild_stats(const caliper_ui::UiPanelDrawOutput* out) {
    nlohmann::json widgets = nlohmann::json::array();
    const auto* displayed = activity_ ? &*activity_ : out;
    if (displayed) {
        for (const auto& w : displayed->widgets) {
            widgets.push_back({
                {"kind", w.kind},
                {"label", w.label},
                {"rect", {w.rect[0], w.rect[1], w.rect[2], w.rect[3]}},
            });
        }
    }

    const caliper_ui::UiDiagnostic& diag = out ? out->error : host_.diagnostic();
    const bool error_card = out ? out->error_card : !diag.ok();
    const char* state_str = !has_piece_ ? "waiting" :
        activity_ ? (activity_->stopped ? "stopped" : "held") : error_card ? "error" :
        out && out->empty_state ? "empty" : out && out->loading ? "loading" : "ready";
    const std::uint64_t frames = out ? std::max(out->frames, rendered_frames_) : rendered_frames_;
    const std::string pick_key = !panel_id_.empty() ? panel_id_ : program_id_;
    nlohmann::json pick_value = nullptr;
    if (selections_.is_object() && !pick_key.empty()) {
        const auto pit = selections_.find(pick_key);
        if (pit != selections_.end()) pick_value = *pit;
    }

    nlohmann::json s = {
        {"id", program_id_},
        {"state", state_str},
        {"code", diag.code},
        {"message", diag.message},
        {"line", diag.line},
        {"frames", frames},
        {"memoryBytes", out ? out->memory_bytes : std::size_t(0)},
        {"widgetsDrawn", out ? out->widgets_drawn : std::size_t(0)},
        {"plotPointsDrawn", out ? out->plot_points_drawn : std::size_t(0)},
        {"canvasPrimitivesDrawn", out ? out->canvas_primitives_drawn : std::size_t(0)},
        {"sceneViewsDrawn", out ? out->scene_views_drawn : std::size_t(0)},
        {"commandsQueued", out ? out->commands.size() : std::size_t(0)},
        {"frameMs", out ? out->frame_ms : 0.0},
        {"slowFrame", out ? out->slow_frame : false},
        {"errorCard", error_card},
        {"canEvaluate", can_evaluate_},
        {"runState", run_state_ ? nlohmann::json(*run_state_) : nlohmann::json(nullptr)},
        {"sourcesReady", out ? out->source_gate.ready : 0},
        {"sourcesBound", out ? out->source_gate.total : 0},
        {"partialFrame", out && out->partial_frame},
        {"keptLastGoodFrame", displayed && displayed->kept_last_good_frame},
        {"heldMark", displayed && displayed->held_mark},
        {"elapsedMs", displayed ? displayed->elapsed_ms : 0.0},
        {"shownStep", out && out->shown_step ? nlohmann::json(*out->shown_step) : nlohmann::json(nullptr)},
        {"stateValues", states_.is_object() ? states_ : nlohmann::json::object()},
        {"cursorState", cursor_info_json(cursor_)},
        {"pickValue", std::move(pick_value)},
        {"selections", selections_.is_object() ? selections_ : nlohmann::json::object()},
        {"widgets", std::move(widgets)},
    };
    if (!activity_) {
        displayed_masks_.clear();
        if (const auto* masks = scene_host_.key_masks())
            for (const auto& [name, mask] : masks->spaces())
                displayed_masks_[name] = {{"version", mask.version}, {"snapshotVersion", mask.snapshot->version},
                    {"count", mask.snapshot->count}, {"convergenceFrames", mask.convergence_frames},
                    {"selectionVersion", mask.selection_version}};
    }
    s["pickMasks"] = displayed_masks_;
    stats_json_ = s.dump();
}

}  // namespace caliper_web
