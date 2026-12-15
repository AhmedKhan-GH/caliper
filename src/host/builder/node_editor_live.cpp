// node_editor_live.cpp: live telemetry snapshot capture over public
// caliper_builder::Session APIs and pure formatting helpers (node_editor_live.h).
#include "builder/node_editor_live.h"

#include <caliper_builder/catalog/catalog.h>
#include <caliper_builder/catalog/catalog_entry.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>

namespace caliper_host {

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

namespace {

std::string format_rate(double hz) {
    char buf[48];
    if (!std::isfinite(hz) || hz < 0.0) return {};
    if (hz >= 100.0) std::snprintf(buf, sizeof buf, "%.0f Hz", hz);
    else if (hz >= 10.0) std::snprintf(buf, sizeof buf, "%.0f Hz", std::round(hz));
    else if (hz >= 1.0) std::snprintf(buf, sizeof buf, "%.1f Hz", hz);
    else std::snprintf(buf, sizeof buf, "%.2f Hz", hz);
    return buf;
}

std::string format_ms(double ms) {
    char buf[48];
    if (!std::isfinite(ms) || ms < 0.0) return {};
    if (ms >= 100.0) std::snprintf(buf, sizeof buf, "%.0f ms", ms);
    else if (ms >= 10.0) std::snprintf(buf, sizeof buf, "%.1f ms", ms);
    else std::snprintf(buf, sizeof buf, "%.2f ms", ms);
    return buf;
}

std::string format_number(double v) {
    char buf[64];
    if (!std::isfinite(v)) return "nan";
    if (std::fabs(v - std::round(v)) < 1e-9 && std::fabs(v) < 1e15) {
        std::snprintf(buf, sizeof buf, "%.0f", v == 0.0 ? 0.0 : v);
    } else {
        std::snprintf(buf, sizeof buf, "%.4g", v);
    }
    return buf;
}

std::string format_program_diag(const cb::ProgramError& diag, const std::string& where = {}) {
    std::string out;
    if (!diag.code.empty()) out = diag.code;
    if (!diag.message.empty()) {
        if (!out.empty()) out += ": ";
        out += diag.message;
    }
    if (diag.line > 0) {
        out += " (line " + std::to_string(diag.line);
        if (diag.column > 0) out += ":" + std::to_string(diag.column);
        out += ")";
    }
    if (!where.empty()) {
        out += " [" + where + "]";
    }
    return out;
}

void push_unique(std::vector<std::string>& dst, const std::string& item) {
    if (item.empty()) return;
    if (std::find(dst.begin(), dst.end(), item) == dst.end()) dst.push_back(item);
}

LiveCatalogInfo make_catalog_info(const cb::CatalogEntry& entry) {
    LiveCatalogInfo info;
    info.id = entry.id;
    info.kind = cb::catalog_kind_name(entry.kind);
    info.present = true;
    if (entry.dtype) info.dtype = cb::catalog_dtype_name(*entry.dtype);
    if (entry.shape) info.shape = *entry.shape;
    info.rows = entry.rows;
    if (entry.columns) info.columns = entry.columns->size();
    info.rate_hz = entry.rate_hz;
    info.bytes = entry.bytes;
    info.warnings = entry.warnings;
    info.active = (entry.kind == cb::CatalogKind::live) || (entry.rate_hz && *entry.rate_hz > 0.0);
    return info;
}

void collect_blueprint_catalog_ids(const blueprint::Blueprint& bp, std::set<std::string>& out) {
    for (const auto& s : bp.sources) {
        if (s.catalog && !s.catalog->empty()) out.insert(*s.catalog);
    }
    for (const auto& p : bp.programs) {
        for (const auto& in : p.inputs) {
            if (!in.source.empty()) out.insert(in.source);
        }
        for (const auto& [slot, target] : p.bind) {
            (void)slot;
            if (!target.empty() && target.rfind("program:", 0) != 0) out.insert(target);
        }
    }
    for (const auto& p : bp.panels) {
        const auto it = p.bind.find(blueprint::kSceneSlot);
        if (it != p.bind.end()) {
            for (const auto& b : it->second.bindings) {
                if (b.rfind("live:", 0) == 0) out.insert(b);
            }
        }
    }
}

void ingest_program_status(std::map<std::string, LiveProgramInfo>& out, const cb::ProgramStatus& st, bool is_draw_host) {
    if (st.id.empty()) return;
    LiveProgramInfo& info = out[st.id];
    if (info.id.empty()) info.id = st.id;
    if (info.kind.empty() && !st.kind.empty()) info.kind = st.kind;
    if (info.host.empty() || info.host == "none") {
        if (!st.host.empty()) info.host = st.host;
        else if (is_draw_host) info.host = "viewer";
    }

    if (!is_draw_host) {
        if (!st.state.empty()) info.state = st.state;
        if (st.last_pass_ms) info.frame_ms = st.last_pass_ms;
        if (st.passes_per_s) info.passes_per_s = st.passes_per_s;
        if (st.every) info.every = st.every;
        if (st.last_step) info.last_step = st.last_step;
        info.runs = std::max(info.runs, st.runs);
        if (st.warning) push_unique(info.warnings, format_program_diag(*st.warning));
        if (st.error) {
            info.error = format_program_diag(*st.error);
        } else if (st.last_failure && (st.state == "failed" || st.state == "stopped" || st.state == "refused")) {
            info.error = format_program_diag(*st.last_failure);
        }
    }

    if (st.draw) {
        const cb::DrawStatus& d = *st.draw;
        info.draw_state = d.state;
        if (info.state.empty() || info.state == "waiting") info.state = d.state;
        if (d.frame_ms && (!info.frame_ms || is_draw_host)) info.frame_ms = d.frame_ms;
        if (d.resource_step && !info.last_step) info.last_step = d.resource_step;
        if (d.warning) push_unique(info.warnings, format_program_diag(*d.warning, d.warning_where));
        if (d.error && info.error.empty()) info.error = format_program_diag(*d.error, d.error_where);
    } else if (is_draw_host) {
        if (!st.state.empty()) {
            info.draw_state = st.state;
            if (info.state.empty() || info.state == "waiting") info.state = st.state;
        }
        if (st.warning) push_unique(info.warnings, format_program_diag(*st.warning));
        if (st.error && info.error.empty()) info.error = format_program_diag(*st.error);
    }
}

}  // namespace

std::string LiveProgramInfo::effective_state() const {
    if (has_error()) {
        if (state == "refused" || draw_state == "refused") return "refused";
        if (state == "stopped" || draw_state == "stopped") return "stopped";
        return "failed";
    }
    if (state == "running" || draw_state == "running") return "running";
    if (state == "ready" || draw_state == "ready") return "ready";
    if (state == "compiled" || draw_state == "compiled") return "compiled";
    if (state == "review" || draw_state == "review") return "review";
    if (!state.empty()) return state;
    if (!draw_state.empty()) return draw_state;
    return "waiting";
}

std::size_t NodeEditorLiveSnapshot::active_stream_count() const {
    std::size_t n = 0;
    for (const auto& [cid, info] : catalog) {
        (void)cid;
        if (info.present && info.active) ++n;
    }
    return n;
}

bool NodeEditorLiveSnapshot::has_live_activity() const {
    if (cursor.has_steps) return true;
    if (active_stream_count() > 0) return true;
    if (run_attached && run_state != "none") return true;
    return false;
}

NodeEditorLiveSnapshot capture_node_editor_live_snapshot(cb::Session& session,
                                                         NodeEditorLiveCatalogCache* catalog_cache) {
    NodeEditorLiveSnapshot snap;
    snap.attached = true;

    const std::optional<cb::OpenBlueprint> open = session.open_blueprint();

    // 1. Live Step Cursor & kept history (Session::history())
    const cb::StepHistory& history = session.history();
    const cb::CursorState cs = history.cursor();
    const std::vector<std::int64_t> kept_steps = history.kept_steps();
    const std::vector<cb::KeptSource> kept_sources = history.kept();

    snap.cursor.step = cs.step;
    snap.cursor.first = cs.first;
    snap.cursor.latest = cs.latest;
    snap.cursor.live = cs.live;
    snap.cursor.playing = cs.playing;
    snap.cursor.kept_step_count = kept_steps.size();
    bool any_source_steps = false;
    for (const auto& ks : kept_sources) {
        LiveSourceHistoryInfo hi;
        hi.id = ks.id;
        hi.first = ks.first;
        hi.last = ks.last;
        hi.steps = ks.steps;
        hi.requested = ks.requested;
        hi.bytes = ks.bytes;
        hi.note = ks.note;
        if (ks.steps > 0) any_source_steps = true;
        snap.source_history[ks.id] = std::move(hi);
    }
    snap.cursor.has_steps = !kept_steps.empty() || any_source_steps;

    // 2. Live Catalog Metadata (Session::catalog())
    const cb::Catalog& catalog = session.catalog();
    cb::CatalogFilter live_filter;
    live_filter.kind = cb::CatalogKind::live;
    live_filter.limit = cb::CatalogSampleLimits::max_list;
    const cb::CatalogMergedList live_list = catalog.list(live_filter);
    for (const auto& entry : live_list.entries) {
        snap.catalog[entry.id] = make_catalog_info(entry);
    }

    if (open) {
        if (catalog_cache) {
            const std::uint64_t cat_rev = catalog.revision();
            if (!catalog_cache->valid || catalog_cache->catalog_revision != cat_rev ||
                catalog_cache->document_id != open->document_id || catalog_cache->blueprint_text != open->text) {
                catalog_cache->valid = true;
                catalog_cache->catalog_revision = cat_rev;
                catalog_cache->document_id = open->document_id;
                catalog_cache->blueprint_text = open->text;
                catalog_cache->described.clear();
            }
        }

        std::set<std::string> referenced;
        collect_blueprint_catalog_ids(open->blueprint, referenced);
        for (const auto& cid : referenced) {
            if (snap.catalog.count(cid) != 0) continue;
            const bool is_live_id = cid.rfind("live:", 0) == 0;
            // Unannounced live: views are absent from the complete live_list; skip
            // catalog.describe() so LoaderCatalogProvider never queries DuckDB for them.
            if (is_live_id && !live_list.truncated) continue;
            if (!is_live_id && catalog_cache) {
                const auto cached_it = catalog_cache->described.find(cid);
                if (cached_it != catalog_cache->described.end()) {
                    if (cached_it->second) snap.catalog[cid] = *cached_it->second;
                    continue;
                }
                const cb::CatalogDescribeResult desc = catalog.describe(cid);
                std::optional<LiveCatalogInfo> cached_entry;
                if (!desc.error && desc.entry) {
                    cached_entry = make_catalog_info(*desc.entry);
                    snap.catalog[cid] = *cached_entry;
                }
                catalog_cache->described.emplace(cid, std::move(cached_entry));
                continue;
            }
            const cb::CatalogDescribeResult desc = catalog.describe(cid);
            if (!desc.error && desc.entry) {
                snap.catalog[cid] = make_catalog_info(*desc.entry);
            }
        }

        // 3. Live Runtime State & Control Values (Session::values())
        const cb::ValueStore& values = session.values();
        for (const auto& st : open->blueprint.states) {
            blueprint::Reference ref;
            ref.kind = blueprint::Reference::Kind::state;
            ref.target = st.id;
            snap.state_values[st.id] = values.value(ref);
        }
        for (const auto& ctl : open->blueprint.controls) {
            const json cv = values.control_value(ctl.id);
            if (!cv.is_null()) snap.control_values[ctl.id] = cv;
        }
    } else if (catalog_cache) {
        catalog_cache->clear();
    }

    // 4. Live GPU Program, Piece, and Operator Status (Session::program_host(), Session::draw_host())
    if (cb::ProgramHost* ph = session.program_host()) {
        for (const auto& st : ph->status()) {
            ingest_program_status(snap.programs, st, false);
        }
    }
    if (cb::DrawStatusHost* dh = session.draw_host()) {
        for (const auto& st : dh->status()) {
            ingest_program_status(snap.programs, st, true);
        }
    }

    // Optional attached run state from public Session::run_control()
    if (cb::RunControl* rc = session.run_control()) {
        const cb::RunState rs = rc->state();
        snap.run_attached = rs.attached;
        snap.run_state = rs.state;
    }

    return snap;
}

std::string format_live_bytes(std::uint64_t bytes) {
    char buf[48];
    if (bytes < 1024u) {
        std::snprintf(buf, sizeof buf, "%llu B", static_cast<unsigned long long>(bytes));
    } else if (bytes < (1024u * 1024u)) {
        std::snprintf(buf, sizeof buf, "%.1f KiB", static_cast<double>(bytes) / 1024.0);
    } else if (bytes < (1024ull * 1024ull * 1024ull)) {
        std::snprintf(buf, sizeof buf, "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else {
        std::snprintf(buf, sizeof buf, "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    return buf;
}

std::string format_live_catalog_badge(const LiveCatalogInfo& info) {
    if (!info.present) return {};
    std::string out;
    if (!info.dtype.empty()) {
        out += info.dtype;
        if (!info.shape.empty()) {
            out += " [";
            for (std::size_t i = 0; i < info.shape.size(); ++i) {
                if (i) out += ", ";
                out += std::to_string(info.shape[i]);
            }
            out += "]";
        } else {
            out += " []";
        }
    } else if (info.columns > 0 || info.rows.has_value()) {
        if (info.rows) {
            out += std::to_string(*info.rows) + " \xC3\x97 " + std::to_string(info.columns);
        } else {
            out += std::to_string(info.columns) + (info.columns == 1 ? " col" : " cols");
        }
    } else if (!info.kind.empty()) {
        out = info.kind;
    }

    if (info.rate_hz && *info.rate_hz > 0.0) {
        const std::string rate = format_rate(*info.rate_hz);
        if (!rate.empty()) {
            if (!out.empty()) out += " \xC2\xB7 ";
            out += rate;
        }
    }
    return out;
}

std::string format_live_catalog_tooltip(const LiveCatalogInfo& info) {
    if (!info.present) return {};
    std::ostringstream os;
    os << "Live catalog: " << info.id;
    const std::string badge = format_live_catalog_badge(info);
    if (!badge.empty()) os << "\n" << badge;
    if (info.bytes) os << " \xC2\xB7 " << format_live_bytes(*info.bytes);
    if (!info.warnings.empty()) {
        os << "\nWarnings:";
        for (const auto& w : info.warnings) os << "\n- " << w;
    }
    return os.str();
}

std::string format_live_cursor_badge(const LiveCursorInfo& cursor, std::size_t active_streams) {
    if (cursor.has_steps) {
        if (cursor.live) {
            return "LIVE \xC2\xB7 step " + std::to_string(cursor.step);
        }
        return "HELD \xC2\xB7 step " + std::to_string(cursor.step) + " / " + std::to_string(cursor.latest);
    }
    if (active_streams > 0) {
        return "LIVE \xC2\xB7 " + std::to_string(active_streams) + (active_streams == 1 ? " stream" : " streams");
    }
    return {};
}

std::string format_live_state_value(const json& value) {
    if (value.is_null()) return "null";
    if (value.is_boolean()) return value.get<bool>() ? "true" : "false";
    if (value.is_number_integer()) return std::to_string(value.get<std::int64_t>());
    if (value.is_number_unsigned()) return std::to_string(value.get<std::uint64_t>());
    if (value.is_number_float()) return format_number(value.get<double>());
    if (value.is_string()) return value.get<std::string>();
    if (value.is_array()) {
        if (value.size() == 2 && value[0].is_number() && value[1].is_number()) {
            return "[" + format_number(value[0].get<double>()) + ", " + format_number(value[1].get<double>()) + "]";
        }
        if (value.size() <= 3) {
            std::string out = "[";
            for (std::size_t i = 0; i < value.size(); ++i) {
                if (i) out += ", ";
                out += format_live_state_value(value[i]);
            }
            out += "]";
            return out;
        }
        return "[" + std::to_string(value.size()) + " items]";
    }
    return "{...}";
}

std::string format_live_program_badge(const LiveProgramInfo& info) {
    const std::string eff = info.effective_state();
    if (info.has_error()) {
        return "ERR \xC2\xB7 " + eff;
    }
    if (info.has_warning()) {
        std::string label = "WARN";
        if (info.frame_ms) {
            const std::string ms = format_ms(*info.frame_ms);
            if (!ms.empty()) label += " \xC2\xB7 " + ms;
        } else if (!info.warnings.empty()) {
            const std::string& w = info.warnings.front();
            const std::size_t colon = w.find(':');
            std::string code = colon == std::string::npos ? w : w.substr(0, colon);
            if (code.rfind("program.", 0) == 0) code = code.substr(8);
            if (!code.empty()) label += " \xC2\xB7 " + code;
        }
        return label;
    }
    std::string out = eff;
    if (info.is_running()) {
        if (info.frame_ms) {
            const std::string ms = format_ms(*info.frame_ms);
            if (!ms.empty()) out += " \xC2\xB7 " + ms;
        } else if (info.passes_per_s && *info.passes_per_s > 0.0) {
            const std::string hz = format_rate(*info.passes_per_s);
            if (!hz.empty()) out += " \xC2\xB7 " + hz;
        } else if (info.every && *info.every > 0) {
            out += " \xC2\xB7 1/" + std::to_string(*info.every);
        }
    }
    return out;
}

std::string format_live_program_tooltip(const LiveProgramInfo& info) {
    std::ostringstream os;
    os << "Program: " << info.id << " (" << info.effective_state() << ")";
    if (!info.host.empty() && info.host != "none") os << "\nHost: " << info.host;
    if (!info.draw_state.empty() && info.draw_state != info.state) os << "\nDraw: " << info.draw_state;
    if (info.frame_ms) os << "\nFrame/Pass: " << format_ms(*info.frame_ms);
    if (info.passes_per_s && *info.passes_per_s > 0.0) os << "\nCadence: " << format_rate(*info.passes_per_s);
    if (info.every && *info.every > 0) os << "\nEvery: " << *info.every << " steps";
    if (info.last_step) os << "\nLast step: " << *info.last_step;
    if (info.runs > 0) os << "\nRuns: " << info.runs;
    if (!info.warnings.empty()) {
        os << "\nWarnings:";
        for (const auto& w : info.warnings) os << "\n- " << w;
    }
    if (!info.error.empty()) {
        os << "\nError: " << info.error;
    }
    return os.str();
}

double compute_live_number_step(std::optional<double> min_val, std::optional<double> max_val,
                                std::optional<double> explicit_step) {
    if (explicit_step && std::isfinite(*explicit_step) && *explicit_step > 0.0) {
        return *explicit_step;
    }
    if (min_val && max_val && std::isfinite(*min_val) && std::isfinite(*max_val) && *max_val > *min_val) {
        const double span = *max_val - *min_val;
        const double raw = std::isfinite(span) ? (span / 10.0) : ((*max_val / 10.0) - (*min_val / 10.0));
        if (std::isfinite(raw) && raw > 0.0) {
            const double p10 = std::pow(10.0, std::floor(std::log10(raw)));
            const double norm = raw / p10;
            double nice = 1.0;
            if (norm >= 5.0) nice = 5.0;
            else if (norm >= 2.0) nice = 2.0;
            const double step = nice * p10;
            if (std::isfinite(step) && step > 0.0) return step;
        }
    }
    return 1.0;
}

LiveNumericStepInfo inspect_live_numeric_step(bool is_int, const json& cur_val, std::optional<double> min_val,
                                              std::optional<double> max_val, std::optional<double> explicit_step) {
    LiveNumericStepInfo info;
    if (!cur_val.is_number()) return info;
    const double cur_d = cur_val.get<double>();
    if (!std::isfinite(cur_d)) return info;
    if (min_val && !std::isfinite(*min_val)) return info;
    if (max_val && !std::isfinite(*max_val)) return info;
    if (min_val && max_val && *min_val > *max_val) return info;
    if (explicit_step && (!std::isfinite(*explicit_step) || *explicit_step <= 0.0)) return info;

    if (is_int) {
        constexpr double kSafeMinD = static_cast<double>(kLiveSafeIntMin);
        constexpr double kSafeMaxD = static_cast<double>(kLiveSafeIntMax);

        std::int64_t lo_i = kLiveSafeIntMin;
        if (min_val) {
            if (*min_val > kSafeMaxD) return info;
            const double lo_d = std::max(kSafeMinD, std::ceil(*min_val));
            if (!std::isfinite(lo_d) || lo_d > kSafeMaxD) return info;
            lo_i = static_cast<std::int64_t>(lo_d);
        }

        std::int64_t hi_i = kLiveSafeIntMax;
        if (max_val) {
            if (*max_val < kSafeMinD) return info;
            const double hi_d = std::min(kSafeMaxD, std::floor(*max_val));
            if (!std::isfinite(hi_d) || hi_d < kSafeMinD) return info;
            hi_i = static_cast<std::int64_t>(hi_d);
        }

        if (lo_i > hi_i) return info;

        double step_d = 1.0;
        if (explicit_step) {
            step_d = std::max(1.0, std::round(*explicit_step));
            if (!std::isfinite(step_d) || step_d <= 0.0) return info;
        }

        const double dec_candidate = cur_d - step_d;
        const double inc_candidate = cur_d + step_d;
        info.valid = true;
        info.step = step_d;
        info.int_min = lo_i;
        info.int_max = hi_i;
        info.can_dec = std::isfinite(dec_candidate) && cur_d > static_cast<double>(lo_i);
        info.can_inc = std::isfinite(inc_candidate) && cur_d < static_cast<double>(hi_i);
        return info;
    }

    const double step_d = compute_live_number_step(min_val, max_val, explicit_step);
    if (!std::isfinite(step_d) || step_d <= 0.0) return info;

    const double dec_candidate = cur_d - step_d;
    const double inc_candidate = cur_d + step_d;
    const double tol = std::min(1e-12, step_d * 1e-6);
    info.valid = true;
    info.step = step_d;
    info.can_dec = std::isfinite(dec_candidate) && (!min_val || cur_d > *min_val + tol);
    info.can_inc = std::isfinite(inc_candidate) && (!max_val || cur_d < *max_val - tol);
    return info;
}

std::optional<json> step_live_numeric_value(bool is_int, const json& cur_val, std::optional<double> min_val,
                                            std::optional<double> max_val, std::optional<double> explicit_step,
                                            int delta_sign) {
    if (delta_sign == 0) return std::nullopt;
    const LiveNumericStepInfo info = inspect_live_numeric_step(is_int, cur_val, min_val, max_val, explicit_step);
    if (!info.valid) return std::nullopt;

    const double cur_d = cur_val.get<double>();
    double next_d = cur_d + (delta_sign > 0 ? info.step : -info.step);
    if (!std::isfinite(next_d)) return std::nullopt;

    if (is_int) {
        if (!info.int_min || !info.int_max || *info.int_min > *info.int_max) return std::nullopt;
        const double lo_d = static_cast<double>(*info.int_min);
        const double hi_d = static_cast<double>(*info.int_max);
        next_d = std::clamp(next_d, lo_d, hi_d);
        next_d = std::round(next_d);
        next_d = std::clamp(next_d, lo_d, hi_d);
        if (!std::isfinite(next_d)) return std::nullopt;
        return json(static_cast<std::int64_t>(next_d));
    }

    if (min_val) next_d = std::max(next_d, *min_val);
    if (max_val) next_d = std::min(next_d, *max_val);
    if (!std::isfinite(next_d)) return std::nullopt;
    if (std::fabs(next_d) < 1e-12 && (!min_val || *min_val <= 0.0) && (!max_val || *max_val >= 0.0)) {
        next_d = 0.0;
    }
    return json(next_d);
}

}  // namespace caliper_host
