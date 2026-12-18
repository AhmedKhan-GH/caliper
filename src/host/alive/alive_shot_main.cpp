// caliper-alive-shot: offscreen Metal/Vulkan screenshot tool rendering all eight
// live-interface and launch-log scenarios in Sternbild workstation chrome.
// Opens zero visible windows and writes PNGs atomically.
#include "alive/alive_ui.h"

#include "blueprint_runtime/blueprint_offscreen.h"
#include "export_service.h"
#include "live/live_source.h"
#include "metrics_store.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace caliper_alive;
using namespace caliper_host;
using nlohmann::json;

namespace {

constexpr std::int64_t kNsPerSec = 1'000'000'000LL;
constexpr std::int64_t kBaseWallNs = 1'765'000'100'000'000'000LL;
constexpr std::int64_t kBaseMonoNs = 10'000'000'000LL;

struct ScenarioDef {
    const char* name;
    const char* filename;
};

constexpr ScenarioDef kScenarios[] = {
    {"heartbeat-live", "01-heartbeat-and-sparkline-live.png"},
    {"connection-routes", "02-connection-routes.png"},
    {"freshness", "03-freshness-active-vs-stalled.png"},
    {"tab-activity", "04-tab-activity-and-loss.png"},
    {"agent-presence", "05-agent-presence.png"},
    {"launch-first-macos", "06-launch-log-first-launch-macos.png"},
    {"launch-details", "07-launch-log-details-open.png"},
    {"reason-lines", "08-view-loading-reason-lines.png"},
};

std::string canonical_scenario(const std::string& raw) {
    if (raw == "overview") return "heartbeat-live";
    return raw;
}

bool is_known_scenario(const std::string& name) {
    for (const auto& s : kScenarios) {
        if (name == s.name) return true;
    }
    return false;
}

int usage(const char* why) {
    std::fprintf(stderr,
                 "caliper-alive-shot: %s\n"
                 "usage:\n"
                 "  caliper-alive-shot --scenario NAME --out FILE [--size WxH] [--frames N]\n"
                 "  caliper-alive-shot --all-dir DIR [--size WxH] [--frames N]\n"
                 "scenarios: overview, heartbeat-live, connection-routes, freshness, tab-activity,\n"
                 "           agent-presence, launch-first-macos, launch-details, reason-lines\n",
                 why);
    return 2;
}

int fail(const std::string& msg) {
    std::fprintf(stderr, "caliper-alive-shot: %s\n", msg.c_str());
    return 1;
}

void draw_box(ImDrawList* dl, const ImRect& bb, ImU32 c) {
    const float x0 = std::floor(bb.Min.x);
    const float y0 = std::floor(bb.Min.y);
    const float x1 = std::floor(bb.Max.x);
    const float y1 = std::floor(bb.Max.y);
    sternbild::rule_h(dl, x0, x1, y0, c);
    sternbild::rule_h(dl, x0, x1, y1 - 1.0f, c);
    sternbild::rule_v(dl, x0, y0 + 1.0f, y1 - 1.0f, c);
    sternbild::rule_v(dl, x1 - 1.0f, y0 + 1.0f, y1 - 1.0f, c);
}

void draw_pane_header_bar(ImDrawList* dl,
                          const ImRect& hdr,
                          const char* title,
                          const char* subtitle,
                          bool focused,
                          const ViewFreshness* freshness = nullptr) {
    dl->PushClipRect(hdr.Min, hdr.Max, true);
    dl->AddRectFilled(hdr.Min, hdr.Max, focused ? sternbild::col::selection_surface : sternbild::col::plate);
    sternbild::rule_h(dl, hdr.Min.x, hdr.Max.x, hdr.Max.y - 1.0f,
                      focused ? sternbild::col::focus_indicator : sternbild::col::rule);

    ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
    ImFont* ui = ImGui::GetFont();
    const float sz = ImGui::GetFontSize();
    const float tracking = sternbild::metric::tracking * sz;
    std::string upper(title ? title : "");
    for (char& ch : upper) {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    }
    const float y = std::floor(hdr.Min.y + (hdr.GetHeight() - 1.0f - sz) * 0.5f);
    float x = std::floor(hdr.Min.x + 12.0f);
    sternbild::text_tracked(dl, ui, sz, ImVec2(x, y), sternbild::col::parchment, upper.c_str(), tracking);
    x += sternbild::text_tracked_width(ui, sz, upper.c_str(), tracking) + 10.0f;
    const std::string clean_subtitle = subtitle ? sanitize_view_header_info(subtitle) : std::string();
    if (!clean_subtitle.empty()) {
        dl->AddText(ui, sz, ImVec2(std::floor(x), y), sternbild::col::secondary, clean_subtitle.c_str());
    }
    ImGui::PopFont();

    if (freshness && freshness->has_data) {
        draw_view_freshness_in_header(dl, hdr, *freshness, 12.0f);
    }
    dl->PopClipRect();
}

// Deterministic synthetic 2D class-separation scatter in Sternbild data pigments.
void draw_class_separation_plot(ImDrawList* dl, const ImRect& body, int step_seed) {
    const float pad = 14.0f;
    const ImRect well(ImVec2(std::floor(body.Min.x + pad), std::floor(body.Min.y + pad)),
                      ImVec2(std::floor(body.Max.x - pad), std::floor(body.Max.y - pad)));
    if (well.GetWidth() < 40.0f || well.GetHeight() < 40.0f) return;

    dl->PushClipRect(well.Min, well.Max, true);
    dl->AddRectFilled(well.Min, well.Max, sternbild::col::deep);
    draw_box(dl, well, sternbild::col::rule);

    // Subtle 1 px grid rules.
    for (int i = 1; i <= 3; ++i) {
        const float gx = std::floor(well.Min.x + well.GetWidth() * (static_cast<float>(i) * 0.25f));
        const float gy = std::floor(well.Min.y + well.GetHeight() * (static_cast<float>(i) * 0.25f));
        sternbild::rule_v(dl, gx, well.Min.y + 1.0f, well.Max.y - 1.0f, sternbild::col::rule_faint);
        sternbild::rule_h(dl, well.Min.x + 1.0f, well.Max.x - 1.0f, gy, sternbild::col::rule_faint);
    }

    const ImU32 palette[5] = {
        sternbild::col::vehicle,
        sternbild::col::dog,
        sternbild::col::bird,
        sternbild::col::cat,
        sternbild::col::other,
    };
    const ImVec2 centers[5] = {
        ImVec2(0.24f, 0.28f),
        ImVec2(0.73f, 0.26f),
        ImVec2(0.50f, 0.54f),
        ImVec2(0.27f, 0.76f),
        ImVec2(0.76f, 0.74f),
    };

    for (int c = 0; c < 5; ++c) {
        for (int i = 0; i < 24; ++i) {
            const float angle = static_cast<float>(i) * 0.71f + static_cast<float>(c) * 1.3f +
                                static_cast<float>(step_seed % 17) * 0.03f;
            const float rad = 0.025f + 0.085f * std::fmod(static_cast<float>((i * 13 + c * 7) % 19) / 19.0f, 1.0f);
            const float u = std::clamp(centers[c].x + std::cos(angle) * rad, 0.05f, 0.95f);
            const float v = std::clamp(centers[c].y + std::sin(angle) * rad, 0.06f, 0.94f);
            const ImVec2 pt(well.Min.x + u * well.GetWidth(), well.Min.y + v * well.GetHeight());
            dl->AddCircleFilled(pt, 3.0f, palette[c], 10);
        }
    }

    // Highlight one selected probe point with Sternbild open star.
    const ImVec2 star_pt(well.Min.x + 0.52f * well.GetWidth(), well.Min.y + 0.51f * well.GetHeight());
    sternbild::open_star(dl, star_pt, 8.5f, sternbild::col::plot_highlight, sternbild::col::deep);
    dl->PopClipRect();
}

// Loss curve plot backed directly by SparklineModel vertices from MetricsStore.
void draw_loss_curve_plot(ImDrawList* dl, const ImRect& body, const SparklineModel& model) {
    const float pad = 14.0f;
    const ImRect well(ImVec2(std::floor(body.Min.x + pad), std::floor(body.Min.y + pad)),
                      ImVec2(std::floor(body.Max.x - pad), std::floor(body.Max.y - pad)));
    if (well.GetWidth() < 40.0f || well.GetHeight() < 40.0f) return;

    dl->PushClipRect(well.Min, well.Max, true);
    dl->AddRectFilled(well.Min, well.Max, sternbild::col::deep);
    draw_box(dl, well, sternbild::col::rule);

    for (int i = 1; i <= 3; ++i) {
        const float gy = std::floor(well.Min.y + well.GetHeight() * (static_cast<float>(i) * 0.25f));
        sternbild::rule_h(dl, well.Min.x + 1.0f, well.Max.x - 1.0f, gy, sternbild::col::rule_faint);
    }

    const float inset_x = 18.0f;
    const float inset_y = 22.0f;
    const float iw = std::max(1.0f, well.GetWidth() - 2.0f * inset_x);
    const float ih = std::max(1.0f, well.GetHeight() - 2.0f * inset_y);

    std::vector<ImVec2> seg;
    seg.reserve(model.vertices.size());
    ImVec2 last_pt(well.Min.x + inset_x, well.Min.y + inset_y + ih * 0.5f);
    for (const SparklineVertex& v : model.vertices) {
        if (v.segment_break) {
            if (seg.size() >= 2) {
                dl->AddPolyline(seg.data(), static_cast<int>(seg.size()), sternbild::col::plot_highlight,
                                ImDrawFlags_None, 2.0f);
            } else if (seg.size() == 1) {
                dl->AddCircleFilled(seg[0], 2.5f, sternbild::col::plot_highlight, 8);
            }
            seg.clear();
        }
        last_pt = ImVec2(well.Min.x + inset_x + v.norm_x * iw,
                         well.Min.y + inset_y + (1.0f - v.norm_y) * ih);
        seg.push_back(last_pt);
    }
    if (seg.size() >= 2) {
        dl->AddPolyline(seg.data(), static_cast<int>(seg.size()), sternbild::col::plot_highlight,
                        ImDrawFlags_None, 2.0f);
    }
    if (!model.vertices.empty()) {
        dl->AddCircleFilled(last_pt, 4.0f, sternbild::col::plot_highlight, 12);
    }

    ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
    const ImVec2 ro_sz = ImGui::CalcTextSize(model.readout_text.c_str());
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(std::floor(well.Max.x - ro_sz.x - 12.0f), well.Min.y + 8.0f),
                sternbild::col::parchment, model.readout_text.c_str());
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(well.Min.x + 12.0f, well.Max.y - ImGui::GetFontSize() - 6.0f),
                sternbild::col::secondary, model.tooltip_text.c_str());
    ImGui::PopFont();
    dl->PopClipRect();
}

// Probe activation heatmap grid (for stalled step 90 panel in freshness scenario).
void draw_probe_heatmap(ImDrawList* dl, const ImRect& body, int step_val) {
    const float pad = 14.0f;
    const ImRect well(ImVec2(std::floor(body.Min.x + pad), std::floor(body.Min.y + pad)),
                      ImVec2(std::floor(body.Max.x - pad), std::floor(body.Max.y - pad)));
    if (well.GetWidth() < 40.0f || well.GetHeight() < 40.0f) return;

    dl->PushClipRect(well.Min, well.Max, true);
    dl->AddRectFilled(well.Min, well.Max, sternbild::col::deep);
    draw_box(dl, well, sternbild::col::rule);

    const int cols = 12;
    const int rows = 8;
    const float cell_w = (well.GetWidth() - 24.0f) / static_cast<float>(cols);
    const float cell_h = (well.GetHeight() - 42.0f) / static_cast<float>(rows);
    const float x0 = well.Min.x + 12.0f;
    const float y0 = well.Min.y + 12.0f;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float val = 0.5f + 0.5f * std::sin(static_cast<float>(r * 3 + c * 5 + step_val) * 0.41f);
            const int alpha = std::clamp(static_cast<int>(std::lround(40.0f + val * 185.0f)), 40, 225);
            const ImU32 tint = (val > 0.68f) ? sternbild::with_alpha(sternbild::col::plot_highlight, alpha)
                                             : sternbild::with_alpha(sternbild::col::live_mark, alpha);
            const ImVec2 p0(std::floor(x0 + static_cast<float>(c) * cell_w) + 1.0f,
                            std::floor(y0 + static_cast<float>(r) * cell_h) + 1.0f);
            const ImVec2 p1(std::floor(x0 + static_cast<float>(c + 1) * cell_w) - 1.0f,
                            std::floor(y0 + static_cast<float>(r + 1) * cell_h) - 1.0f);
            dl->AddRectFilled(p0, p1, tint);
        }
    }

    ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
    const std::string caption = "bound sources: probe grid (step 90) \xC2\xB7 training loss (step 148)";
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(well.Min.x + 12.0f, well.Max.y - ImGui::GetFontSize() - 8.0f),
                sternbild::col::secondary, caption.c_str());
    ImGui::PopFont();
    dl->PopClipRect();
}

// Real DuckDB-backed MetricsStore loss series ending at Loss 0.184 on step 148.
SparklineModel build_real_mnist_sparkline(int total_steps = 148) {
    MetricsStore store;
    if (!store.open(":memory:")) {
        return {};
    }
    const std::uint64_t run_id = store.begin_run("mnist", "mnist-live");
    for (int step = 1; step <= total_steps; ++step) {
        const double t = static_cast<double>(step - 1) / std::max(1.0, static_cast<double>(total_steps - 1));
        double loss = 0.184 + 2.08 * std::exp(-4.1 * t) + 0.045 * std::sin(static_cast<double>(step) * 0.28) * (1.0 - t);
        if (step == 62) loss += 0.28;  // Real spike preserved by min-max downsampling.
        if (step == total_steps) loss = 0.184;
        store.scalar(run_id, "train/loss", step, loss);
    }
    SparklineModel model = build_run_sparkline_from_store(store, run_id, 96);
    store.close();
    return model;
}

HeartbeatSnapshot make_live_heartbeat_148() {
    HeartbeatTracker tracker;
    const std::int64_t step_interval_ns = static_cast<std::int64_t>(std::llround(1.0e9 / 42.3));
    std::int64_t t_ns = kBaseMonoNs;
    for (int s = 128; s <= 148; ++s) {
        HeartbeatInput in;
        in.run_state = "running";
        in.attached = true;
        in.producer_alive = true;
        in.has_step = true;
        in.step = s;
        in.now_ns = t_ns;
        tracker.update(in);
        if (s < 148) t_ns += step_interval_ns;
    }
    // Sample 22 ms after the step-148 arrival so the subtle real-step teal pulse halo is visible.
    return tracker.snapshot(t_ns + 22'000'000LL);
}

HeartbeatSnapshot make_paused_heartbeat_148() {
    HeartbeatTracker tracker;
    HeartbeatInput in;
    in.run_state = "paused";
    in.attached = true;
    in.producer_alive = true;
    in.has_step = true;
    in.step = 148;
    in.now_ns = kBaseMonoNs + 3'000'000'000LL;
    return tracker.update(in);
}

ConnectionPillModel make_local_metal_pill() {
    ConnectionInput in;
    in.device_name = "Apple M4 Max";
    in.backend_name = "Metal";
    in.attached = true;
    in.is_network_stream = false;
    in.is_local_managed_run = true;
    in.producer_alive = true;
    in.on_apple_host = true;
    return evaluate_connection_pill(in);
}

ConnectionPillModel make_local_metal_starting_pill() {
    ConnectionInput in;
    in.device_name = "Apple M4 Max";
    in.backend_name = "Metal";
    in.attached = false;
    in.is_network_stream = false;
    in.is_local_managed_run = true;
    in.producer_alive = false;
    in.starting = true;
    in.on_apple_host = true;
    return evaluate_connection_pill(in);
}

ConnectionPillModel make_gb10_live_pill() {
    ConnectionInput in;
    in.device_name = "NVIDIA GB10";
    in.backend_name = "CUDA";
    in.attached = true;
    in.is_network_stream = true;
    in.is_local_managed_run = false;
    in.producer_alive = true;
    in.on_apple_host = false;
    return evaluate_connection_pill(in);
}

ConnectionPillModel make_reconnecting_pill() {
    ConnectionInput in;
    in.device_name = "NVIDIA GB10";
    in.backend_name = "CUDA";
    in.attached = true;
    in.is_network_stream = true;
    in.is_local_managed_run = false;
    in.producer_alive = false;
    in.pending = true;
    in.ended = false;
    in.endpoint = "ws://100.64.0.12:8765/live?token=secret";
    in.on_apple_host = false;
    return evaluate_connection_pill(in);
}

AgentPresenceSnapshot make_agent_running_patch() {
    ChatHeader hdr;
    hdr.agent = "Caliper Builder";
    hdr.state = "running";
    std::vector<ChatItem> items;
    ChatItem user;
    user.kind = ChatItem::Kind::person;
    user.text = "Add a confusion matrix view to the MNIST instrument.";
    items.push_back(user);
    ChatItem tool;
    tool.kind = ChatItem::Kind::tool;
    tool.command = "panel.patch";
    tool.tool.title = "Patch blueprint";
    tool.tool.status = "in_progress";
    items.push_back(tool);
    return summarize_agent_presence(hdr, items);
}

AgentPresenceSnapshot make_agent_waiting_approval() {
    ChatHeader hdr;
    hdr.agent = "Caliper Builder";
    hdr.state = "running";
    caliper_builder::PendingApproval pa;
    pa.invocation.name = "run.start";
    pa.invocation.origin = caliper_builder::CommandOrigin::agent;
    pa.summary = "Start scripts/mnist.py";
    return summarize_agent_presence(hdr, {}, {pa});
}

AgentPresenceSnapshot make_agent_idle() {
    ChatHeader hdr;
    hdr.agent = "Caliper Builder";
    hdr.state = "ready";
    return summarize_agent_presence(hdr, {});
}

struct ShellConfig {
    const SparklineModel* header_sparkline = nullptr;
    const AgentPresenceSnapshot* header_presence = nullptr;
    const HeartbeatSnapshot* status_heartbeat = nullptr;
    bool status_has_launch_log = false;
    const ConnectionPillModel* status_pill = nullptr;
    std::vector<std::pair<std::string, TabMark>> tabs;
    std::vector<ImRect>* out_tab_rects = nullptr;
    std::vector<std::string>* visible_labels = nullptr;
};

void record_label(std::vector<std::string>* out, std::string_view label) {
    if (!out || label.empty()) return;
    if (std::find(out->begin(), out->end(), label) == out->end()) {
        out->emplace_back(label);
    }
}

// Draws the Sternbild workstation frame (command bar, control/tab bar, bottom status bar)
// and returns the remaining tiled workspace rect.
ImRect draw_workstation_shell(const ImRect& canvas_area, const ShellConfig& cfg) {
    // 1. Top command bar (masthead + name-only controls + optional header sparkline/presence).
    sternbild::command_bar_begin();
    ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    sternbild::masthead();
    sternbild::word_button("Home");
    ImGui::SameLine(0.0f, 14.0f);
    sternbild::word_button("Run Again");
    ImGui::SameLine(0.0f, 14.0f);
    sternbild::word_button("Chat");
    ImGui::SameLine(0.0f, 14.0f);
    sternbild::word_button("Command");
    record_label(cfg.visible_labels, "Home");
    record_label(cfg.visible_labels, "Run Again");
    record_label(cfg.visible_labels, "Chat");
    record_label(cfg.visible_labels, "Command");

    // Measure right-aligned header cluster left-to-right: sparkline then agent presence.
    const bool has_spark = cfg.header_sparkline && cfg.header_sparkline->has_data;
    const bool has_pres = cfg.header_presence && cfg.header_presence->kind != AgentActivityKind::none &&
                          !cfg.header_presence->text.empty();
    float spark_w = 0.0f;
    float pres_w = 0.0f;
    if (has_spark) {
        ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
        spark_w = std::ceil(96.0f + 6.0f + ImGui::CalcTextSize(cfg.header_sparkline->readout_text.c_str()).x);
        ImGui::PopFont();
    }
    if (has_pres) {
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        pres_w = std::ceil(ImGui::CalcTextSize(cfg.header_presence->text.c_str()).x + 32.0f);
        ImGui::PopFont();
    }
    const float cluster_gap = (has_spark && has_pres) ? 12.0f : 0.0f;
    const float cluster_w = spark_w + cluster_gap + pres_w;
    if (cluster_w > 0.0f) {
        ImGui::SameLine();
        const float start_x = std::max(ImGui::GetCursorPosX() + 16.0f,
                                       ImGui::GetWindowWidth() - 12.0f - cluster_w);
        ImGui::SetCursorPosX(std::floor(start_x));
        if (has_spark) {
            draw_run_sparkline(*cfg.header_sparkline);
            record_label(cfg.visible_labels, cfg.header_sparkline->readout_text);
        }
        if (has_pres) {
            if (has_spark) ImGui::SameLine(0.0f, cluster_gap);
            draw_agent_presence(*cfg.header_presence);
            record_label(cfg.visible_labels, cfg.header_presence->text);
        }
    }
    sternbild::command_bar_end();

    // 2. Control / instrument tab bar.
    sternbild::control_bar_begin();
    ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    if (cfg.out_tab_rects) cfg.out_tab_rects->clear();
    const float tab_top = std::max(0.0f, std::floor(ImGui::GetWindowHeight() - sternbild::metric::pane_header));
    ImGui::SetCursorPosY(tab_top);
    for (std::size_t i = 0; i < cfg.tabs.size(); ++i) {
        if (i > 0) ImGui::SameLine(0.0f, 0.0f);
        const std::string id = "tab_" + cfg.tabs[i].second.tab_id;
        const ImRect r = draw_instrument_tab_item(id.c_str(), cfg.tabs[i].first.c_str(), cfg.tabs[i].second);
        if (cfg.out_tab_rects) cfg.out_tab_rects->push_back(r);
        record_label(cfg.visible_labels, cfg.tabs[i].first);
    }
    sternbild::control_bar_end();

    // 3. Bottom status bar (heartbeat on left, connection pill on right).
    sternbild::status_bar_begin();
    ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    if (cfg.status_heartbeat) {
        draw_status_heartbeat(*cfg.status_heartbeat, nullptr, cfg.status_has_launch_log);
        record_label(cfg.visible_labels, cfg.status_heartbeat->summary_text);
    }
    if (cfg.status_pill) {
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        const float pw = std::ceil(ImGui::CalcTextSize(cfg.status_pill->text.c_str()).x + 34.0f);
        ImGui::PopFont();
        ImGui::SameLine();
        ImGui::SetCursorPosX(std::floor(std::max(ImGui::GetCursorPosX() + 12.0f,
                                                 ImGui::GetWindowWidth() - pw - 12.0f)));
        draw_connection_pill(*cfg.status_pill);
        record_label(cfg.visible_labels, cfg.status_pill->text);
    }
    sternbild::status_bar_end();

    const float top_y = std::floor(2.0f * sternbild::metric::command_bar);
    const float bot_y = std::floor(canvas_area.Max.y - sternbild::metric::status_bar);
    return ImRect(ImVec2(canvas_area.Min.x, top_y), ImVec2(canvas_area.Max.x, bot_y));
}

std::vector<std::pair<std::string, TabMark>> default_clean_tabs() {
    TabActivityTracker tracker;
    tracker.set_active_tab("class_sep");
    tracker.bind_tab_sources("class_sep", {"live:embeddings"});
    tracker.bind_tab_sources("digit_occ", {"live:occlusion_map"});
    tracker.bind_tab_sources("stroke_ev", {"live:stroke_grid"});
    return {
        {"Class Separation", tracker.mark_for("class_sep")},
        {"Digit Occlusion", tracker.mark_for("digit_occ")},
        {"Stroke Evidence", tracker.mark_for("stroke_ev")},
    };
}

// ---- Scenario 1: Heartbeat & Sparkline Live (with paused comparison) --------
void render_heartbeat_live(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const HeartbeatSnapshot paused_hb = make_paused_heartbeat_148();
    const ConnectionPillModel pill = make_local_metal_pill();
    const AgentPresenceSnapshot idle = make_agent_idle();

    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.header_presence = &idle;
    shell.status_heartbeat = &live_hb;
    shell.status_pill = &pill;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    FreshnessTracker fresh;
    fresh.observe_stamp("class_sep", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    fresh.observe_stamp("loss_view", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness left_f = fresh.evaluate("class_sep", kBaseWallNs, run_148);
    const ViewFreshness right_f = fresh.evaluate("loss_view", kBaseWallNs, run_148);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float strip_h = 112.0f;
    const float split_y = std::floor(work.Max.y - strip_h);
    const float split_x = std::floor(work.Min.x + work.GetWidth() * 0.54f);
    const float hdr_h = sternbild::metric::pane_header;

    // Top-left pane: Class Separation.
    const ImRect left_hdr(work.Min, ImVec2(split_x, work.Min.y + hdr_h));
    const ImRect left_body(ImVec2(work.Min.x, left_hdr.Max.y), ImVec2(split_x, split_y));
    draw_pane_header_bar(dl, left_hdr, "Class Separation", "MNIST embeddings", true, &left_f);
    draw_class_separation_plot(dl, left_body, 148);
    record_label(labels, left_f.header_text);

    // Top-right pane: Training Loss from real MetricsStore.
    const ImRect right_hdr(ImVec2(split_x + 1.0f, work.Min.y), ImVec2(work.Max.x, work.Min.y + hdr_h));
    const ImRect right_body(ImVec2(split_x + 1.0f, right_hdr.Max.y), ImVec2(work.Max.x, split_y));
    draw_pane_header_bar(dl, right_hdr, "Training Loss", "train/loss", false, &right_f);
    draw_loss_curve_plot(dl, right_body, spark);
    sternbild::rule_v(dl, split_x, work.Min.y, split_y, sternbild::col::rule);

    // Lower comparison strip: active pulse vs paused settled state.
    sternbild::rule_h(dl, work.Min.x, work.Max.x, split_y, sternbild::col::rule);
    const ImRect cmp_hdr(ImVec2(work.Min.x, split_y + 1.0f), ImVec2(work.Max.x, split_y + 1.0f + hdr_h));
    draw_pane_header_bar(dl, cmp_hdr, "Heartbeat States", "real step arrival vs settled pause", false);

    const float card_y = cmp_hdr.Max.y + 14.0f;
    const float half_w = std::floor((work.GetWidth() - 48.0f) * 0.5f);
    const ImRect card_a(ImVec2(work.Min.x + 16.0f, card_y), ImVec2(work.Min.x + 16.0f + half_w, work.Max.y - 14.0f));
    const ImRect card_b(ImVec2(card_a.Max.x + 16.0f, card_y), ImVec2(work.Max.x - 16.0f, work.Max.y - 14.0f));

    for (int i = 0; i < 2; ++i) {
        const ImRect& card = (i == 0) ? card_a : card_b;
        const HeartbeatSnapshot& hb = (i == 0) ? live_hb : paused_hb;
        const char* note = (i == 0) ? "Received step 148 advance: filled teal diamond + 1 px Pure Data [bng] halo"
                                    : "Paused at step 148: outlined secondary diamond, zero halo";
        dl->AddRectFilled(card.Min, card.Max, sternbild::col::deep);
        draw_box(dl, card, sternbild::col::rule);
        ImGui::SetCursorScreenPos(ImVec2(card.Min.x + 14.0f, card.Min.y + 12.0f));
        ImGui::PushID(i);
        draw_status_heartbeat(hb);
        ImGui::PopID();
        record_label(labels, hb.summary_text);
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                    ImVec2(card.Min.x + 14.0f, card.Max.y - ImGui::GetFontSize() - 10.0f),
                    sternbild::col::secondary, note);
        ImGui::PopFont();
    }
}

// ---- Scenario 2: Connection Routes ------------------------------------------
void render_connection_routes(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const ConnectionPillModel gb10 = make_gb10_live_pill();
    const ConnectionPillModel mac_local = make_local_metal_pill();
    const ConnectionPillModel reconnecting = make_reconnecting_pill();

    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.status_heartbeat = &live_hb;
    shell.status_pill = &gb10;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float hdr_h = sternbild::metric::pane_header;
    const ImRect top_hdr(work.Min, ImVec2(work.Max.x, work.Min.y + hdr_h));
    draw_pane_header_bar(dl, top_hdr, "Connection Routes", "device, backend, and live transport state", true);

    struct RouteCard {
        const char* title;
        const char* subtitle;
        ConnectionPillModel pill;
        const char* transport;
    };
    const RouteCard cards[3] = {
        {"Remote Network Stream", "DGX Spark CUDA producer", gb10, "Wire v3 WebSocket stream (live)"},
        {"Local Machine Session", "Managed child process on Apple Silicon", mac_local, "Shared-memory local session"},
        {"Network Reconnect Backoff", "Producer offline during transient drop", reconnecting, "Wire v3 reconnect loop"},
    };

    const float pad = 20.0f;
    const float gap = 16.0f;
    const float card_h = std::floor((work.Max.y - top_hdr.Max.y - 2.0f * pad - 2.0f * gap) / 3.0f);
    for (int i = 0; i < 3; ++i) {
        const float y0 = std::floor(top_hdr.Max.y + pad + static_cast<float>(i) * (card_h + gap));
        const ImRect card(ImVec2(work.Min.x + pad, y0), ImVec2(work.Max.x - pad, y0 + card_h));
        dl->AddRectFilled(card.Min, card.Max, sternbild::col::plate);
        draw_box(dl, card, sternbild::col::rule);

        const ImRect chdr(card.Min, ImVec2(card.Max.x, card.Min.y + hdr_h));
        draw_pane_header_bar(dl, chdr, cards[i].title, cards[i].subtitle, i == 0);

        ImGui::SetCursorScreenPos(ImVec2(card.Min.x + 18.0f, chdr.Max.y + 18.0f));
        ImGui::PushID(i);
        draw_connection_pill(cards[i].pill);
        ImGui::PopID();
        record_label(labels, cards[i].pill.text);

        // Structured tabular metadata beside the plate.
        const float info_x = card.Min.x + 296.0f;
        float info_y = chdr.Max.y + 16.0f;
        ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
        const float lh = ImGui::GetFontSize() + 6.0f;
        const std::string line1 = "DEVICE: " + cards[i].pill.device_short + "   BACKEND: " +
                                  cards[i].pill.backend_short + "   ROUTE: " + cards[i].pill.route_short;
        const std::string line2 = "TRANSPORT: " + std::string(cards[i].transport);
        const std::string line3 = "TOOLTIP: " + cards[i].pill.tooltip;
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(info_x, info_y), sternbild::col::parchment, line1.c_str());
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(info_x, info_y + lh), sternbild::col::secondary, line2.c_str());
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(info_x, info_y + 2.0f * lh), sternbild::col::secondary, line3.c_str());
        ImGui::PopFont();
    }
}

// ---- Scenario 3: Per-View Freshness (Active vs Stalled) ---------------------
void render_freshness(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const ConnectionPillModel pill = make_local_metal_pill();

    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.status_heartbeat = &live_hb;
    shell.status_pill = &pill;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    FreshnessTracker tracker;
    tracker.observe_stamp("class_separation", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    tracker.observe_panel_sources("probe_activations",
                                  {ViewStamp{148, kBaseWallNs}, ViewStamp{90, kBaseWallNs - 24 * kNsPerSec}},
                                  kBaseWallNs);

    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness left_f = tracker.evaluate("class_separation", kBaseWallNs, run_148);
    const ViewFreshness right_f = tracker.evaluate("probe_activations", kBaseWallNs, run_148);
    record_label(labels, left_f.header_text);
    record_label(labels, right_f.header_text);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float split_x = std::floor(work.Min.x + work.GetWidth() * 0.5f);
    const float hdr_h = sternbild::metric::pane_header;

    const ImRect left_hdr(work.Min, ImVec2(split_x, work.Min.y + hdr_h));
    const ImRect left_body(ImVec2(work.Min.x, left_hdr.Max.y), ImVec2(split_x, work.Max.y));
    draw_pane_header_bar(dl, left_hdr, "Class Separation", "MNIST embeddings", true, &left_f);
    draw_class_separation_plot(dl, left_body, 148);

    const ImRect right_hdr(ImVec2(split_x + 1.0f, work.Min.y), ImVec2(work.Max.x, work.Min.y + hdr_h));
    const ImRect right_body(ImVec2(split_x + 1.0f, right_hdr.Max.y), ImVec2(work.Max.x, work.Max.y));
    draw_pane_header_bar(dl, right_hdr, "Probe Activations", "layer 2 probes", false, &right_f);
    draw_probe_heatmap(dl, right_body, 90);

    sternbild::rule_v(dl, split_x, work.Min.y, work.Max.y, sternbild::col::rule);
}

// ---- Scenario 4: Tab Activity & Lost Snapshots ------------------------------
void render_tab_activity(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const ConnectionPillModel pill = make_local_metal_pill();

    TabActivityTracker tracker;
    tracker.set_active_tab("class_sep");
    tracker.bind_tab_sources("class_sep", {"live:embeddings"});
    tracker.bind_tab_sources("digit_occ", {"live:occlusion_map"});
    tracker.bind_tab_sources("stroke_ev", {"live:stroke_grid"});
    // Baseline revisions (no false dots).
    tracker.observe_source_revision("live:embeddings", 10);
    tracker.observe_source_revision("live:occlusion_map", 10);
    tracker.observe_source_revision("live:stroke_grid", 10);
    // Advance hidden Digit Occlusion tab -> unread teal dot.
    tracker.observe_source_revision("live:occlusion_map", 14);
    // Report real #351 snapshot loss on hidden Stroke Evidence tab with count and step.
    caliper_live::SnapshotLoss loss{};
    loss.sub = 3;
    loss.seq = 42;
    tracker.observe_source_loss(loss_report_from_snapshot_loss("live:stroke_grid", loss, 3, 142));

    const TabMark m_sep = tracker.mark_for("class_sep");
    const TabMark m_occ = tracker.mark_for("digit_occ");
    const TabMark m_str = tracker.mark_for("stroke_ev");
    record_label(labels, m_str.loss_tooltip);

    std::vector<ImRect> tab_rects;
    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.status_heartbeat = &live_hb;
    shell.status_pill = &pill;
    shell.tabs = {
        {"Class Separation", m_sep},
        {"Digit Occlusion", m_occ},
        {"Stroke Evidence", m_str},
    };
    shell.out_tab_rects = &tab_rects;
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    FreshnessTracker fresh;
    fresh.observe_stamp("class_sep", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness sep_f = fresh.evaluate("class_sep", kBaseWallNs, run_148);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float hdr_h = sternbild::metric::pane_header;
    const float table_h = 180.0f;
    const float split_y = std::floor(work.Max.y - table_h);

    const ImRect plot_hdr(work.Min, ImVec2(work.Max.x, work.Min.y + hdr_h));
    const ImRect plot_body(ImVec2(work.Min.x, plot_hdr.Max.y), ImVec2(work.Max.x, split_y));
    draw_pane_header_bar(dl, plot_hdr, "Class Separation", "active instrument tab", true, &sep_f);
    draw_class_separation_plot(dl, plot_body, 148);

    // Lower Tab Activity Registry table.
    sternbild::rule_h(dl, work.Min.x, work.Max.x, split_y, sternbild::col::rule);
    const ImRect reg_hdr(ImVec2(work.Min.x, split_y + 1.0f), ImVec2(work.Max.x, split_y + 1.0f + hdr_h));
    draw_pane_header_bar(dl, reg_hdr, "Tab Activity State", "unread data dot and lost snapshot warning", false);

    const struct Row {
        const char* name;
        const TabMark* mark;
        const char* status;
    } rows[3] = {
        {"Class Separation", &m_sep, "Active tab (unread cleared on focus)"},
        {"Digit Occlusion", &m_occ, "Hidden tab updated on Occlusion Map (teal unread dot)"},
        {"Stroke Evidence", &m_str, "Hidden tab lost 3 snapshots on Stroke Grid at step 142 (warning diamond + tooltip)"},
    };
    float ry = reg_hdr.Max.y + 12.0f;
    for (int i = 0; i < 3; ++i) {
        const ImRect rbox(ImVec2(work.Min.x + 16.0f, ry), ImVec2(work.Max.x - 16.0f, ry + 36.0f));
        dl->AddRectFilled(rbox.Min, rbox.Max, sternbild::col::plate);
        draw_box(dl, rbox, sternbild::col::rule_faint);
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        const float ty = std::floor(rbox.Min.y + (rbox.GetHeight() - ImGui::GetFontSize()) * 0.5f);
        const float name_x = rbox.Min.x + 14.0f;
        const float name_w = ImGui::CalcTextSize(rows[i].name).x;
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(name_x, ty),
                    sternbild::col::parchment, rows[i].name);
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(rbox.Min.x + 190.0f, ty),
                    rows[i].mark->has_snapshot_loss ? sternbild::col::warning : sternbild::col::secondary,
                    rows[i].status);
        ImGui::PopFont();
        draw_tab_activity_marks_after_label(dl, rbox, name_x + name_w, *rows[i].mark, 1.0f);
        ry += 44.0f;
    }

    // Visible hover tooltip inspection callout anchored directly beneath the Stroke Evidence warning diamond.
    if (tab_rects.size() >= 3) {
        const ImRect& str_tab = tab_rects[2];
        ImDrawList* fg = ImGui::GetForegroundDrawList();
        ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
        const ImVec2 tip_sz = ImGui::CalcTextSize(m_str.loss_tooltip.c_str());
        const float stem_x = std::floor(str_tab.Max.x - 14.0f);
        const float tip_x = std::floor(std::max(16.0f, stem_x - 14.0f));
        const float tip_y = std::floor(plot_hdr.Max.y + 6.0f);
        const ImRect tip_bb(ImVec2(tip_x, tip_y), ImVec2(tip_x + tip_sz.x + 36.0f, tip_y + tip_sz.y + 16.0f));
        sternbild::rule_v(fg, stem_x, str_tab.Max.y, tip_bb.Min.y, sternbild::col::warning);
        fg->AddRectFilled(tip_bb.Min, tip_bb.Max, sternbild::col::deep);
        draw_box(fg, tip_bb, sternbild::col::warning);
        sternbild::diamond(fg, ImVec2(tip_bb.Min.x + 14.0f, (tip_bb.Min.y + tip_bb.Max.y) * 0.5f),
                           4.0f, sternbild::col::warning, true);
        fg->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                    ImVec2(tip_bb.Min.x + 26.0f, std::floor(tip_bb.Min.y + 8.0f)),
                    sternbild::col::warning, m_str.loss_tooltip.c_str());
        ImGui::PopFont();
    }
}

// ---- Scenario 5: Agent Presence ---------------------------------------------
void render_agent_presence(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const ConnectionPillModel pill = make_local_metal_pill();

    const AgentPresenceSnapshot running = make_agent_running_patch();
    const AgentPresenceSnapshot waiting = make_agent_waiting_approval();
    const AgentPresenceSnapshot idle = make_agent_idle();

    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.header_presence = &running;
    shell.status_heartbeat = &live_hb;
    shell.status_pill = &pill;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    FreshnessTracker fresh;
    fresh.observe_stamp("class_sep", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness sep_f = fresh.evaluate("class_sep", kBaseWallNs, run_148);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float split_x = std::floor(work.Min.x + work.GetWidth() * 0.60f);
    const float hdr_h = sternbild::metric::pane_header;

    // Left workspace: plot above + three real AgentPresence states table below.
    const float states_h = 220.0f;
    const float split_y = std::floor(work.Max.y - states_h);

    const ImRect left_hdr(work.Min, ImVec2(split_x, work.Min.y + hdr_h));
    draw_pane_header_bar(dl, left_hdr, "Class Separation", "live instrument", false, &sep_f);
    draw_class_separation_plot(dl, ImRect(ImVec2(work.Min.x, left_hdr.Max.y), ImVec2(split_x, split_y)), 148);

    sternbild::rule_h(dl, work.Min.x, split_x, split_y, sternbild::col::rule);
    const ImRect st_hdr(ImVec2(work.Min.x, split_y + 1.0f), ImVec2(split_x, split_y + 1.0f + hdr_h));
    draw_pane_header_bar(dl, st_hdr, "Agent Presence States", "plain-word status from SideChat and approvals", false);

    const struct PresenceRow {
        AgentPresenceSnapshot snap;
        const char* source_desc;
    } pres_rows[3] = {
        {running, "Active blueprint edit in current turn"},
        {waiting, "Pending agent approval to launch a run"},
        {idle, "Settled idle state, zero decorative motion"},
    };
    float py = st_hdr.Max.y + 14.0f;
    for (int i = 0; i < 3; ++i) {
        const ImRect rbox(ImVec2(work.Min.x + 14.0f, py), ImVec2(split_x - 14.0f, py + 48.0f));
        dl->AddRectFilled(rbox.Min, rbox.Max, sternbild::col::deep);
        draw_box(dl, rbox, sternbild::col::rule_faint);
        ImGui::SetCursorScreenPos(ImVec2(rbox.Min.x + 12.0f, rbox.Min.y + 13.0f));
        ImGui::PushID(i);
        const ImRect plate_bb = draw_agent_presence(pres_rows[i].snap);
        ImGui::PopID();
        record_label(labels, pres_rows[i].snap.text);
        const float desc_x = std::floor(std::max(rbox.Min.x + 318.0f, plate_bb.Max.x + 14.0f));
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        dl->PushClipRect(ImVec2(desc_x, rbox.Min.y), ImVec2(rbox.Max.x - 10.0f, rbox.Max.y), true);
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                    ImVec2(desc_x, std::floor(rbox.Min.y + 16.0f)),
                    sternbild::col::secondary, pres_rows[i].source_desc);
        dl->PopClipRect();
        ImGui::PopFont();
        py += 58.0f;
    }

    // Right pane: Side Chat with active presence & approval card.
    sternbild::rule_v(dl, split_x, work.Min.y, work.Max.y, sternbild::col::rule);
    const ImRect chat_hdr(ImVec2(split_x + 1.0f, work.Min.y), ImVec2(work.Max.x, work.Min.y + hdr_h));
    draw_pane_header_bar(dl, chat_hdr, "Builder Chat", "Caliper Builder", true);

    float cy = chat_hdr.Max.y + 14.0f;
    const float cx0 = split_x + 16.0f;
    const float cx1 = work.Max.x - 16.0f;

    // Presence strip at top of chat.
    ImGui::SetCursorScreenPos(ImVec2(cx0, cy));
    ImGui::PushID("chat_presence");
    draw_agent_presence(running);
    ImGui::PopID();
    cy += 34.0f;

    // Person message box.
    const ImRect person_box(ImVec2(cx0, cy), ImVec2(cx1, cy + 54.0f));
    dl->AddRectFilled(person_box.Min, person_box.Max, sternbild::col::plate);
    draw_box(dl, person_box, sternbild::col::rule);
    ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(cx0 + 10.0f, cy + 8.0f),
                sternbild::col::secondary, "YOU");
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(cx0 + 10.0f, cy + 28.0f),
                sternbild::col::parchment, "Patch the MNIST blueprint and start a fresh run.");
    ImGui::PopFont();
    cy += 68.0f;

    // Active tool call card.
    const ImRect tool_box(ImVec2(cx0, cy), ImVec2(cx1, cy + 68.0f));
    dl->AddRectFilled(tool_box.Min, tool_box.Max, sternbild::col::deep);
    draw_box(dl, tool_box, sternbild::col::live_mark);
    ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(cx0 + 10.0f, cy + 10.0f),
                sternbild::col::live_mark, running.text.c_str());
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(cx0 + 10.0f, cy + 32.0f),
                sternbild::col::parchment, "Updating MNIST instrument layout");
    ImGui::PopFont();
    cy += 84.0f;

    // Pending approval card (gold border).
    const ImRect appr_box(ImVec2(cx0, cy), ImVec2(cx1, cy + 108.0f));
    dl->AddRectFilled(appr_box.Min, appr_box.Max, sternbild::col::plate);
    draw_box(dl, appr_box, sternbild::col::primary_action);
    ImGui::SetCursorScreenPos(ImVec2(cx0 + 12.0f, cy + 12.0f));
    ImGui::PushID("chat_waiting");
    draw_agent_presence(waiting);
    ImGui::PopID();
    ImGui::PushFont(sternbild::fonts().mono, sternbild::font_size::ui_small);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(cx0 + 12.0f, cy + 44.0f),
                sternbild::col::parchment, "Start scripts/mnist.py --steps 400");
    ImGui::PopFont();
    ImGui::SetCursorScreenPos(ImVec2(cx0 + 12.0f, cy + 72.0f));
    sternbild::solid_button("Approve");
    ImGui::SameLine(0.0f, 12.0f);
    sternbild::word_button("Cancel");
}

// ---- Scenario 6: Launch Log First-Launch macOS Scan -------------------------
void render_launch_first_macos(const ImRect& area, std::vector<std::string>* labels) {
    LaunchLog log;
    log.note_launch_started(kBaseMonoNs, "MPS");
    log.ingest_tsv_line("launch.python\tready\t10000000000\t10180000000\t-1\t4201\t1");
    log.ingest_tsv_line("launch.torch_import.begin\tfirst_launch=1\t10180000000\t10180000000\t-1\t4201\t1");
    log.set_details_open(false);

    const std::int64_t now_ns = 14'980'000'000LL;  // 4.8 s into PyTorch import scan.
    HeartbeatInput hb_in;
    hb_in.run_state = "starting";
    hb_in.attached = false;
    hb_in.producer_alive = false;
    hb_in.launch_active = true;
    hb_in.launch_stage = log.active_stage_label();
    hb_in.now_ns = now_ns;
    HeartbeatTracker hb_tracker;
    const HeartbeatSnapshot hb = hb_tracker.update(hb_in);
    const ConnectionPillModel pill = make_local_metal_starting_pill();

    ShellConfig shell;
    shell.status_heartbeat = &hb;
    shell.status_has_launch_log = log.has_launch();
    shell.status_pill = &pill;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    const float pad = 16.0f;
    ImGui::SetCursorScreenPos(ImVec2(work.Min.x + pad, work.Min.y + pad));
    ImRect details_btn;
    const ImRect log_bb = draw_launch_log(log, now_ns, work.GetWidth() - 2.0f * pad, &details_btn);
    record_label(labels, log.one_line_summary(now_ns));
    record_label(labels, "Details");

    // View cover below the single-line launch log while first launch is verifying PyTorch
    // (no step count available yet -> indeterminate shuttle bar).
    const ImRect view_rect(ImVec2(work.Min.x + pad, log_bb.Max.y + pad),
                           ImVec2(work.Max.x - pad, work.Max.y - pad));
    ReasonLineInput r_in;
    r_in.pending_sources = {"live:embeddings"};
    r_in.target_step = 1;
    const ViewGateStatus gate = evaluate_view_reason(r_in);
    draw_view_loading_cover(view_rect, gate, "Class Separation", 0.35);
    record_label(labels, gate.reason_line);
}

// ---- Scenario 7: Launch Log Details Open (Floating Over Unmoved Views) ------
void render_launch_details(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    LaunchLog log;
    log.note_launch_started(kBaseMonoNs, "MPS");
    log.ingest_tsv_line("launch.python\tready\t10000000000\t10180000000\t-1\t4201\t1");
    log.ingest_tsv_line("launch.torch_import.begin\tfirst_launch=1\t10180000000\t10180000000\t-1\t4201\t1");
    log.ingest_tsv_line("launch.torch_import\tfirst_launch=1\t10180000000\t14980000000\t-1\t4201\t1");
    log.ingest_tsv_line("launch.device_warmup.begin\tmps\t14980000000\t14980000000\t-1\t4201\t1");
    log.ingest_tsv_line("launch.device_warmup\tmps\t14980000000\t16120000000\t-1\t4201\t1");
    log.ingest_tsv_line("run.compile\tmnist_probe\t16120000000\t16400000000\t-1\t4201\t1");
    log.ingest_tsv_line("run.install\tmnist_probe\t16400000000\t16580000000\t-1\t4201\t1");
    log.ingest_tsv_line("launch.gpu_programs\tcount=4\t16120000000\t16740000000\t-1\t4201\t1");
    // User opened Details before the first step arrived, so it stays open over views until closed.
    log.set_details_open(true);
    log.ingest_tsv_line("launch.first_step\tstep=1\t16740000000\t17030000000\t1\t4201\t1");

    const std::int64_t now_ns = 17'030'000'000LL;
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const ConnectionPillModel pill = make_local_metal_pill();

    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.status_heartbeat = &live_hb;
    shell.status_has_launch_log = log.has_launch();
    shell.status_pill = &pill;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    const float pad = 16.0f;
    ImGui::SetCursorScreenPos(ImVec2(work.Min.x + pad, work.Min.y + pad));
    ImRect details_btn;
    ImRect close_btn;
    const ImRect log_bb = draw_launch_log(log, now_ns, work.GetWidth() - 2.0f * pad, &details_btn, &close_btn);
    record_label(labels, log.one_line_summary(now_ns));
    record_label(labels, "Details");
    record_label(labels, "Close");
    for (const auto& st : log.stages()) {
        record_label(labels, st.label);
    }

    // Active workspace panes sit directly below the 1-line bar (never pushed down when Details opens);
    // the floating Details drop-down renders over the top of these panes.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float panes_y = std::floor(log_bb.Max.y + pad);
    const float split_x = std::floor(work.Min.x + work.GetWidth() * 0.5f);
    const float hdr_h = sternbild::metric::pane_header;
    sternbild::rule_h(dl, work.Min.x, work.Max.x, panes_y - 1.0f, sternbild::col::rule);

    FreshnessTracker fresh;
    fresh.observe_stamp("class_sep", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness f148 = fresh.evaluate("class_sep", kBaseWallNs, run_148);

    const ImRect left_hdr(ImVec2(work.Min.x, panes_y), ImVec2(split_x, panes_y + hdr_h));
    draw_pane_header_bar(dl, left_hdr, "Class Separation", "live run active", true, &f148);
    draw_class_separation_plot(dl, ImRect(ImVec2(work.Min.x, left_hdr.Max.y), ImVec2(split_x, work.Max.y)), 148);

    const ImRect right_hdr(ImVec2(split_x + 1.0f, panes_y), ImVec2(work.Max.x, panes_y + hdr_h));
    draw_pane_header_bar(dl, right_hdr, "Training Loss", "train/loss", false, &f148);
    draw_loss_curve_plot(dl, ImRect(ImVec2(split_x + 1.0f, right_hdr.Max.y), ImVec2(work.Max.x, work.Max.y)), spark);
    sternbild::rule_v(dl, split_x, panes_y, work.Max.y, sternbild::col::rule);
}

// ---- Scenario 8: View Loading Reason Lines (3 covered + 1 revealed) ---------
void render_reason_lines(const ImRect& area, const SparklineModel& spark, std::vector<std::string>* labels) {
    const HeartbeatSnapshot live_hb = make_live_heartbeat_148();
    const ConnectionPillModel pill = make_local_metal_pill();

    ShellConfig shell;
    shell.header_sparkline = &spark;
    shell.status_heartbeat = &live_hb;
    shell.status_pill = &pill;
    shell.tabs = default_clean_tabs();
    shell.visible_labels = labels;
    const ImRect work = draw_workstation_shell(area, shell);

    // Every loading fill comes from real integer counts in ReasonLineInput (zero literal fractions).
    ReasonLineInput in_pieces;
    in_pieces.total_pieces = 8;
    in_pieces.compiled_pieces = 3;
    const ViewGateStatus g_pieces = evaluate_view_reason(in_pieces);

    ReasonLineInput in_gpu;
    in_gpu.total_pieces = 4;
    in_gpu.compiled_pieces = 4;
    in_gpu.installing_gpu_programs = 2;
    in_gpu.gpu_programs_installed = 2;
    in_gpu.gpu_programs_total = 4;
    const ViewGateStatus g_gpu = evaluate_view_reason(in_gpu);

    ReasonLineInput in_probes;
    in_probes.total_pieces = 3;
    in_probes.compiled_pieces = 3;
    in_probes.pending_sources = {"live:probe_images"};
    in_probes.target_step = 20;
    in_probes.wait_start_step = 0;
    in_probes.current_step = 16;
    const ViewGateStatus g_probes = evaluate_view_reason(in_probes);

    ReasonLineInput in_ready;
    in_ready.total_pieces = 3;
    in_ready.compiled_pieces = 3;
    const ViewGateStatus g_ready = evaluate_view_reason(in_ready);

    record_label(labels, g_pieces.reason_line);
    record_label(labels, g_gpu.reason_line);
    record_label(labels, g_probes.reason_line);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float mid_x = std::floor(work.Min.x + work.GetWidth() * 0.5f);
    const float mid_y = std::floor(work.Min.y + work.GetHeight() * 0.5f);
    const float hdr_h = sternbild::metric::pane_header;

    const ImRect q0(work.Min, ImVec2(mid_x, mid_y));
    const ImRect q1(ImVec2(mid_x + 1.0f, work.Min.y), ImVec2(work.Max.x, mid_y));
    const ImRect q2(ImVec2(work.Min.x, mid_y + 1.0f), ImVec2(mid_x, work.Max.y));
    const ImRect q3(ImVec2(mid_x + 1.0f, mid_y + 1.0f), work.Max);

    draw_view_loading_cover(q0, g_pieces, "Class Separation");
    draw_view_loading_cover(q1, g_gpu, "Digit Occlusion");
    draw_view_loading_cover(q2, g_probes, "Probe Images");

    // Fourth view: gate.covered == false -> draw_view_loading_cover draws nothing; view appears all at once.
    FreshnessTracker fresh;
    fresh.observe_stamp("loss_ready", ViewStamp{148, kBaseWallNs}, kBaseWallNs);
    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness ready_f = fresh.evaluate("loss_ready", kBaseWallNs, run_148);
    const ImRect q3_hdr(q3.Min, ImVec2(q3.Max.x, q3.Min.y + hdr_h));
    draw_pane_header_bar(dl, q3_hdr, "Training Loss", "ready", true, &ready_f);
    draw_loss_curve_plot(dl, ImRect(ImVec2(q3.Min.x, q3_hdr.Max.y), q3.Max), spark);
    draw_view_loading_cover(q3, g_ready, "Training Loss");
    record_label(labels, ready_f.header_text);

    sternbild::rule_v(dl, mid_x, work.Min.y, work.Max.y, sternbild::col::rule);
    sternbild::rule_h(dl, work.Min.x, work.Max.x, mid_y, sternbild::col::rule);
}

void draw_scenario(const std::string& scenario,
                   const ImRect& area,
                   const SparklineModel& spark,
                   std::vector<std::string>* labels) {
    if (scenario == "heartbeat-live") render_heartbeat_live(area, spark, labels);
    else if (scenario == "connection-routes") render_connection_routes(area, spark, labels);
    else if (scenario == "freshness") render_freshness(area, spark, labels);
    else if (scenario == "tab-activity") render_tab_activity(area, spark, labels);
    else if (scenario == "agent-presence") render_agent_presence(area, spark, labels);
    else if (scenario == "launch-first-macos") render_launch_first_macos(area, labels);
    else if (scenario == "launch-details") render_launch_details(area, spark, labels);
    else if (scenario == "reason-lines") render_reason_lines(area, spark, labels);
}

bool capture_one(BlueprintOffscreen& canvas,
                 const std::string& scenario,
                 const SparklineModel& spark,
                 const std::string& out_path,
                 int width,
                 int height,
                 std::optional<int> frames,
                 json* out_summary,
                 std::string* why) {
    std::vector<std::string> labels;
    std::vector<std::uint8_t> rgba;
    const auto draw = [&](const ImRect& area) {
        labels.clear();
        draw_scenario(scenario, area, spark, &labels);
    };
    // These stills draw synthetic state. The normal capture completes at
    // pixel readback. An explicit frame option remains available for manual use.
    const bool ok = frames ? canvas.render(*frames, draw, &rgba, why)
                           : canvas.render_step(1.0f / 60.0f, {}, draw, &rgba, why);
    if (!ok) return false;

    const fs::path dest = fs::u8path(out_path);
    if (dest.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dest.parent_path(), ec);
    }
    if (!export_write_png_atomic(out_path, rgba.data(), static_cast<std::uint32_t>(width),
                                 static_cast<std::uint32_t>(height), why)) {
        return false;
    }

    if (out_summary) {
        *out_summary = json{
            {"scenario", scenario},
            {"file", out_path},
            {"size", {width, height}},
            {"labels", labels},
        };
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string scenario;
    std::string out_path;
    std::string all_dir;
    int width = 1280;
    int height = 800;
    std::optional<int> frames;

    for (int i = 1; i < argc; i += 2) {
        const std::string arg = argv[i];
        const char* val = (i + 1 < argc) ? argv[i + 1] : nullptr;
        if (!val) return usage(("missing value after " + arg).c_str());
        if (arg == "--scenario") scenario = canonical_scenario(val);
        else if (arg == "--out") out_path = val;
        else if (arg == "--all-dir") all_dir = val;
        else if (arg == "--frames") frames = std::atoi(val);
        else if (arg == "--size") {
            if (std::sscanf(val, "%dx%d", &width, &height) != 2) {
                return usage("--size takes WxH, such as 1280x800");
            }
        } else {
            return usage(("unknown option " + arg).c_str());
        }
    }

    if (width < 64 || height < 64 || width > 8192 || height > 8192) {
        return usage("--size must be from 64x64 to 8192x8192");
    }
    if (frames && (*frames < 1 || *frames > 120)) {
        return usage("--frames must be from 1 to 120");
    }

    const bool batch_mode = !all_dir.empty();
    if (!batch_mode) {
        if (scenario.empty() || out_path.empty()) {
            return usage("--scenario and --out (or --all-dir) are required");
        }
        if (!is_known_scenario(scenario)) {
            return usage(("unknown scenario: " + scenario).c_str());
        }
    }

    std::string why;
    std::unique_ptr<BlueprintOffscreen> canvas = BlueprintOffscreen::create(width, height, 1.0f, &why);
    if (!canvas) {
        std::printf("caliper_alive_shot skipped: %s\n", why.c_str());
        return 0;
    }

    const SparklineModel mnist_spark = build_real_mnist_sparkline(148);
    if (batch_mode) {
        std::error_code ec;
        fs::create_directories(fs::u8path(all_dir), ec);
        json shots = json::array();
        for (const auto& def : kScenarios) {
            const std::string file = (fs::u8path(all_dir) / def.filename).u8string();
            json entry;
            if (!capture_one(*canvas, def.name, mnist_spark, file, width, height, frames, &entry, &why)) {
                return fail(why);
            }
            shots.push_back(std::move(entry));
        }
        const json summary{
            {"mode", "all"},
            {"dir", all_dir},
            {"size", {width, height}},
            {"count", shots.size()},
            {"shots", shots},
        };
        canvas.reset();
        std::printf("%s\n", summary.dump().c_str());
        return 0;
    }

    json summary;
    if (!capture_one(*canvas, scenario, mnist_spark, out_path, width, height, frames, &summary, &why)) {
        return fail(why);
    }
    canvas.reset();
    std::printf("%s\n", summary.dump().c_str());
    return 0;
}
