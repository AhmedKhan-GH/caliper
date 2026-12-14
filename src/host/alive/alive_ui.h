#pragma once

#include "alive/agent_presence.h"
#include "alive/connection_pill.h"
#include "alive/freshness.h"
#include "alive/heartbeat.h"
#include "alive/launch_log.h"
#include "alive/reason_line.h"
#include "alive/run_sparkline.h"
#include "alive/tab_activity.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <cstdint>
#include <string_view>

namespace caliper_alive {

// Zoom scale derived from the current ImGui UI font size relative to Sternbild's base UI size.
float ui_scale();

// 1. Status-bar heartbeat: Sternbild live diamond (filled teal when running/stepping,
//    subtle 1 px outer halo only while pulse > 0, outlined secondary when still)
//    followed by tabular summary text.
ImRect draw_status_heartbeat(const HeartbeatSnapshot& snap);

// 2. Per-view freshness: tabular mono "step N · updated K s ago" (or age_text)
//    right-aligned inside a view header strip, or laid out inline.
ImRect draw_view_freshness_in_header(ImDrawList* dl,
                                     const ImRect& header_rect,
                                     const ViewFreshness& fresh,
                                     float right_pad = 10.0f);
ImRect draw_view_freshness_inline(const ViewFreshness& fresh);

// 3. Instrument tab activity marks: small filled teal unread dot when hidden and
//    updated, plus honest warning diamond for lost snapshots with hover tooltip.
void draw_tab_activity_marks(ImDrawList* dl, const ImRect& tab_rect, const TabMark& mark);
ImRect draw_instrument_tab_item(const char* id,
                                const char* label,
                                const TabMark& mark,
                                bool* clicked = nullptr);

// 4. Run sparkline: 1 px framed deep plot well with gold polyline broken across
//    NaN gaps, terminal point marker, tabular readout, and hover tooltip.
ImRect draw_run_sparkline(const SparklineModel& model, ImVec2 plot_size = ImVec2(96.0f, 18.0f));

// 5. Agent presence: 1 px square-cornered status plate when kind != none, colored
//    by activity role without decorative animation.
ImRect draw_agent_presence(const AgentPresenceSnapshot& presence);

// 6. Connection pill: 1 px square-cornered route plate showing device, backend,
//    and route state ("Mac · Metal · local", "GB10 · CUDA · live", "reconnecting…").
ImRect draw_connection_pill(const ConnectionPillModel& pill);

// 7. Launch log: single-line launch summary bar with name-only "Details" button
//    and an expandable 5-stage elapsed-time table.
ImRect draw_launch_log(LaunchLog& log,
                       std::int64_t now_ns,
                       float width = 0.0f,
                       ImRect* out_details_button = nullptr);

// 8. View loading cover: covers view_rect with a 1 px framed teal loading bar and
//    one single reason line underneath while gate.covered is true; draws nothing
//    once ready so the view appears all at once.
ImRect draw_view_loading_cover(const ImRect& view_rect,
                               float measured_progress_01,
                               const ViewGateStatus& gate,
                               std::string_view view_title = "");

}  // namespace caliper_alive
