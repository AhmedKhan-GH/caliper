#pragma once
// ============================================================================
// Sternbild house style for the Caliper chrome (SPEC-sternbild.md, workstation
// revision). The window is a register of tiled panes set on 1 px rules, in the
// density of a Bloomberg terminal or Foundry: compact pane headers, dense
// tables with tabular figures, a command bar, a persistent status bar.
//
// The chrome uses parchment ink, teal for selection and focus, and gold for
// primary actions and plot highlights. Plots keep their category colours.
// Square corners everywhere. No gradients, shadows, pills, chips or cards.
//
// Everything here is an ImDrawList rect, line, convex polygon or text, so
// instruments can adopt it later without any host dependency beyond Dear ImGui.
// ============================================================================

#include <imgui.h>
// <rpcndr.h> on Windows defines the macro `small`, a token name in the generated header.
#pragma push_macro("small")
#undef small
#include <sternbild_tokens.h>
#pragma pop_macro("small")

namespace sternbild {

// The values below are read from the generated header of the Sternbild design
// tokens (cmake/SternbildTokens.cmake). The organization repository owns them:
// change a value there, never here. scripts/check_theme_colors.py fails when a
// raw colour literal appears in this file outside the region that is marked
// "colours without a token". The tokens are reached as sternbild::tokens::...

// ---- Colour tokens (role and data colours of the design tokens) -------------
namespace col {
// deep         role well: status bar, plot fields, inspector wells
// ground       role background-app: window and pane ground
// plate        role surface: pane headers and menus
// plate_hover  role surface-hover: hovered row, menu item or plate
// rule         role rule: every 1 px rule;  rule_faint: hatching, dividers inside tables
// parchment    role text: primary text;  secondary (text-muted): metadata, labels, status text
// faint        role text-faint: placeholders, disabled, booktabs top and bottom rules
#include "sternbild_theme_colors.inc"

inline constexpr ImU32 selection_mark = tokens::data::verdigris.imu32;
inline constexpr ImU32 focus_indicator = selection_mark;
inline constexpr ImU32 live_mark = selection_mark;
inline constexpr ImU32 primary_action = tokens::role::accent.imu32;
inline constexpr ImU32 primary_action_hover = tokens::role::accent_hover.imu32;
inline constexpr ImU32 primary_action_ink = deep;
inline constexpr ImU32 plot_highlight = primary_action;

// One part verdigris to three parts surface. The opaque tint keeps its
// contrast with both neutral text and the selection rule on any pane ground.
inline constexpr ImU32 selection_surface = [] {
    constexpr auto& surface = tokens::role::surface;
    constexpr auto& teal = tokens::data::verdigris;
    const auto tint = [](unsigned base, unsigned mark) { return (3 * base + mark + 2) / 4; };
    return SB_IMU32(tint(surface.r, teal.r), tint(surface.g, teal.g),
                    tint(surface.b, teal.b), surface.a);
}();
}  // namespace col

// ---- Accent roles -------------------------------------------------------------
// The shared controls use `focus` for keyboard outlines and underlines,
// `key` for shortcut text on hover, and `mark` for state cues such as sort arrows.
struct AccentRoles {
    ImU32 focus;
    ImU32 key;
    ImU32 mark;
};
inline constexpr AccentRoles kHouseAccent{col::focus_indicator, col::secondary, col::selection_mark};
inline constexpr AccentRoles kCaliperAccent = kHouseAccent;
// The roles that the controls read now: kHouseAccent outside any AccentScope.
const AccentRoles& accent();
// Sets `roles` for the controls drawn until the scope ends. Scopes nest.
class AccentScope {
public:
    explicit AccentScope(const AccentRoles& roles);
    ~AccentScope();
    AccentScope(const AccentScope&) = delete;
    AccentScope& operator=(const AccentScope&) = delete;

private:
    const AccentRoles* previous_;
};

inline ImVec4 to_vec4(ImU32 c) { return ImGui::ColorConvertU32ToFloat4(c); }
// Same rgb, alpha 0..255.
constexpr ImU32 with_alpha(ImU32 c, int alpha) {
    const ImU32 a = static_cast<ImU32>(alpha < 0 ? 0 : (alpha > 255 ? 255 : alpha));
    return (c & ~IM_COL32_A_MASK) | (a << IM_COL32_A_SHIFT);
}

// ---- Metrics (logical px at 1x; ImGui scales to the framebuffer) ----------
// The application metrics and the spacing scale of the design tokens.
namespace metric {
constexpr float row         = tokens::app::row;           // table / list row: 15 px type + 2 x 3
constexpr float pane_header = tokens::app::pane_header;   // pane header strip (landing/final)
constexpr float command_bar = tokens::app::command_bar;   // masthead + command line strip at the top
constexpr float status_bar  = tokens::app::status_bar;    // status strip at the bottom
constexpr float pad         = tokens::app::pad;           // pane inner padding
constexpr float gap         = tokens::app::gap;           // between inline status items
constexpr float key_button  = tokens::app::key_button;    // key_button height: the 15 px line + 5
constexpr float tracking    = tokens::tracking::ui_label; // em tracking for uppercase labels
}  // namespace metric

// The desktop uses half levels of VS Code's 1.2^level scale.
// The app owns this choice. Other ImGui contexts keep their own metrics.
struct DesktopZoom {
    static constexpr int minimum = 0;
    static constexpr int default_steps = 2;
    static constexpr int maximum = 4;
    int half_steps = default_steps;

    float factor() const;
    int percent() const;  // Relative to the default size.
    // Call once per frame after the platform supplies fresh window metrics,
    // before ImGui consumes input. Returns logical units per window point.
    ImVec2 apply(ImGuiIO& io) const;
};

// ---- Style ------------------------------------------------------------------
// Applies the house palette and square geometry to the current ImGui context.
// Sets FramePadding and ItemSpacing from the metrics above. Call once after
// sternbild::load_fonts() to use the UI font size.
void apply_style();

// ---- Draw-list primitives (screen coordinates) -----------------------------
// Rules cover one logical pixel, snapped to whole device pixels.
void rule_h(ImDrawList* dl, float x0, float x1, float y, ImU32 c = col::rule);
void rule_v(ImDrawList* dl, float x, float y0, float y1, ImU32 c = col::rule);

// The open star (SPEC §6.13): four separate triangular arms, tip at R, base on
// the inner vertices (±0.276R across, 0.356R from the centre), each arm with a
// 1 px `halo` stroke so the centre stays open and the point's own colour shows.
void open_star(ImDrawList* dl, ImVec2 centre, float tip_radius,
               ImU32 fill = col::plot_highlight, ImU32 halo = col::deep);

// The live diamond (SPEC §6.5): a square rotated 45°, `half` px from centre to
// tip. Filled when a run is live, outlined (1 px) when there is none.
void diamond(ImDrawList* dl, ImVec2 centre, float half, ImU32 c, bool filled);

// The Caliper mark (the cut-corner instrument frame holding the iris and the
// two caliper bows), reduced for 14–24 px use. Source geometry:
// ~/Artisan/caliper-product/sternbild/marks/caliper-clean-parchment.svg,
// viewBox 232 232 536 536. `size` is the box side; strokes are 1 px.
void caliper_mark(ImDrawList* dl, ImVec2 p_min, float size,
                  ImU32 c = col::parchment);

// Text with letter-spacing (ImGui has none): draws glyph by glyph, adding
// `tracking_px` after each. Used for the CALIPER wordmark and uppercase labels.
void  text_tracked(ImDrawList* dl, ImFont* font, float size, ImVec2 pos,
                   ImU32 c, const char* text, float tracking_px);
float text_tracked_width(ImFont* font, float size, const char* text,
                         float tracking_px);

// ---- Widgets (ImGui cursor flow) -------------------------------------------
// Label (column heads, field labels, pane captions): the UI face at the small
// size, `secondary`, uppercase with metric::tracking. Pass the text as written;
// the helper uppercases ASCII. Advances the cursor like ImGui::Text.
void label(const char* text);
void label(const char* text, ImU32 colour);

// Key button ("recognition over recall" without a hint beside the control,
// Bloomberg function keys): one target holding the key and the action it runs,
// "⌘K Command", "esc Home", so the key is learnt from the button that does the
// same thing. The key in mono at the small size, then the action in the UI
// face; a null or empty `action` leaves the key alone (an ↑ ↓ pair). Square
// corners, 1 px outline, metric::key_button tall, sitting on the line's text
// baseline like word_button. States: rest = rule outline, secondary key,
// parchment action, no fill; hover = plate_hover fill, the key in the key role
// (accent()); keyboard focus = a square outline 3 px outside the plate in the
// focus role, as on primary_button; pressed = parchment fill with deep ink;
// disabled (`enabled` false, or inside BeginDisabled) = plate fill and faint ink,
// and `disabled_reason` in a tooltip on hover. Returns true when clicked.
bool key_button(const char* key, const char* action, bool enabled = true,
                const char* disabled_reason = nullptr);

// A full-width strip at the top of a pane. The title uses parchment, and the
// optional subtitle and shortcut use secondary ink. Focus uses a teal surface
// and closing rule. A pane that has no focus uses plate or plate_hover.
// Advances the cursor to the first content line below the strip.
void pane_header(const char* title, const char* subtitle, const char* shortcut,
                 bool focused);

// Primary action: the square plate, the house's button for a pane's one
// main action. size.x == 0 fits the label plus 2 × 12 px padding; height is
// 24 px unless size.y is given. The optional key appears before the label.
// The fill uses gold at rest, light gold on hover and parchment when pressed.
// Deep ink appears on each fill. Keyboard focus uses an outer teal outline.
// A disabled button uses plate and faint ink. Returns true when clicked.
bool primary_button(const char* label, ImVec2 size = ImVec2(0, 0),
                    const char* key = nullptr);

// A primary action with the height and baseline of a key button. It uses the
// same colors as primary_button. Returns true when clicked.
bool solid_button(const char* label);
// The plate's size for `label`.
ImVec2 solid_button_size(const char* label);

// After a menu's last item, before EndPopup: the space that puts the ink of
// the last item as far from the menu's bottom edge as the first item's ink is
// from its top edge. A line box holds more room above the capitals than below
// the descenders, so equal padding alone leaves the last item on the edge.
void menu_end();
// The padding a menu takes: the theme's window padding. A popup reads the
// padding when it begins, so a menu begun inside a child that pushed other
// padding pushes this around its Begin call, and every menu matches.
ImVec2 menu_padding();

// Secondary action: a bare word in parchment, 1 px underline on hover.
bool word_button(const char* label);

// Honest disabled action: the word in faint, and the reason in faint beside it
// ("Open folder…   not yet available"). Never a silent disabled control.
void unavailable_action(const char* label, const char* reason);

// Dense booktabs table (SPEC §6.9 in workstation density): wraps BeginTable with
// no vertical rules, no zebra, header row drawn as labels over a `rule`
// midrule, a `faint` toprule and bottomrule, rows metric::row tall, scrolling
// in Y. Flags passed in `extra` are OR'd in (e.g. ImGuiTableFlags_Sortable).
// Callers still use TableSetupColumn / TableNextRow / TableNextColumn.
bool begin_table(const char* id, int columns, ImVec2 size = ImVec2(0, 0),
                 ImGuiTableFlags extra = 0);
void end_table();
// After the TableSetupColumn calls: emits the header row in label style
// (uppercase, tracked, secondary; sort arrows in teal when sortable). A
// column whose name begins with '>' is a numeric column: its head is
// right-aligned like its figures, and the marker is not drawn. `top_rule`
// false leaves the toprule out, for a table that sits right under a heading
// whose own rule stands in for it.
void table_header_row(bool top_rule = true, ImFont* ui_font = nullptr);

// Whole-row hit target for the current row (call first, in column 0, then
// ImGui::SameLine() and draw the cell). Selection uses a teal fill and rule.
// Use row_text() for cell ink. Returns true on click and sets *double_clicked
// on a double click.
bool table_row_selectable(const char* id, bool selected,
                          bool* double_clicked = nullptr);
ImU32 row_text(bool selected, ImU32 rest = col::parchment);

// Fixed strips. Each is a viewport side bar (ImGui::BeginViewportSideBar)
// across the main viewport: the command bar at the top, h metric::command_bar
// (ground, rule under); the status bar at the bottom, h metric::status_bar
// (deep, rule above); the tray bar, h `height` (ground, rule above), which
// takes its place above the status bar when it is begun after it. A side bar
// reserves its height from the viewport's work area, so a dock space laid out
// from the work area (ui/work_area.h) never runs under it; draw the bars
// before the dock space each frame. Between begin/end the caller lays out
// inline content.
void command_bar_begin();
void command_bar_end();
// The page bar of the instrument pages, in the app and in Caliper Web: a main menu bar one frame
// tall, with the command bar's height. Call ImGui::EndMainMenuBar() when it returns true.
bool page_bar_begin();
void status_bar_begin();
void status_bar_end();
void tray_bar_begin(float height);
void tray_bar_end();
// The control bar: a second strip under the command bar (or the page bar),
// h metric::command_bar (ground, rule under), for a page's own controls such
// as the live page's run bar. Begin it after the bar above it.
void control_bar_begin();
void control_bar_end();
// Inline status item: text in `c`, preceded by a faint " · " separator after
// the first item on the line.
void status_item(const char* text, ImU32 c = col::secondary);

// Masthead block drawn inside the command bar: the Caliper mark (18 px) and the
// CALIPER wordmark (Caliper Display 16 px, 0 tracking with GPOS kerning,
// parchment; falls back to the UI face uppercase with display tracking when the
// Display font is absent). Advances the cursor past the block with a trailing
// metric::gap.
void masthead();

// The CALIPER wordmark alone, set as masthead() sets it, with the top of its
// line at `pos.y` and centred on `pos.x`, for a screen that shows the logo
// itself (the start screen's rail). Returns the height of its line.
float wordmark_centred(ImDrawList* dl, ImVec2 pos, ImU32 c = col::parchment);

}  // namespace sternbild
