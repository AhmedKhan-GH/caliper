#include "blueprint_runtime/component_kit.h"

#include <caliper_builder/session/piece_commands.h>

#include <imgui_internal.h>

#include <algorithm>
#include <cctype>
#include <map>
#include <memory>
#include <regex>
#include <unordered_map>
#include <utility>

namespace caliper_host {

namespace blueprint = caliper_builder::blueprint;

std::string_view panel_component_name(blueprint::Primitive primitive) {
    switch (primitive) {
        case blueprint::Primitive::series: return "panel_series";
        case blueprint::Primitive::heatmap: return "panel_heatmap";
        case blueprint::Primitive::points: return "panel_points";
        case blueprint::Primitive::histogram: return "panel_histogram";
        case blueprint::Primitive::table: return "panel_table";
        case blueprint::Primitive::image: return "panel_image";
        case blueprint::Primitive::text: return "panel_text";
        case blueprint::Primitive::scene: return "panel_scene";
        case blueprint::Primitive::ui: return "";
    }
    return "";
}

std::string_view control_component_name(blueprint::ControlKind kind) {
    switch (kind) {
        case blueprint::ControlKind::slider: return "control_slider";
        case blueprint::ControlKind::button: return "control_button";
        case blueprint::ControlKind::transport: return "control_transport";
    }
    return "";
}

namespace {

using ComponentKey = std::pair<std::string, std::uint32_t>;

const std::map<ComponentKey, LibraryUiComponent>& builtin_ui_components() {
    static const std::map<ComponentKey, LibraryUiComponent> kCache = [] {
        std::map<ComponentKey, LibraryUiComponent> out;
        const caliper_builder::PieceLibrary& lib = caliper_builder::PieceLibrary::builtin();
        for (const blueprint::Piece& piece : lib.pieces()) {
            if (!piece.ui.has_value()) continue;
            const auto it = piece.files.find("ui.luau");
            if (it == piece.files.end() || it->second.empty()) continue;

            LibraryUiComponent comp;
            comp.name = piece.name;
            comp.version = piece.version;
            comp.hash = piece.hash;
            comp.ui_source = it->second;
            const double raw_ms = piece.ui->frame_ms.value_or(caliper_ui::limits::kFrameMsDefault);
            comp.frame_ms = std::clamp(raw_ms, 0.5, caliper_ui::limits::kFrameMsMax);
            out.emplace(ComponentKey{comp.name, comp.version}, std::move(comp));
        }
        return out;
    }();
    return kCache;
}

struct ComponentHostEntry {
    std::unique_ptr<caliper_ui::UiPanelHost> host;
    int last_frame = 0;
    std::optional<caliper_ui::UiPanelDrawOutput> last_output;
};

struct ComponentHostStore {
    std::unordered_map<ImGuiID, ComponentHostEntry> entries;
    int last_collect_frame = -1;
    std::optional<caliper_ui::UiPanelDrawOutput> last_drawn;
    ImGuiID last_drawn_id = 0;
    caliper_ui::UiSceneProvider* scene_provider = nullptr;
    ComponentBackendOpener backend_opener;
};

void destroy_component_host_store(ImGuiContext*, ImGuiContextHook* hook) {
    delete static_cast<ComponentHostStore*>(hook->UserData);
    hook->UserData = nullptr;
}

ComponentHostStore* find_host_store(ImGuiContext* ctx) {
    if (!ctx) return nullptr;
    for (const ImGuiContextHook& hook : ctx->Hooks) {
        if (hook.Type == ImGuiContextHookType_Shutdown && hook.Callback == destroy_component_host_store) {
            return static_cast<ComponentHostStore*>(hook.UserData);
        }
    }
    return nullptr;
}

ComponentHostStore* ensure_host_store(ImGuiContext* ctx) {
    if (!ctx) return nullptr;
    if (ComponentHostStore* existing = find_host_store(ctx)) return existing;
    auto* store = new ComponentHostStore();
    ImGuiContextHook hook;
    hook.Type = ImGuiContextHookType_Shutdown;
    hook.Callback = destroy_component_host_store;
    hook.UserData = store;
    ImGui::AddContextHook(ctx, &hook);
    return store;
}

std::size_t collect_store(ComponentHostStore& store, int current_frame, int max_idle_frames) {
    std::size_t evicted = 0;
    for (auto it = store.entries.begin(); it != store.entries.end();) {
        if (current_frame - it->second.last_frame > max_idle_frames) {
            it = store.entries.erase(it);
            ++evicted;
        } else {
            ++it;
        }
    }
    store.last_collect_frame = current_frame;
    return evicted;
}

// Checks for a Luau long bracket opener `[=*[` at `pos`, returning the number of `=` signs or -1.
int match_long_bracket_open(std::string_view src, std::size_t pos, std::size_t* end_pos) {
    if (pos >= src.size() || src[pos] != '[') return -1;
    std::size_t i = pos + 1;
    int eqs = 0;
    while (i < src.size() && src[i] == '=') {
        ++eqs;
        ++i;
    }
    if (i < src.size() && src[i] == '[') {
        if (end_pos) *end_pos = i + 1;
        return eqs;
    }
    return -1;
}

bool match_long_bracket_close(std::string_view src, std::size_t pos, int eqs, std::size_t* end_pos) {
    if (pos >= src.size() || src[pos] != ']') return false;
    std::size_t i = pos + 1;
    for (int k = 0; k < eqs; ++k) {
        if (i >= src.size() || src[i] != '=') return false;
        ++i;
    }
    if (i < src.size() && src[i] == ']') {
        if (end_pos) *end_pos = i + 1;
        return true;
    }
    return false;
}

struct StrippedLuau {
    std::string code_only;       // comments and string contents replaced with spaces (newlines kept)
    std::string code_no_comment; // comments replaced with spaces, string literals preserved (newlines kept)
};

StrippedLuau strip_luau_comments_and_strings(std::string_view src) {
    StrippedLuau out;
    out.code_only.reserve(src.size());
    out.code_no_comment.reserve(src.size());

    std::size_t i = 0;
    const std::size_t n = src.size();
    while (i < n) {
        // Line or block comment: -- or --[=*[
        if (src[i] == '-' && i + 1 < n && src[i + 1] == '-') {
            std::size_t open_end = 0;
            const int eqs = match_long_bracket_open(src, i + 2, &open_end);
            if (eqs >= 0) {
                while (i < open_end) {
                    const char ch = src[i++];
                    out.code_only.push_back(ch == '\n' ? '\n' : ' ');
                    out.code_no_comment.push_back(ch == '\n' ? '\n' : ' ');
                }
                while (i < n) {
                    std::size_t close_end = 0;
                    if (match_long_bracket_close(src, i, eqs, &close_end)) {
                        while (i < close_end) {
                            const char ch = src[i++];
                            out.code_only.push_back(ch == '\n' ? '\n' : ' ');
                            out.code_no_comment.push_back(ch == '\n' ? '\n' : ' ');
                        }
                        break;
                    }
                    const char ch = src[i++];
                    out.code_only.push_back(ch == '\n' ? '\n' : ' ');
                    out.code_no_comment.push_back(ch == '\n' ? '\n' : ' ');
                }
            } else {
                while (i < n && src[i] != '\n') {
                    out.code_only.push_back(' ');
                    out.code_no_comment.push_back(' ');
                    ++i;
                }
            }
            continue;
        }

        // Long string literal: [=*[ ... ]=*]
        if (src[i] == '[') {
            std::size_t open_end = 0;
            const int eqs = match_long_bracket_open(src, i, &open_end);
            if (eqs >= 0) {
                while (i < open_end) {
                    const char ch = src[i++];
                    out.code_only.push_back(ch == '\n' ? '\n' : ' ');
                    out.code_no_comment.push_back(ch);
                }
                while (i < n) {
                    std::size_t close_end = 0;
                    if (match_long_bracket_close(src, i, eqs, &close_end)) {
                        while (i < close_end) {
                            const char ch = src[i++];
                            out.code_only.push_back(ch == '\n' ? '\n' : ' ');
                            out.code_no_comment.push_back(ch);
                        }
                        break;
                    }
                    const char ch = src[i++];
                    out.code_only.push_back(ch == '\n' ? '\n' : ' ');
                    out.code_no_comment.push_back(ch);
                }
                continue;
            }
        }

        // Quoted string literal: "..." or '...'
        if (src[i] == '"' || src[i] == '\'') {
            const char quote = src[i++];
            out.code_only.push_back(quote);
            out.code_no_comment.push_back(quote);
            while (i < n) {
                const char ch = src[i++];
                out.code_no_comment.push_back(ch);
                if (ch == '\\' && i < n) {
                    const char esc = src[i++];
                    out.code_no_comment.push_back(esc);
                    out.code_only.push_back(' ');
                    out.code_only.push_back(esc == '\n' ? '\n' : ' ');
                    continue;
                }
                if (ch == quote) {
                    out.code_only.push_back(quote);
                    break;
                }
                out.code_only.push_back(ch == '\n' ? '\n' : ' ');
            }
            continue;
        }

        const char ch = src[i++];
        out.code_only.push_back(ch);
        out.code_no_comment.push_back(ch);
    }

    return out;
}

}  // namespace

const LibraryUiComponent* find_library_ui_component(std::string_view name, std::uint32_t version) {
    if (name.empty() || version == 0) return nullptr;
    const auto& cache = builtin_ui_components();
    const auto it = cache.find(ComponentKey{std::string(name), version});
    if (it == cache.end()) return nullptr;
    return &it->second;
}

caliper_ui::UiLookColors component_ui_look(const BlueprintLook& look) {
    caliper_ui::UiLookColors out = caliper_ui::sternbild_ui_look();
    const float scale = look.text_scale > 0.0f ? look.text_scale : 1.0f;
    out.ui_font = look.ui;
    out.mono_font = look.mono;
    out.ui_size = look.ui_size * scale;
    out.small_size = look.small_size * scale;
    out.mono_size = look.mono_size * scale;
    out.text_scale = scale;
    out.ground = look.ground;
    out.deep = look.deep;
    out.plate = look.plate;
    out.plate_hover = look.plate_hover;
    out.rule = look.rule;
    out.rule_faint = look.rule_faint;
    out.text = look.text;
    out.secondary = look.secondary;
    out.faint = look.faint;
    out.accent = look.accent;
    out.line = look.line;
    out.flat_point = look.flat_point;
    return out;
}

caliper_ui::UiPanelHost* acquire_component_host(
    ImGuiID host_id,
    const LibraryUiComponent& component,
    std::string_view instance_id,
    caliper_ui::UiSceneProvider* scene_provider) {
    ImGuiContext* ctx = ImGui::GetCurrentContext();
    ComponentHostStore* store = ensure_host_store(ctx);
    if (!store) return nullptr;

    const int frame = ImGui::GetFrameCount();
    if (store->last_collect_frame != frame) {
        collect_store(*store, frame, /*max_idle_frames=*/120);
    }

    ComponentHostEntry& entry = store->entries[host_id];
    if (!entry.host) {
        entry.host = std::make_unique<caliper_ui::UiPanelHost>();
    }
    entry.last_frame = frame;
    entry.host->set_scene_provider(scene_provider ? scene_provider : store->scene_provider);

    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = std::max(caliper_ui::limits::kRunawayFrameMs, component.frame_ms);
    lim.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
    const std::string prog_id = instance_id.empty() ? component.name : std::string(instance_id);
    entry.host->set_piece(prog_id, component.hash, component.ui_source, lim);
    return entry.host.get();
}

void set_component_scene_provider(caliper_ui::UiSceneProvider* provider) {
    if (ComponentHostStore* store = ensure_host_store(ImGui::GetCurrentContext())) {
        store->scene_provider = provider;
        if (!provider) {
            for (auto& [id, entry] : store->entries) {
                (void)id;
                if (entry.host) entry.host->set_scene_provider(nullptr);
            }
        }
    }
}

caliper_ui::UiSceneProvider* component_scene_provider() {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    return store ? store->scene_provider : nullptr;
}

void set_component_backend_opener(ComponentBackendOpener opener) {
    if (ComponentHostStore* store = ensure_host_store(ImGui::GetCurrentContext())) {
        store->backend_opener = std::move(opener);
    }
}

const ComponentBackendOpener& component_backend_opener() {
    static const ComponentBackendOpener kEmpty;
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    return store ? store->backend_opener : kEmpty;
}

void record_component_draw_output(ImGuiID host_id, const caliper_ui::UiPanelDrawOutput& output) {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    if (!store) return;
    store->last_drawn = output;
    store->last_drawn_id = host_id;
    const auto it = store->entries.find(host_id);
    if (it != store->entries.end()) {
        it->second.last_output = output;
    }
}

std::optional<caliper_ui::UiPanelDrawOutput> last_component_draw_output(ImGuiID host_id) {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    if (!store) return std::nullopt;
    const auto it = store->entries.find(host_id);
    if (it == store->entries.end()) return std::nullopt;
    return it->second.last_output;
}

void clear_last_drawn_component_output() {
    if (ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext())) {
        store->last_drawn.reset();
    }
}

std::optional<caliper_ui::UiPanelDrawOutput> last_drawn_component_output() {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    if (!store) return std::nullopt;
    return store->last_drawn;
}

caliper_ui::UiPanelHost* last_drawn_component_host() {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    if (!store || !store->last_drawn) return nullptr;
    const auto it = store->entries.find(store->last_drawn_id);
    return it == store->entries.end() ? nullptr : it->second.host.get();
}

std::size_t collect_component_hosts(int max_idle_frames) {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    if (!store) return 0;
    return collect_store(*store, ImGui::GetFrameCount(), std::max(0, max_idle_frames));
}

std::size_t component_host_count() {
    ComponentHostStore* store = find_host_store(ImGui::GetCurrentContext());
    return store ? store->entries.size() : 0;
}

ComponentTokenCheck check_component_tokens(std::string_view luau_source) {
    ComponentTokenCheck result;
    const StrippedLuau stripped = strip_luau_comments_and_strings(luau_source);

    static const std::regex kRawRgbaCallRe(R"(\btheme\s*\.\s*rgba\s*\()");
    static const std::regex kRawRgbaIndexRe(R"(\btheme\s*\[\s*["']rgba["']\s*\])");
    static const std::regex kHexLiteralRe(R"(\b0[xX][0-9a-fA-F_]+\b)");
    static const std::regex kLiteralFontSizeRe(R"(\b(?:font_)?size\s*=(?!=)\s*(?:\d+(?:\.\d*)?|\.\d+))");
    static const std::regex kDisplayCodeRe(
        R"(\btheme\s*\.\s*display\w*|\bdisplay_(?:font|size)\b)", std::regex::icase);
    static const std::regex kDisplayStringRe(
        R"(\bfont\s*=(?!=)\s*["'][^"']*display[^"']*["']|["'][^"']*(?:sternbild|caliper)\s+display[^"']*["'])",
        std::regex::icase);

    auto split_lines = [](const std::string& text) {
        std::vector<std::string> lines;
        std::size_t start = 0;
        while (start <= text.size()) {
            const std::size_t nl = text.find('\n', start);
            if (nl == std::string::npos) {
                lines.push_back(text.substr(start));
                break;
            }
            lines.push_back(text.substr(start, nl - start));
            start = nl + 1;
        }
        return lines;
    };

    const std::vector<std::string> code_lines = split_lines(stripped.code_only);
    const std::vector<std::string> no_comment_lines = split_lines(stripped.code_no_comment);
    const std::size_t nlines = std::max(code_lines.size(), no_comment_lines.size());

    for (std::size_t i = 0; i < nlines; ++i) {
        const int line_no = static_cast<int>(i) + 1;
        const std::string& code = i < code_lines.size() ? code_lines[i] : std::string();
        const std::string& full = i < no_comment_lines.size() ? no_comment_lines[i] : std::string();

        if (std::regex_search(code, kRawRgbaCallRe) || std::regex_search(full, kRawRgbaIndexRe)) {
            result.violations.push_back(ComponentTokenViolation{
                line_no,
                "component.raw_rgba",
                "Library component calls theme.rgba(); use Sternbild theme tokens only.",
            });
        }
        if (std::regex_search(code, kHexLiteralRe)) {
            result.violations.push_back(ComponentTokenViolation{
                line_no,
                "component.hex_color",
                "Library component contains a 0x hex literal; use Sternbild theme tokens only.",
            });
        }
        if (std::regex_search(code, kLiteralFontSizeRe)) {
            result.violations.push_back(ComponentTokenViolation{
                line_no,
                "component.literal_font_size",
                "Library component sets a literal numeric font size; use theme.ui_size, theme.small_size, or theme.mono_size.",
            });
        }
        if (std::regex_search(code, kDisplayCodeRe) || std::regex_search(full, kDisplayStringRe)) {
            result.violations.push_back(ComponentTokenViolation{
                line_no,
                "component.display_font",
                "Library component references a display font; display font is reserved for the Caliper wordmark.",
            });
        }
    }

    return result;
}

}  // namespace caliper_host
