#include "ui_piece/ui_vm.h"
#include "ui_piece/ui_defs.h"

#include "caliper_codes.gen.h"

#include "Luau/Ast.h"
#include "Luau/BuiltinDefinitions.h"
#include "Luau/BytecodeBuilder.h"
#include "Luau/Common.h"
#include "Luau/Compiler.h"
#include "Luau/Config.h"
#include "Luau/ConfigResolver.h"
#include "Luau/Error.h"
#include "Luau/FileResolver.h"
#include "Luau/Frontend.h"
#include "Luau/ParseResult.h"
#include "Luau/TypeArena.h"

#include "lua.h"
#include "lualib.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

LUAU_FASTINT(DebugLuauTypeFunctionRuntimeHeapLimit)

namespace caliper_ui {
namespace {

constexpr const char* kUiModuleName = "ui.luau";
constexpr const char* kUiChunkName = "=ui.luau";
constexpr int kTypeFunctionHeapLimitBytes = 4 * 1024 * 1024;
constexpr int kMaxJsonNestingDepth = 32;

struct InMemoryFileResolver : Luau::FileResolver {
    std::unordered_map<Luau::ModuleName, std::string> sources;

    std::optional<Luau::SourceCode> readSource(const Luau::ModuleName& name) override {
        auto it = sources.find(name);
        if (it == sources.end())
            return std::nullopt;
        return Luau::SourceCode{it->second, Luau::SourceCode::Module};
    }

    std::optional<Luau::ModuleInfo> resolveModule(
        const Luau::ModuleInfo* /*context*/,
        Luau::AstExpr* /*expr*/,
        const Luau::TypeCheckLimits& /*limits*/
    ) override {
        return std::nullopt;
    }
};

struct StrictConfigResolver : Luau::ConfigResolver {
    Luau::Config config;

    StrictConfigResolver() {
        config.mode = Luau::Mode::Strict;
    }

    const Luau::Config& getConfig(
        const Luau::ModuleName& /*name*/,
        const Luau::TypeCheckLimits& /*limits*/
    ) const override {
        return config;
    }
};

struct TypeFunctionFinder : Luau::AstVisitor {
    bool found = false;
    Luau::Location location;

    bool visit(Luau::AstStatTypeFunction* node) override {
        if (!found) {
            found = true;
            location = node->location;
        }
        return false;
    }
};

struct MemoryBudget {
    std::size_t current_bytes = 0;
    std::size_t peak_bytes = 0;
    std::size_t max_bytes = limits::kMemoryBytesMax;
    bool exceeded = false;
};

void* budgeted_alloc(void* ud, void* ptr, std::size_t osize, std::size_t nsize) {
    auto* budget = static_cast<MemoryBudget*>(ud);
    if (nsize == 0) {
        if (ptr) {
            budget->current_bytes -= osize;
            std::free(ptr);
        }
        return nullptr;
    }

    const std::size_t old_bytes = ptr ? osize : 0;
    if (nsize > old_bytes) {
        const std::size_t delta = nsize - old_bytes;
        if (delta > budget->max_bytes || budget->current_bytes > budget->max_bytes - delta) {
            budget->exceeded = true;
            return nullptr;
        }
    }

    void* next = std::realloc(ptr, nsize);
    if (!next)
        return nullptr;

    budget->current_bytes = budget->current_bytes - old_bytes + nsize;
    if (budget->current_bytes > budget->peak_bytes)
        budget->peak_bytes = budget->current_bytes;
    return next;
}

int parse_luau_error_line(std::string_view msg) {
    // Matches "ui.luau:LINE: ..." or "[string ...]:LINE: ..."
    std::size_t pos = 0;
    while (pos < msg.size()) {
        const std::size_t colon = msg.find(':', pos);
        if (colon == std::string_view::npos || colon + 1 >= msg.size())
            break;
        std::size_t i = colon + 1;
        if (std::isdigit(static_cast<unsigned char>(msg[i]))) {
            long long value = 0;
            while (i < msg.size() && std::isdigit(static_cast<unsigned char>(msg[i]))) {
                value = value * 10 + (msg[i] - '0');
                if (value > std::numeric_limits<int>::max())
                    break;
                ++i;
            }
            if (i < msg.size() && msg[i] == ':' && value > 0 && value <= std::numeric_limits<int>::max())
                return static_cast<int>(value);
        }
        pos = colon + 1;
    }
    return 0;
}

void push_json_value(lua_State* L, const nlohmann::json& v, int depth = 0) {
    if (depth > kMaxJsonNestingDepth || v.is_null()) {
        lua_pushnil(L);
        return;
    }
    if (v.is_boolean()) {
        lua_pushboolean(L, v.get<bool>() ? 1 : 0);
        return;
    }
    if (v.is_number_integer()) {
        lua_pushnumber(L, static_cast<double>(v.get<std::int64_t>()));
        return;
    }
    if (v.is_number_unsigned()) {
        lua_pushnumber(L, static_cast<double>(v.get<std::uint64_t>()));
        return;
    }
    if (v.is_number_float()) {
        lua_pushnumber(L, v.get<double>());
        return;
    }
    if (v.is_string()) {
        const std::string& s = v.get_ref<const std::string&>();
        lua_pushlstring(L, s.data(), s.size());
        return;
    }
    if (v.is_array()) {
        const int n = static_cast<int>(std::min<std::size_t>(v.size(), 65536));
        lua_createtable(L, n, 0);
        for (int i = 0; i < n; ++i) {
            push_json_value(L, v[static_cast<std::size_t>(i)], depth + 1);
            lua_rawseti(L, -2, i + 1);
        }
        return;
    }
    if (v.is_object()) {
        lua_createtable(L, 0, static_cast<int>(std::min<std::size_t>(v.size(), 1024)));
        for (auto it = v.begin(); it != v.end(); ++it) {
            lua_pushlstring(L, it.key().data(), it.key().size());
            push_json_value(L, it.value(), depth + 1);
            lua_rawset(L, -3);
        }
        return;
    }
    lua_pushnil(L);
}

void register_table_funcs(lua_State* L, const char* global_name, const luaL_Reg* funcs) {
    lua_newtable(L);
    for (const luaL_Reg* f = funcs; f->name && f->func; ++f) {
        lua_pushcfunction(L, f->func, f->name);
        lua_setfield(L, -2, f->name);
    }
    lua_setreadonly(L, -1, 1);
    lua_setglobal(L, global_name);
}

}  // namespace

UiCheckResult check_and_compile_ui_piece(std::string_view source, double timeout_ms) {
    UiCheckResult out;

    static std::once_flag s_init_heap_limit;
    std::call_once(s_init_heap_limit, []() {
        FInt::DebugLuauTypeFunctionRuntimeHeapLimit.value = kTypeFunctionHeapLimitBytes;
    });

    if (source.size() > limits::kSourceBytesMax) {
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        out.diagnostic.message =
            "UI piece source exceeds maximum size of " +
            std::to_string(limits::kSourceBytesMax) + " bytes (" +
            std::to_string(source.size()) + " bytes).";
        return out;
    }

    try {
        InMemoryFileResolver file_resolver;
        file_resolver.sources.emplace(kUiModuleName, std::string(source));

        StrictConfigResolver config_resolver;

        Luau::FrontendOptions options;
        options.retainFullTypeGraphs = false;
        options.runLintChecks = false;
        if (timeout_ms > 0.0)
            options.moduleTimeLimitSec = timeout_ms / 1000.0;

        Luau::Frontend frontend(Luau::SolverMode::New, &file_resolver, &config_resolver, options);

        Luau::unfreeze(frontend.globals.globalTypes);
        Luau::registerBuiltinGlobals(frontend, frontend.globals);

        static constexpr const char* kForbiddenGlobals[] = {
            "os",
            "debug",
            "coroutine",
            "require",
            "print",
            "getfenv",
            "setfenv",
            "gcinfo",
            "newproxy",
        };
        for (const char* g : kForbiddenGlobals) {
            if (Luau::AstName name = frontend.globals.globalNames.names->get(g); name.value)
                frontend.globals.globalScope->bindings.erase(name);
        }

        const Luau::LoadDefinitionFileResult def_res = frontend.loadDefinitionFile(
            frontend.globals,
            frontend.globals.globalScope,
            kUiPieceDefinitions,
            "@caliper",
            /*captureComments=*/false);
        Luau::freeze(frontend.globals.globalTypes);

        if (!def_res.success) {
            out.diagnostic.code = caliper_codes::kPieceUiParseError;
            out.diagnostic.message = "Internal error loading built-in UI piece type definitions.";
            return out;
        }

        frontend.parse(kUiModuleName);
        if (const Luau::SourceModule* sm = frontend.getSourceModule(kUiModuleName)) {
            if (std::optional<Luau::Mode> mode = Luau::parseMode(sm->hotcomments); mode.has_value()) {
                if (*mode == Luau::Mode::NoCheck || *mode == Luau::Mode::Nonstrict) {
                    int line = 1;
                    int col = 1;
                    for (const Luau::HotComment& hc : sm->hotcomments) {
                        if (hc.header &&
                            (hc.content.find("nocheck") != std::string::npos ||
                             hc.content.find("nonstrict") != std::string::npos)) {
                            line = static_cast<int>(hc.location.begin.line) + 1;
                            col = static_cast<int>(hc.location.begin.column) + 1;
                            break;
                        }
                    }
                    out.diagnostic.code = caliper_codes::kPieceUiParseError;
                    out.diagnostic.message =
                        (*mode == Luau::Mode::NoCheck)
                            ? "Hotcomment --!nocheck is forbidden in UI pieces; strict mode is required."
                            : "Hotcomment --!nonstrict is forbidden in UI pieces; strict mode is required.";
                    out.diagnostic.line = line;
                    out.diagnostic.column = col;
                    return out;
                }
            }

            if (!sm->parseErrors.empty()) {
                const Luau::ParseError& err = sm->parseErrors.front();
                out.diagnostic.code = caliper_codes::kPieceUiParseError;
                out.diagnostic.message = err.getMessage();
                out.diagnostic.line = static_cast<int>(err.getLocation().begin.line) + 1;
                out.diagnostic.column = static_cast<int>(err.getLocation().begin.column) + 1;
                return out;
            }

            if (sm->root) {
                TypeFunctionFinder finder;
                sm->root->visit(&finder);
                if (finder.found) {
                    out.diagnostic.code = caliper_codes::kPieceUiParseError;
                    out.diagnostic.message =
                        "User-defined type function declarations are forbidden in UI pieces.";
                    out.diagnostic.line = static_cast<int>(finder.location.begin.line) + 1;
                    out.diagnostic.column = static_cast<int>(finder.location.begin.column) + 1;
                    return out;
                }
            }
        }

        const Luau::CheckResult check_res = frontend.check(kUiModuleName);

        if (!check_res.timeoutHits.empty()) {
            out.diagnostic.code = caliper_codes::kPieceUiCheckTimeout;
            out.diagnostic.message = "UI piece static type check exceeded time limit.";
            return out;
        }

        if (!check_res.errors.empty()) {
            const Luau::TypeError& err = check_res.errors.front();
            const bool is_syntax = Luau::get<Luau::SyntaxError>(err) != nullptr;
            out.diagnostic.code = is_syntax
                ? caliper_codes::kPieceUiParseError
                : caliper_codes::kPieceUiTypeError;
            out.diagnostic.message = Luau::toString(err);
            out.diagnostic.line = static_cast<int>(err.location.begin.line) + 1;
            out.diagnostic.column = static_cast<int>(err.location.begin.column) + 1;
            return out;
        }
    } catch (const Luau::InternalCompilerError& e) {
        out.diagnostic.code = caliper_codes::kPieceUiTypeError;
        out.diagnostic.message = e.what();
        if (e.location.has_value()) {
            out.diagnostic.line = static_cast<int>(e.location->begin.line) + 1;
            out.diagnostic.column = static_cast<int>(e.location->begin.column) + 1;
        }
        return out;
    } catch (const std::exception& e) {
        out.diagnostic.code = caliper_codes::kPieceUiTypeError;
        out.diagnostic.message = e.what();
        return out;
    }

    Luau::BytecodeBuilder bytecode_builder;
    Luau::CompileOptions compile_opts;
    compile_opts.optimizationLevel = 1;
    compile_opts.debugLevel = 1;
    Luau::ParseOptions parse_opts;

    try {
        Luau::compileOrThrow(bytecode_builder, std::string(source), compile_opts, parse_opts);
    } catch (const Luau::ParseErrors& e) {
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        if (!e.getErrors().empty()) {
            const Luau::ParseError& pe = e.getErrors().front();
            out.diagnostic.message = pe.getMessage();
            out.diagnostic.line = static_cast<int>(pe.getLocation().begin.line) + 1;
            out.diagnostic.column = static_cast<int>(pe.getLocation().begin.column) + 1;
        } else {
            out.diagnostic.message = e.what();
        }
        return out;
    } catch (const Luau::CompileError& e) {
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        out.diagnostic.message = e.what();
        out.diagnostic.line = static_cast<int>(e.getLocation().begin.line) + 1;
        out.diagnostic.column = static_cast<int>(e.getLocation().begin.column) + 1;
        return out;
    } catch (const std::exception& e) {
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        out.diagnostic.message = e.what();
        return out;
    }

    out.bytecode = bytecode_builder.getBytecode();
    return out;
}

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

    // Active frame execution state.
    std::uint64_t steps = 0;
    std::chrono::steady_clock::time_point frame_start{};
    bool steps_exceeded = false;
    bool time_exceeded = false;
    bool limits_exceeded = false;
    std::string limits_error_msg;

    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
    bool plot_open = false;

    const UiFrameInput* active_input = nullptr;
    UiBackend* active_backend = nullptr;
    nlohmann::json working_states = nlohmann::json::object();
    std::vector<UiStateWrite> state_writes;

    ~Impl() { close(); }

    void close() {
        if (L) {
            lua_callbacks(L)->interrupt = nullptr;
            lua_callbacks(L)->userdata = nullptr;
            lua_close(L);
            L = nullptr;
        }
        T = nullptr;
        thread_ref = LUA_NOREF;
        draw_ref = LUA_NOREF;
        ready = false;
        active_input = nullptr;
        active_backend = nullptr;
        plot_open = false;
    }

    static Impl* from_state(lua_State* state) {
        return static_cast<Impl*>(lua_callbacks(state)->userdata);
    }

    void require_frame(lua_State* state) {
        if (!active_backend || !active_input)
            luaL_error(state, "UI piece host API may only be called inside draw(ctx)");
    }

    void consume_widget(lua_State* state) {
        if (limits_exceeded)
            luaL_error(state, "%s", limits_error_msg.c_str());
        if (widgets_drawn >= limits.max_widgets) {
            limits_exceeded = true;
            limits_error_msg =
                "UI piece exceeded per-frame widget limit (" +
                std::to_string(limits.max_widgets) + ").";
            luaL_error(state, "%s", limits_error_msg.c_str());
        }
        ++widgets_drawn;
    }

    void consume_plot_points(lua_State* state, std::size_t count) {
        if (limits_exceeded)
            luaL_error(state, "%s", limits_error_msg.c_str());
        if (count > limits.max_plot_points ||
            plot_points_drawn > limits.max_plot_points - count) {
            limits_exceeded = true;
            limits_error_msg =
                "UI piece exceeded per-frame plot point limit (" +
                std::to_string(limits.max_plot_points) + ").";
            luaL_error(state, "%s", limits_error_msg.c_str());
        }
        plot_points_drawn += count;
    }

    void consume_command(lua_State* state) {
        if (limits_exceeded)
            luaL_error(state, "%s", limits_error_msg.c_str());
        if (state_writes.size() >= limits.max_commands) {
            limits_exceeded = true;
            limits_error_msg =
                "UI piece exceeded per-frame command limit (" +
                std::to_string(limits.max_commands) + ").";
            luaL_error(state, "%s", limits_error_msg.c_str());
        }
    }

    static void step_interrupt(lua_State* state, int gc) {
        if (gc >= 0)
            return;

        Impl* self = from_state(state);
        if (!self)
            return;

        if (self->steps_exceeded)
            luaL_error(state, "UI piece exceeded per-frame step limit");
        if (self->time_exceeded)
            luaL_error(state, "UI piece exceeded per-frame time budget");
        if (self->limits_exceeded)
            luaL_error(state, "%s", self->limits_error_msg.c_str());

        ++self->steps;
        if (self->steps > self->limits.max_steps) {
            self->steps_exceeded = true;
            luaL_error(state, "UI piece exceeded per-frame step limit (%llu)",
                       static_cast<unsigned long long>(self->limits.max_steps));
        }

        if ((self->steps & 255u) == 0u && self->limits.max_frame_ms > 0.0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(now - self->frame_start).count();
            if (elapsed_ms > self->limits.max_frame_ms) {
                self->time_exceeded = true;
                luaL_error(state, "UI piece exceeded per-frame time budget (%.2f ms)",
                           self->limits.max_frame_ms);
            }
        }
    }

    // ---- Host API callbacks ------------------------------------------------

    static int l_ui_text_impl(lua_State* state, bool muted, bool mono) {
        Impl* self = from_state(state);
        self->require_frame(state);
        self->consume_widget(state);
        std::size_t len = 0;
        const char* s = luaL_checklstring(state, 1, &len);
        self->active_backend->text(std::string_view(s, len), muted, mono);
        return 0;
    }

    static int l_ui_text(lua_State* state) { return l_ui_text_impl(state, false, false); }
    static int l_ui_text_muted(lua_State* state) { return l_ui_text_impl(state, true, false); }
    static int l_ui_text_mono(lua_State* state) { return l_ui_text_impl(state, false, true); }

    static int l_ui_button(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        self->consume_widget(state);
        std::size_t len = 0;
        const char* label = luaL_checklstring(state, 1, &len);
        const double raw_w = luaL_optnumber(state, 2, 0.0);
        const double raw_h = luaL_optnumber(state, 3, 0.0);
        const float w = std::isfinite(raw_w) ? static_cast<float>(raw_w) : 0.0f;
        const float h = std::isfinite(raw_h) ? static_cast<float>(raw_h) : 0.0f;
        const bool clicked = self->active_backend->button(std::string_view(label, len), w, h);
        lua_pushboolean(state, clicked ? 1 : 0);
        return 1;
    }

    static int l_ui_slider(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        self->consume_widget(state);
        std::size_t len = 0;
        const char* label = luaL_checklstring(state, 1, &len);
        const double value = luaL_checknumber(state, 2);
        const double min_v = luaL_checknumber(state, 3);
        const double max_v = luaL_checknumber(state, 4);
        const auto [next_v, changed] =
            self->active_backend->slider(std::string_view(label, len), value, min_v, max_v);
        lua_pushnumber(state, next_v);
        lua_pushboolean(state, changed ? 1 : 0);
        return 2;
    }

    static int l_ui_checkbox(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        self->consume_widget(state);
        std::size_t len = 0;
        const char* label = luaL_checklstring(state, 1, &len);
        luaL_checktype(state, 2, LUA_TBOOLEAN);
        const bool value = lua_toboolean(state, 2) != 0;
        const auto [next_v, changed] =
            self->active_backend->checkbox(std::string_view(label, len), value);
        lua_pushboolean(state, next_v ? 1 : 0);
        lua_pushboolean(state, changed ? 1 : 0);
        return 2;
    }

    static int l_plot_begin(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        self->consume_widget(state);
        if (self->plot_open)
            luaL_error(state, "nested plot begin is not allowed");

        std::size_t len = 0;
        const char* title = luaL_checklstring(state, 1, &len);

        UiPlotOptions opts;
        if (!lua_isnoneornil(state, 2)) {
            luaL_checktype(state, 2, LUA_TTABLE);

            auto read_opt_float = [&](const char* key, float& target) {
                lua_pushstring(state, key);
                lua_rawget(state, 2);
                if (!lua_isnil(state, -1)) {
                    int isnum = 0;
                    const double v = lua_tonumberx(state, -1, &isnum);
                    if (!isnum || !std::isfinite(v)) {
                        lua_pop(state, 1);
                        luaL_error(state, "plot option '%s' must be a finite number", key);
                    }
                    target = static_cast<float>(v);
                }
                lua_pop(state, 1);
            };
            auto read_opt_string = [&](const char* key, std::string& target) {
                lua_pushstring(state, key);
                lua_rawget(state, 2);
                if (!lua_isnil(state, -1)) {
                    if (!lua_isstring(state, -1)) {
                        lua_pop(state, 1);
                        luaL_error(state, "plot option '%s' must be a string", key);
                    }
                    std::size_t slen = 0;
                    const char* s = lua_tolstring(state, -1, &slen);
                    target.assign(s, slen);
                }
                lua_pop(state, 1);
            };

            read_opt_float("width", opts.width);
            read_opt_float("height", opts.height);
            read_opt_string("x_label", opts.x_label);
            read_opt_string("y_label", opts.y_label);
        }

        const bool opened = self->active_backend->plot_begin(std::string_view(title, len), opts);
        self->plot_open = opened;
        lua_pushboolean(state, opened ? 1 : 0);
        return 1;
    }

    static int l_plot_line(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        std::size_t len = 0;
        const char* label = luaL_checklstring(state, 1, &len);

        const bool has_two_arrays = !lua_isnoneornil(state, 3);
        std::vector<double> xs;
        std::vector<double> ys;

        if (has_two_arrays) {
            luaL_checktype(state, 2, LUA_TTABLE);
            luaL_checktype(state, 3, LUA_TTABLE);
            const int nx = lua_objlen(state, 2);
            const int ny = lua_objlen(state, 3);
            const std::size_t count = static_cast<std::size_t>(std::max(0, std::min(nx, ny)));
            self->consume_plot_points(state, count);
            xs.resize(count);
            ys.resize(count);
            for (std::size_t i = 0; i < count; ++i) {
                lua_rawgeti(state, 2, static_cast<int>(i) + 1);
                int isnum_x = 0;
                const double xv = lua_tonumberx(state, -1, &isnum_x);
                lua_pop(state, 1);
                if (!isnum_x)
                    luaL_error(state, "plot line x array element %d must be a number", static_cast<int>(i) + 1);

                lua_rawgeti(state, 3, static_cast<int>(i) + 1);
                int isnum_y = 0;
                const double yv = lua_tonumberx(state, -1, &isnum_y);
                lua_pop(state, 1);
                if (!isnum_y)
                    luaL_error(state, "plot line y array element %d must be a number", static_cast<int>(i) + 1);

                xs[i] = xv;
                ys[i] = yv;
            }
        } else {
            luaL_checktype(state, 2, LUA_TTABLE);
            const int ny = lua_objlen(state, 2);
            const std::size_t count = static_cast<std::size_t>(std::max(0, ny));
            self->consume_plot_points(state, count);
            xs.resize(count);
            ys.resize(count);
            for (std::size_t i = 0; i < count; ++i) {
                lua_rawgeti(state, 2, static_cast<int>(i) + 1);
                int isnum_y = 0;
                const double yv = lua_tonumberx(state, -1, &isnum_y);
                lua_pop(state, 1);
                if (!isnum_y)
                    luaL_error(state, "plot line y array element %d must be a number", static_cast<int>(i) + 1);

                xs[i] = static_cast<double>(i);
                ys[i] = yv;
            }
        }

        const std::string_view label_sv(label, len);
        if (!self->plot_open) {
            self->consume_widget(state);
            UiPlotOptions default_opts;
            if (self->active_backend->plot_begin(label_sv, default_opts)) {
                self->active_backend->plot_line(label_sv, xs.data(), ys.data(), ys.size());
                self->active_backend->plot_finish();
            }
        } else {
            self->active_backend->plot_line(label_sv, xs.data(), ys.data(), ys.size());
        }
        return 0;
    }

    static int l_plot_finish(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        if (self->plot_open) {
            self->active_backend->plot_finish();
            self->plot_open = false;
        }
        return 0;
    }

    static int l_state_get(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        std::size_t len = 0;
        const char* id = luaL_checklstring(state, 1, &len);
        const std::string key(id, len);
        if (self->working_states.is_object()) {
            auto it = self->working_states.find(key);
            if (it != self->working_states.end()) {
                push_json_value(state, *it);
                return 1;
            }
        }
        lua_pushnil(state);
        return 1;
    }

    static int l_state_set(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        self->consume_command(state);

        std::size_t len = 0;
        const char* id = luaL_checklstring(state, 1, &len);
        const std::string key(id, len);

        nlohmann::json value;
        const int t = lua_type(state, 2);
        if (t == LUA_TBOOLEAN) {
            value = (lua_toboolean(state, 2) != 0);
        } else if (t == LUA_TNUMBER) {
            const double d = lua_tonumber(state, 2);
            if (!std::isfinite(d))
                luaL_error(state, "state value must be a finite number");
            value = d;
        } else if (t == LUA_TSTRING) {
            std::size_t slen = 0;
            const char* s = lua_tolstring(state, 2, &slen);
            value = std::string(s, slen);
        } else if (t == LUA_TTABLE) {
            const int n = lua_objlen(state, 2);
            if (n < 0 || static_cast<std::size_t>(n) > self->limits.max_plot_points)
                luaL_error(state, "state number array exceeds maximum length");
            nlohmann::json arr = nlohmann::json::array();
            for (int i = 1; i <= n; ++i) {
                lua_rawgeti(state, 2, i);
                int isnum = 0;
                const double d = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(d))
                    luaL_error(state, "state array elements must be finite numbers");
                arr.push_back(d);
            }
            // Reject tables with unexpected non-array keys.
            int total_keys = 0;
            lua_pushnil(state);
            while (lua_next(state, 2) != 0) {
                ++total_keys;
                lua_pop(state, 1);
                if (total_keys > n) {
                    lua_pop(state, 1);
                    luaL_error(state, "state table must be a contiguous number array");
                }
            }
            value = std::move(arr);
        } else {
            luaL_error(state, "state value must be number, boolean, string, or number array");
        }

        if (!self->working_states.is_object())
            self->working_states = nlohmann::json::object();
        self->working_states[key] = value;
        self->state_writes.push_back(UiStateWrite{key, std::move(value)});
        return 0;
    }

    static int l_params_get(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        std::size_t len = 0;
        const char* name = luaL_checklstring(state, 1, &len);
        const auto it = self->active_input->params.find(std::string(name, len));
        if (it == self->active_input->params.end()) {
            lua_pushnil(state);
            return 1;
        }
        lua_pushnumber(state, it->second);
        return 1;
    }

    static int l_sources_series(lua_State* state) {
        Impl* self = from_state(state);
        self->require_frame(state);
        std::size_t len = 0;
        const char* slot = luaL_checklstring(state, 1, &len);
        const auto it = self->active_input->series.find(std::string(slot, len));
        if (it == self->active_input->series.end()) {
            lua_pushnil(state);
            return 1;
        }
        const UiSeriesData& series = it->second;
        const std::size_t nx = series.x.size();
        const std::size_t ny = series.y.size();

        lua_createtable(state, 0, 2);

        lua_createtable(state, static_cast<int>(nx), 0);
        for (std::size_t i = 0; i < nx; ++i) {
            lua_pushnumber(state, series.x[i]);
            lua_rawseti(state, -2, static_cast<int>(i) + 1);
        }
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "x");

        lua_createtable(state, static_cast<int>(ny), 0);
        for (std::size_t i = 0; i < ny; ++i) {
            lua_pushnumber(state, series.y[i]);
            lua_rawseti(state, -2, static_cast<int>(i) + 1);
        }
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "y");

        lua_setreadonly(state, -1, 1);
        return 1;
    }

    static int setup_vm_protected(lua_State* state) {
        static const luaL_Reg kSafeLibs[] = {
            {"", luaopen_base},
            {LUA_MATHLIBNAME, luaopen_math},
            {LUA_STRLIBNAME, luaopen_string},
            {LUA_TABLIBNAME, luaopen_table},
            {LUA_UTF8LIBNAME, luaopen_utf8},
            {LUA_BITLIBNAME, luaopen_bit32},
            {LUA_VECLIBNAME, luaopen_vector},
            {LUA_BUFFERLIBNAME, luaopen_buffer},
            {nullptr, nullptr},
        };
        for (const luaL_Reg* lib = kSafeLibs; lib->func; ++lib) {
            lua_pushcfunction(state, lib->func, lib->name);
            lua_pushstring(state, lib->name);
            lua_call(state, 1, 0);
        }

        static constexpr const char* kStripGlobals[] = {
            "print", "getfenv", "setfenv", "gcinfo", "newproxy",
        };
        for (const char* name : kStripGlobals) {
            lua_pushnil(state);
            lua_setglobal(state, name);
        }

        static const luaL_Reg kUiFuncs[] = {
            {"text", &l_ui_text},
            {"text_muted", &l_ui_text_muted},
            {"text_mono", &l_ui_text_mono},
            {"button", &l_ui_button},
            {"slider", &l_ui_slider},
            {"checkbox", &l_ui_checkbox},
            {nullptr, nullptr},
        };
        static const luaL_Reg kPlotFuncs[] = {
            {"begin", &l_plot_begin},
            {"line", &l_plot_line},
            {"finish", &l_plot_finish},
            {nullptr, nullptr},
        };
        static const luaL_Reg kStateFuncs[] = {
            {"get", &l_state_get},
            {"set", &l_state_set},
            {nullptr, nullptr},
        };
        static const luaL_Reg kParamsFuncs[] = {
            {"get", &l_params_get},
            {nullptr, nullptr},
        };
        static const luaL_Reg kSourcesFuncs[] = {
            {"series", &l_sources_series},
            {nullptr, nullptr},
        };

        register_table_funcs(state, "ui", kUiFuncs);
        register_table_funcs(state, "plot", kPlotFuncs);
        register_table_funcs(state, "state", kStateFuncs);
        register_table_funcs(state, "params", kParamsFuncs);
        register_table_funcs(state, "sources", kSourcesFuncs);

        luaL_sandbox(state);
        return 0;
    }

    static int create_sandboxed_thread_protected(lua_State* state) {
        Impl* self = from_state(state);
        self->T = lua_newthread(state);
        self->thread_ref = lua_ref(state, -1);
        lua_pop(state, 1);
        luaL_sandboxthread(self->T);
        return 0;
    }

    static int call_draw_protected(lua_State* state) {
        Impl* self = from_state(state);
        const UiFrameInput& in = *self->active_input;

        lua_getref(state, self->draw_ref);

        lua_createtable(state, 0, 6);
        lua_pushnumber(state, static_cast<double>(in.width));
        lua_setfield(state, -2, "width");
        lua_pushnumber(state, static_cast<double>(in.height));
        lua_setfield(state, -2, "height");
        lua_pushnumber(state, static_cast<double>(in.dt));
        lua_setfield(state, -2, "dt");
        lua_pushnumber(state, static_cast<double>(in.frame));
        lua_setfield(state, -2, "frame");
        if (in.step.has_value()) {
            lua_pushnumber(state, static_cast<double>(*in.step));
        } else {
            lua_pushnil(state);
        }
        lua_setfield(state, -2, "step");
        lua_pushboolean(state, in.viewer_only ? 1 : 0);
        lua_setfield(state, -2, "viewer_only");
        lua_setreadonly(state, -1, 1);

        lua_call(state, 1, 0);
        return 0;
    }

    UiDiagnostic classify_runtime_error(int rc, lua_State* err_state) {
        UiDiagnostic d;
        std::string raw_msg;
        if (rc != LUA_OK && err_state && lua_gettop(err_state) > 0 && lua_isstring(err_state, -1)) {
            std::size_t slen = 0;
            const char* s = lua_tolstring(err_state, -1, &slen);
            raw_msg.assign(s, slen);
        }
        d.line = parse_luau_error_line(raw_msg);

        if (rc == LUA_ERRMEM || memory.exceeded) {
            d.code = caliper_codes::kProgramUiOverMemory;
            d.message = raw_msg.empty()
                ? ("UI piece exceeded memory limit (" + std::to_string(limits.max_memory_bytes) + " bytes).")
                : raw_msg;
        } else if (steps_exceeded) {
            d.code = caliper_codes::kProgramUiOverSteps;
            d.message = raw_msg.empty()
                ? ("UI piece exceeded per-frame step limit (" + std::to_string(limits.max_steps) + ").")
                : raw_msg;
        } else if (time_exceeded) {
            d.code = caliper_codes::kProgramUiOverTime;
            d.message = raw_msg.empty()
                ? "UI piece exceeded per-frame time budget."
                : raw_msg;
        } else if (limits_exceeded) {
            d.code = caliper_codes::kProgramUiOverLimits;
            d.message = !limits_error_msg.empty() ? limits_error_msg : raw_msg;
        } else {
            d.code = caliper_codes::kProgramUiError;
            d.message = raw_msg.empty() ? "UI piece runtime error." : raw_msg;
        }
        return d;
    }
};

UiVm::UiVm() : impl_(std::make_unique<Impl>()) {}
UiVm::~UiVm() = default;

bool UiVm::load(std::string_view source, const UiFrameLimits& lim) {
    impl_->close();
    impl_->diagnostic = UiDiagnostic{};
    impl_->limits = lim;
    impl_->memory.peak_bytes = impl_->memory.current_bytes;
    impl_->memory.max_bytes = lim.max_memory_bytes;
    impl_->memory.exceeded = false;

    const UiCheckResult checked = check_and_compile_ui_piece(source);
    if (!checked.ok()) {
        impl_->diagnostic = checked.diagnostic;
        return false;
    }

    impl_->L = lua_newstate(&budgeted_alloc, &impl_->memory);
    if (!impl_->L) {
        impl_->diagnostic.code = impl_->memory.exceeded
            ? caliper_codes::kProgramUiOverMemory
            : caliper_codes::kProgramUiError;
        impl_->diagnostic.message = impl_->memory.exceeded
            ? "UI piece exceeded memory limit during VM creation."
            : "Failed to create Luau VM state.";
        return false;
    }

    lua_callbacks(impl_->L)->userdata = impl_.get();

    // Open safe libraries, strip unsafe globals, register host tables, and sandbox.
    lua_pushcfunction(impl_->L, &Impl::setup_vm_protected, "caliper_vm_setup");
    int rc = lua_pcall(impl_->L, 0, 0, 0);
    if (rc != LUA_OK || impl_->memory.exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->L);
        impl_->close();
        return false;
    }

    // Create sandboxed script thread.
    lua_pushcfunction(impl_->L, &Impl::create_sandboxed_thread_protected, "caliper_thread_setup");
    rc = lua_pcall(impl_->L, 0, 0, 0);
    if (rc != LUA_OK || !impl_->T || impl_->memory.exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->L);
        impl_->close();
        return false;
    }

    // Load compiled bytecode onto the sandboxed thread.
    const int load_rc = luau_load(
        impl_->T,
        kUiChunkName,
        checked.bytecode.data(),
        checked.bytecode.size(),
        0);
    if (load_rc != 0) {
        impl_->diagnostic = impl_->classify_runtime_error(LUA_ERRRUN, impl_->T);
        impl_->close();
        return false;
    }

    // Execute module chunk once under step/time budgets.
    impl_->steps = 0;
    impl_->steps_exceeded = false;
    impl_->time_exceeded = false;
    impl_->limits_exceeded = false;
    impl_->limits_error_msg.clear();
    impl_->frame_start = std::chrono::steady_clock::now();
    lua_callbacks(impl_->L)->interrupt = &Impl::step_interrupt;

    rc = lua_pcall(impl_->T, 0, 1, 0);
    lua_callbacks(impl_->L)->interrupt = nullptr;

    if (rc != LUA_OK || impl_->memory.exceeded || impl_->steps_exceeded ||
        impl_->time_exceeded || impl_->limits_exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->T);
        impl_->close();
        return false;
    }

    // Resolve exported `draw` function from returned table or thread global `draw`.
    bool found_draw = false;
    if (lua_istable(impl_->T, -1)) {
        lua_pushstring(impl_->T, "draw");
        lua_rawget(impl_->T, -2);
        if (lua_isfunction(impl_->T, -1)) {
            impl_->draw_ref = lua_ref(impl_->T, -1);
            found_draw = true;
        }
        lua_pop(impl_->T, 1);
    }
    lua_pop(impl_->T, 1);

    if (!found_draw) {
        lua_getglobal(impl_->T, "draw");
        if (lua_isfunction(impl_->T, -1)) {
            impl_->draw_ref = lua_ref(impl_->T, -1);
            found_draw = true;
        }
        lua_pop(impl_->T, 1);
    }

    if (!found_draw) {
        impl_->diagnostic.code = caliper_codes::kProgramUiError;
        impl_->diagnostic.message =
            "UI piece must return a table with a draw(ctx) function or define a draw(ctx) function.";
        impl_->close();
        return false;
    }

    impl_->ready = true;
    return true;
}

UiFrameResult UiVm::frame(const UiFrameInput& input, UiBackend& backend) {
    UiFrameResult out;
    out.memory_bytes = impl_->memory.current_bytes;
    out.peak_memory_bytes = impl_->memory.peak_bytes;

    if (!impl_->diagnostic.ok()) {
        out.error = impl_->diagnostic;
        return out;
    }
    if (!impl_->ready || !impl_->L || !impl_->T || impl_->draw_ref == LUA_NOREF) {
        out.error.code = caliper_codes::kProgramUiError;
        out.error.message = "UI piece VM is not loaded.";
        return out;
    }

    impl_->steps = 0;
    impl_->steps_exceeded = false;
    impl_->time_exceeded = false;
    impl_->limits_exceeded = false;
    impl_->limits_error_msg.clear();
    impl_->widgets_drawn = 0;
    impl_->plot_points_drawn = 0;
    impl_->plot_open = false;
    impl_->state_writes.clear();
    impl_->working_states = input.states.is_object() ? input.states : nlohmann::json::object();
    impl_->active_input = &input;
    impl_->active_backend = &backend;
    impl_->frame_start = std::chrono::steady_clock::now();

    const int base_top = lua_gettop(impl_->T);

    struct FrameCleanup {
        Impl* impl;
        int top;
        ~FrameCleanup() {
            if (impl->L)
                lua_callbacks(impl->L)->interrupt = nullptr;
            if (impl->T)
                lua_settop(impl->T, top);
            impl->active_input = nullptr;
            impl->active_backend = nullptr;
        }
    } cleanup{impl_.get(), base_top};

    lua_callbacks(impl_->L)->interrupt = &Impl::step_interrupt;
    lua_pushcfunction(impl_->T, &Impl::call_draw_protected, "caliper_draw_trampoline");
    const int rc = lua_pcall(impl_->T, 0, 0, 0);
    lua_callbacks(impl_->L)->interrupt = nullptr;

    out.steps_used = impl_->steps;
    out.memory_bytes = impl_->memory.current_bytes;
    out.peak_memory_bytes = impl_->memory.peak_bytes;
    out.widgets_drawn = impl_->widgets_drawn;
    out.plot_points_drawn = impl_->plot_points_drawn;

    if (rc != LUA_OK || impl_->memory.exceeded || impl_->steps_exceeded ||
        impl_->time_exceeded || impl_->limits_exceeded) {
        out.error = impl_->classify_runtime_error(rc, impl_->T);
        impl_->diagnostic = out.error;
        return out;
    }

    // If a script opened a plot and returned cleanly without closing it, close it safely.
    if (impl_->plot_open) {
        backend.plot_finish();
        impl_->plot_open = false;
    }

    out.state_writes = std::move(impl_->state_writes);
    return out;
}

const UiDiagnostic& UiVm::diagnostic() const { return impl_->diagnostic; }
bool UiVm::ready() const { return impl_->ready && impl_->diagnostic.ok(); }
std::size_t UiVm::current_memory_bytes() const { return impl_->memory.current_bytes; }
std::size_t UiVm::peak_memory_bytes() const { return impl_->memory.peak_bytes; }

}  // namespace caliper_ui
