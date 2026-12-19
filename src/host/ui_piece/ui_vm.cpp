#include "../../builder/load_log.h"
#include "ui_piece/ui_clock.h"
#include "ui_piece/ui_vm_internal.h"
#include "ui_piece/ui_audio_defs.h"
#include "ui_piece/ui_audio_vm.h"
#ifndef __EMSCRIPTEN__
#include "ui_piece/ui_bytecode_cache.h"
#endif
#include "ui_piece/ui_defs.h"
#include "ui_piece/ui_host_modules.h"

#include "audio/audio_gate.h"
#include "caliper_codes.gen.h"
#include "gfx/colormap_coeffs.h"
#include "gfx/colormap_tables.h"
#include "scene/scene_palette.h"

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

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

LUAU_FASTINT(DebugLuauTypeFunctionRuntimeHeapLimit)
LUAU_DYNAMIC_FASTFLAG(LuauGcHeapShrinkFix)

namespace caliper_ui {
namespace {

#ifndef __EMSCRIPTEN__
// Construct before the first worker starts. Retired workers join at shutdown.
UiBytecodeCache ui_bytecode_cache;
#endif

constexpr const char* kUiModuleName = "ui.luau";
constexpr const char* kUiChunkName = "=ui.luau";
constexpr int kTypeFunctionHeapLimitBytes = 4 * 1024 * 1024;
constexpr int kMaxJsonNestingDepth = 32;
constexpr int kCmdArgsMaxDepth = 8;
constexpr std::size_t kCmdArgsMaxContainerEntries = 256;
constexpr std::size_t kCmdArgsMaxTotalScalars = limits::kCmdArrayValuesMax + kCmdArgsMaxContainerEntries;
constexpr std::size_t kCmdArgsMaxTables = kCmdArgsMaxContainerEntries;
constexpr std::size_t kCmdNameMaxBytes = 64;
constexpr std::size_t kPickAnnotationMaxBytes = 256;
constexpr std::size_t kPickFieldsMaxKeys = 32;
constexpr std::size_t kPickFieldKeyMaxBytes = 64;
constexpr std::size_t kPickKeysMax = 4096;
constexpr double kMaxSafeInt = 9007199254740991.0;

bool same_pick_key_set(const UiPickData& a, const UiPickData& b) {
    if (a.key != b.key)
        return false;
    if (a.keys != b.keys)
        return false;
    if (a.index != b.index)
        return false;
    return true;
}

bool is_valid_command_name(std::string_view name) {
    if (name.empty() || name.size() > kCmdNameMaxBytes)
        return false;
    const std::size_t dot = name.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= name.size())
        return false;
    if (name.find('.', dot + 1) != std::string_view::npos)
        return false;

    const std::string_view group = name.substr(0, dot);
    if (group[0] < 'a' || group[0] > 'z')
        return false;
    for (std::size_t i = 1; i < group.size(); ++i) {
        const char c = group[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (!ok)
            return false;
    }

    const std::string_view verb = name.substr(dot + 1);
    if (verb[0] < 'a' || verb[0] > 'z')
        return false;
    for (std::size_t i = 1; i < verb.size(); ++i) {
        const char c = verb[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
        if (!ok)
            return false;
    }
    return true;
}

struct CmdJsonBudget {
    std::size_t scalars = 0;
    std::size_t tables = 0;
    std::size_t max_array_values = limits::kCmdArrayValuesMax;
    std::size_t max_total_scalars = limits::kCmdArrayValuesMax + kCmdArgsMaxContainerEntries;
    std::size_t max_buffer_bytes = limits::kCmdBufferBytesMax;
    std::size_t peak_array_values = 0;
    std::size_t buffer_bytes = 0;
    UiVm::Impl* owner = nullptr;
    std::map<std::string, std::shared_ptr<const std::vector<std::uint8_t>>>* buffers = nullptr;
};

nlohmann::json lua_table_to_cmd_json(
    lua_State* state,
    int idx,
    int depth,
    std::vector<const void*>& ancestors,
    CmdJsonBudget& budget);

nlohmann::json lua_value_to_cmd_json(
    lua_State* state,
    int idx,
    int depth,
    std::vector<const void*>& ancestors,
    CmdJsonBudget& budget) {
    const int abs_idx = lua_absindex(state, idx);
    const int t = lua_type(state, abs_idx);
    if (t == LUA_TTABLE)
        return lua_table_to_cmd_json(state, abs_idx, depth + 1, ancestors, budget);
    if (++budget.scalars > budget.max_total_scalars)
        luaL_error(state, "cmd.run args exceeds maximum total scalar values (%zu)", budget.max_total_scalars);
    if (t == LUA_TNIL)
        return nullptr;
    if (t == LUA_TBOOLEAN)
        return lua_toboolean(state, abs_idx) != 0;
    if (t == LUA_TNUMBER) {
        const double d = lua_tonumber(state, abs_idx);
        if (!std::isfinite(d))
            luaL_error(state, "cmd.run args numbers must be finite");
        if (std::floor(d) == d && std::fabs(d) <= kMaxSafeInt)
            return static_cast<std::int64_t>(d);
        return d;
    }
    if (t == LUA_TSTRING) {
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, abs_idx, &slen);
        if (slen > limits::kInputTextBytesMax)
            luaL_error(state, "cmd.run args string exceeds maximum byte length");
        return std::string(s, slen);
    }

    if (t == LUA_TBUFFER)
        luaL_error(state, "cmd.run args buffer values must appear as top-level named fields");

    luaL_error(state, "cmd.run args values must be booleans, finite numbers, strings, buffers, or tables");
    return nullptr;
}

nlohmann::json lua_table_to_cmd_json(
    lua_State* state,
    int idx,
    int depth,
    std::vector<const void*>& ancestors,
    CmdJsonBudget& budget) {
    if (depth > kCmdArgsMaxDepth)
        luaL_error(state, "cmd.run args exceeds maximum nesting depth (%d)", kCmdArgsMaxDepth);
    if (++budget.tables > kCmdArgsMaxTables)
        luaL_error(state, "cmd.run args exceeds maximum table count (%zu)", kCmdArgsMaxTables);

    const int abs_idx = lua_absindex(state, idx);
    const void* table_ptr = lua_topointer(state, abs_idx);
    if (table_ptr != nullptr &&
        std::find(ancestors.begin(), ancestors.end(), table_ptr) != ancestors.end()) {
        luaL_error(state, "cmd.run args must not contain cyclic tables");
    }

    struct AncestorGuard {
        std::vector<const void*>& stack;
        bool pushed = false;
        AncestorGuard(std::vector<const void*>& s, const void* p) : stack(s) {
            if (p != nullptr) {
                stack.push_back(p);
                pushed = true;
            }
        }
        ~AncestorGuard() {
            if (pushed)
                stack.pop_back();
        }
    } guard(ancestors, table_ptr);

    std::size_t total_keys = 0;
    bool has_string_key = false;
    bool has_int_key = false;
    bool all_number_values = true;
    std::size_t max_int_key = 0;

    lua_pushnil(state);
    while (lua_next(state, abs_idx) != 0) {
        ++total_keys;
        const int kt = lua_type(state, -2);
        const int vt = lua_type(state, -1);
        if (vt != LUA_TNUMBER)
            all_number_values = false;
        if (kt == LUA_TSTRING) {
            has_string_key = true;
        } else if (kt == LUA_TNUMBER) {
            const double kd = lua_tonumber(state, -2);
            if (!std::isfinite(kd) || std::floor(kd) != kd || kd < 1.0 || kd > kMaxSafeInt ||
                kd >= static_cast<double>(std::numeric_limits<std::size_t>::max())) {
                lua_pop(state, 2);
                luaL_error(state, "cmd.run args array indices must be contiguous integers 1..n");
            }
            has_int_key = true;
            const std::size_t ki = static_cast<std::size_t>(kd);
            if (ki > max_int_key)
                max_int_key = ki;
        } else {
            lua_pop(state, 2);
            luaL_error(state, "cmd.run args table keys must be strings or 1..n integers");
        }
        const bool flat_numeric_array = (depth > 1) && has_int_key && !has_string_key && all_number_values;
        const std::size_t max_entries = flat_numeric_array ? budget.max_array_values : kCmdArgsMaxContainerEntries;
        if (total_keys > max_entries) {
            lua_pop(state, 2);
            if (budget.owner && flat_numeric_array)
                budget.owner->consume_guard(state, std::max(total_keys, static_cast<std::size_t>(lua_objlen(state, abs_idx))),
                    budget.max_array_values, budget.owner->cmd_array_values_max_used, "command array values");
            luaL_error(state, "cmd.run args container exceeds maximum size (%zu)", max_entries);
        }
        lua_pop(state, 1);
    }

    if (depth == 1 && has_int_key)
        luaL_error(state, "cmd.run args must be a string-keyed table");
    if (has_string_key && has_int_key)
        luaL_error(state, "cmd.run args table cannot mix string and integer keys");

    if (total_keys > 0 && has_int_key) {
        if (max_int_key != total_keys)
            luaL_error(state, "cmd.run args array indices must be contiguous integers 1..n");
        if (all_number_values && budget.owner)
            budget.owner->consume_guard(state, total_keys, budget.max_array_values,
                                        budget.owner->cmd_array_values_max_used, "command array values");
        nlohmann::json arr = nlohmann::json::array();
        if (all_number_values)
            arr.get_ref<nlohmann::json::array_t&>().reserve(total_keys);
        for (std::size_t i = 1; i <= total_keys; ++i) {
            lua_rawgeti(state, abs_idx, static_cast<int>(i));
            arr.push_back(lua_value_to_cmd_json(state, -1, depth, ancestors, budget));
            lua_pop(state, 1);
        }
        return arr;
    }

    nlohmann::json obj = nlohmann::json::object();
    lua_pushnil(state);
    while (lua_next(state, abs_idx) != 0) {
        std::size_t klen = 0;
        const char* k = lua_tolstring(state, -2, &klen);
        if (klen > limits::kInputTextBytesMax) {
            lua_pop(state, 2);
            luaL_error(state, "cmd.run args key exceeds maximum byte length");
        }
        std::string key(k, klen);
        if (depth == 1 && lua_isbuffer(state, -1) && budget.buffers != nullptr) {
            std::size_t blen = 0;
            const void* ptr = lua_tobuffer(state, -1, &blen);
            if (blen > budget.max_buffer_bytes || budget.buffer_bytes > budget.max_buffer_bytes - blen) {
                const std::size_t attempted =
                    (blen > std::numeric_limits<std::size_t>::max() - budget.buffer_bytes)
                        ? std::numeric_limits<std::size_t>::max()
                        : (budget.buffer_bytes + blen);
                if (budget.owner && attempted > budget.owner->cmd_buffer_bytes_used)
                    budget.owner->cmd_buffer_bytes_used = attempted;
                lua_pop(state, 2);
                if (budget.owner) {
                    budget.owner->limits_exceeded = true;
                    budget.owner->limits_error_msg =
                        "UI piece exceeded maximum command buffer payload (" +
                        std::to_string(budget.max_buffer_bytes) + " bytes).";
                    luaL_error(state, "%s", budget.owner->limits_error_msg.c_str());
                }
                luaL_error(state, "cmd.run args buffer exceeds maximum byte length (%zu)", budget.max_buffer_bytes);
            }
            auto vec = std::make_shared<std::vector<std::uint8_t>>(blen);
            if (blen > 0 && ptr)
                std::memcpy(vec->data(), ptr, blen);
            budget.buffer_bytes += blen;
            if (budget.owner && budget.buffer_bytes > budget.owner->cmd_buffer_bytes_used)
                budget.owner->cmd_buffer_bytes_used = budget.buffer_bytes;
            (*budget.buffers)[std::move(key)] = std::move(vec);
        } else {
            obj[std::move(key)] = lua_value_to_cmd_json(state, -1, depth, ancestors, budget);
        }
        lua_pop(state, 1);
    }
    return obj;
}

std::uint32_t pack_rgba(float r, float g, float b) {
    auto q = [](float x) -> std::uint32_t {
        if (x < 0.0f) x = 0.0f;
        if (x > 1.0f) x = 1.0f;
        return static_cast<std::uint32_t>(x * 255.0f + 0.5f);
    };
    return q(r) | (q(g) << 8) | (q(b) << 16) | (0xffu << 24);
}

void gen_poly(std::uint32_t* lut, const float c[7][3]) {
    for (int i = 0; i < 256; ++i) {
        const float t = i / 255.0f;
        float r = c[0][0], g = c[0][1], b = c[0][2], tp = 1.0f;
        for (int k = 1; k < 7; ++k) {
            tp *= t;
            r += c[k][0] * tp;
            g += c[k][1] * tp;
            b += c[k][2] * tp;
        }
        lut[i] = pack_rgba(r, g, b);
    }
}

void gen_rdbu(std::uint32_t* lut) {
    const auto& a = caliper_gfx::cmap::kRdbuAnchors;
    for (int i = 0; i < 256; ++i) {
        const float p = (i / 255.0f) * 10.0f;
        int lo = static_cast<int>(p);
        if (lo > 9) lo = 9;
        const float f = p - static_cast<float>(lo);
        const float r = a[lo][0] + (a[lo + 1][0] - a[lo][0]) * f;
        const float g = a[lo][1] + (a[lo + 1][1] - a[lo][1]) * f;
        const float b = a[lo][2] + (a[lo + 1][2] - a[lo][2]) * f;
        lut[i] = pack_rgba(r / 255.0f, g / 255.0f, b / 255.0f);
    }
}

struct BuiltinUiColormaps {
    std::uint32_t viridis[256];
    std::uint32_t magma[256];
    std::uint32_t rdbu[256];
    std::uint32_t greys[256];

    BuiltinUiColormaps() {
        gen_poly(viridis, caliper_gfx::cmap::kViridisPoly);
        gen_poly(magma, caliper_gfx::cmap::kMagmaPoly);
        gen_rdbu(rdbu);
        for (std::uint32_t i = 0; i < 256; ++i)
            greys[i] = 0xff000000u | (i << 16) | (i << 8) | i;
    }
};

const std::uint32_t* lookup_colormap_lut(std::string_view name) {
    static const BuiltinUiColormaps s_cmaps;
    if (name == "viridis") return s_cmaps.viridis;
    if (name == "magma") return s_cmaps.magma;
    if (name == "rdbu") return s_cmaps.rdbu;
    if (name == "greys") return s_cmaps.greys;
    if (name == "cividis") return caliper_gfx::cmap::k_cividis;
    if (name == "inferno") return caliper_gfx::cmap::k_inferno;
    if (name == "plasma") return caliper_gfx::cmap::k_plasma;
    if (name == "turbo") return caliper_gfx::cmap::k_turbo;
    if (name == "twilight") return caliper_gfx::cmap::k_twilight;
    if (name == "coolwarm") return caliper_gfx::cmap::k_coolwarm;
    if (name == "batlow") return caliper_gfx::cmap::k_batlow;
    if (name == "vik") return caliper_gfx::cmap::k_vik;
    if (name == "roma") return caliper_gfx::cmap::k_roma;
    if (name == "oslo") return caliper_gfx::cmap::k_oslo;
    if (name == "lajolla") return caliper_gfx::cmap::k_lajolla;
    if (name == "berlin") return caliper_gfx::cmap::k_berlin;
    return nullptr;
}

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

void* budgeted_alloc(void* ud, void* ptr, std::size_t osize, std::size_t nsize) {
    auto* budget = static_cast<MemoryBudget*>(ud);
    if (nsize == 0) {
        if (ptr) {
            budget->current_bytes -= osize;
            if (budget->current_bytes < budget->last_collected_live_bytes)
                budget->last_collected_live_bytes = budget->current_bytes;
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
    if (budget->current_bytes < budget->last_collected_live_bytes)
        budget->last_collected_live_bytes = budget->current_bytes;
    if (budget->current_bytes > budget->peak_bytes)
        budget->peak_bytes = budget->current_bytes;
    return next;
}

int parse_luau_error_line(std::string_view msg) {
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

int l_state_get(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* id = luaL_checklstring(state, 1, &len);
    const std::string key(id, len);
    self->record_state_read(key);
    self->active_backend->area_link_read(UiLinkReadKind::state, key);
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

std::size_t json_native_bytes(const nlohmann::json& j) {
    std::size_t bytes = sizeof(nlohmann::json);
    if (j.is_string()) {
        bytes += j.get_ref<const std::string&>().size();
    } else if (j.is_array()) {
        for (const auto& e : j) bytes += json_native_bytes(e);
    } else if (j.is_object()) {
        for (auto it = j.begin(); it != j.end(); ++it) bytes += it.key().size() + json_native_bytes(it.value());
    }
    return bytes;
}

int l_state_set(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);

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
        if (slen > limits::kInputTextBytesMax)
            luaL_error(state, "state string exceeds maximum byte length");
        value = std::string(s, slen);
    } else if (t == LUA_TTABLE) {
        const int n = lua_objlen(state, 2);
        if (static_cast<std::size_t>(std::max(n, 0)) > limits::kPlotPointsMax)
            luaL_error(state, "state array exceeds maximum length");
        nlohmann::json arr = nlohmann::json::array();
        for (int i = 1; i <= n; ++i) {
            lua_rawgeti(state, 2, i);
            const int et = lua_type(state, -1);
            if (et == LUA_TNUMBER) {
                const double d = lua_tonumber(state, -1);
                lua_pop(state, 1);
                if (!std::isfinite(d))
                    luaL_error(state, "state array elements must be finite numbers, strings, or booleans");
                arr.push_back(d);
            } else if (et == LUA_TSTRING) {
                std::size_t slen = 0;
                const char* s = lua_tolstring(state, -1, &slen);
                if (slen > limits::kInputTextBytesMax) {
                    lua_pop(state, 1);
                    luaL_error(state, "state array string exceeds maximum byte length");
                }
                arr.push_back(std::string(s, slen));
                lua_pop(state, 1);
            } else if (et == LUA_TBOOLEAN) {
                const bool b = (lua_toboolean(state, -1) != 0);
                lua_pop(state, 1);
                arr.push_back(b);
            } else {
                lua_pop(state, 1);
                luaL_error(state, "state array elements must be finite numbers, strings, or booleans");
            }
        }
        int total_keys = 0;
        lua_pushnil(state);
        while (lua_next(state, 2) != 0) {
            ++total_keys;
            lua_pop(state, 1);
            if (total_keys > n) {
                lua_pop(state, 1);
                luaL_error(state, "state table must be a contiguous array");
            }
        }
        value = std::move(arr);
    } else {
        luaL_error(state, "state value must be number, boolean, string, or scalar array");
    }

    self->consume_command(state);

    if (!self->working_states.is_object())
        self->working_states = nlohmann::json::object();
    if (!self->working_states.contains(key) || self->working_states[key] != value)
        self->active_backend->area_link_write();
    self->working_states[key] = value;
    // The value lives twice in native memory: in the working states and in the write for the host.
    self->state_bytes_used += 2 * json_native_bytes(value) + key.size();
    self->state_writes.push_back(UiStateWrite{key, std::move(value)});
    return 0;
}

int l_params_get(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* name = luaL_checklstring(state, 1, &len);
    const std::string key(name, len);
    self->record_param_read(key);
    self->active_backend->area_link_read(UiLinkReadKind::param, key);
    const auto it = self->active_input->params.find(key);
    if (it == self->active_input->params.end()) {
        lua_pushnil(state);
        return 1;
    }
    lua_pushnumber(state, it->second);
    return 1;
}

int l_sources_series(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* slot = luaL_checklstring(state, 1, &len);
    const std::string slot_name(slot, len);
    self->active_backend->area_link_read(UiLinkReadKind::source, slot_name);
    if (self->active_input->source_read) self->active_input->source_read(slot_name);
    const auto it = self->active_input->series.find(slot_name);
    if (it == self->active_input->series.end()) {
        self->record_missing_source(slot_name, "sources.series(" + slot_name + ")");
        lua_pushnil(state);
        return 1;
    }
    const UiSeriesData& series = it->second;
    const std::size_t nx = series.x.size();
    const std::size_t ny = series.y.size();
    if (std::min(nx, ny) == 0)
        self->record_empty_source("sources.series(" + slot_name + ")");

    self->reclaim_if_pressured(state, (nx + ny) * 32 + 256);

    bool found_nan = false;
    lua_createtable(state, 0, 2);

    lua_createtable(state, static_cast<int>(nx), 0);
    for (std::size_t i = 0; i < nx; ++i) {
        if (!std::isfinite(series.x[i]))
            found_nan = true;
        lua_pushnumber(state, series.x[i]);
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "x");

    lua_createtable(state, static_cast<int>(ny), 0);
    for (std::size_t i = 0; i < ny; ++i) {
        if (!std::isfinite(series.y[i]))
            found_nan = true;
        lua_pushnumber(state, series.y[i]);
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "y");

    if (found_nan)
        self->record_nan_source("sources.series(" + slot_name + ")");

    lua_setreadonly(state, -1, 1);
    return 1;
}

int l_sources_series_bounds(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::string slot = luaL_checkstring(state, 1);
    self->active_backend->area_link_read(UiLinkReadKind::source, slot);
    const auto it = self->active_input->series.find(slot);
    if (it == self->active_input->series.end()) {
        self->record_missing_source(slot, "sources.series_bounds(" + slot + ")");
        lua_pushnil(state);
        return 1;
    }
    lua_createtable(state, 0, 5);
    const auto& series = it->second;
    const auto count = std::min(series.x.size(), series.y.size());
    lua_pushnumber(state, static_cast<double>(count));
    lua_setfield(state, -2, "count");
    auto bounds = [&](const std::vector<double>& values, bool log, const char* lo_key, const char* hi_key) {
        double lo = std::numeric_limits<double>::infinity();
        double hi = -lo;
        for (std::size_t i = 0; i < count; ++i) {
            const double v = values[i];
            if (!std::isfinite(v) || (log && v <= 0)) continue;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        if (hi >= lo) {
            lua_pushnumber(state, lo); lua_setfield(state, -2, lo_key);
            lua_pushnumber(state, hi); lua_setfield(state, -2, hi_key);
        }
    };
    bounds(series.x, lua_toboolean(state, 2), "x_min", "x_max");
    bounds(series.y, lua_toboolean(state, 3), "y_min", "y_max");
    return 1;
}

int l_sources_series_nearest(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::string slot = luaL_checkstring(state, 1);
    const double target = luaL_checknumber(state, 2);
    self->active_backend->area_link_read(UiLinkReadKind::source, slot);
    const auto it = self->active_input->series.find(slot);
    if (it == self->active_input->series.end()) {
        self->record_missing_source(slot, "sources.series_nearest(" + slot + ")");
        lua_pushnil(state); lua_pushnil(state);
        return 2;
    }
    const auto& series = it->second;
    const auto count = std::min(series.x.size(), series.y.size());
    std::size_t best = count;
    double distance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < count; ++i) {
        const double d = std::abs(series.x[i] - target);
        if (std::isfinite(d) && std::isfinite(series.y[i]) &&
            (d < distance || (d == distance && best < count && series.x[i] > series.x[best]))) {
            best = i;
            distance = d;
        }
    }
    if (best == count) { lua_pushnil(state); lua_pushnil(state); }
    else { lua_pushnumber(state, series.x[best]); lua_pushnumber(state, series.y[best]); }
    return 2;
}

int l_sources_tensor_step(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::string_view slot = luaL_checkstring(state, 1);
    for (const auto& source : self->active_input->bound_sources) {
        if (source.slot == slot && source.step && source.state == caliper::SourceState::ready) {
            lua_pushnumber(state, static_cast<double>(*source.step));
            return 1;
        }
    }
    lua_pushnil(state);
    return 1;
}

int l_sources_tensor_generation(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const auto it = self->active_input->tensors.find(luaL_checkstring(state, 1));
    if (it == self->active_input->tensors.end()) lua_pushnil(state);
    else lua_pushnumber(state, static_cast<double>(it->second.generation));
    return 1;
}

int l_sources_evaluation_id(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    const std::string_view slot = luaL_checkstring(state, 1);
    for (const auto& source : self->active_input->bound_sources) {
        if (source.slot == slot && source.state == caliper::SourceState::ready && !source.evaluation_id.empty()) {
            lua_pushlstring(state, source.evaluation_id.data(), source.evaluation_id.size());
            if (source.parent_evaluation.empty()) lua_pushnil(state);
            else lua_pushlstring(state, source.parent_evaluation.data(), source.parent_evaluation.size());
            return 2;
        }
    }
    lua_pushnil(state);
    return 1;
}

int l_sources_tensor(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* slot = luaL_checklstring(state, 1, &len);
    const std::string slot_name(slot, len);
    self->active_backend->area_link_read(UiLinkReadKind::source, slot_name);
    if (self->active_input->source_read) self->active_input->source_read(slot_name);
    const auto it = self->active_input->tensors.find(slot_name);
    UiTensorData fallback_tensor;
    const UiTensorData* entry_ptr = nullptr;
    UiRawSource raw;
    if (it != self->active_input->tensors.end()) {
        entry_ptr = &it->second;
    } else if (resolve_ui_raw_source(*self->active_input, slot_name, &raw) &&
               raw.data != nullptr && !raw.shape.empty()) {
        fallback_tensor.shape = raw.shape;
        switch (raw.dtype) {
            case UiRawDType::u8: fallback_tensor.dtype = "u8"; break;
            case UiRawDType::i8: fallback_tensor.dtype = "i8"; break;
            case UiRawDType::u16: fallback_tensor.dtype = "u16"; break;
            case UiRawDType::i16: fallback_tensor.dtype = "i16"; break;
            case UiRawDType::u32: fallback_tensor.dtype = "u32"; break;
            case UiRawDType::i32: fallback_tensor.dtype = "i32"; break;
            case UiRawDType::u64: fallback_tensor.dtype = "u64"; break;
            case UiRawDType::i64: fallback_tensor.dtype = "i64"; break;
            case UiRawDType::f16: fallback_tensor.dtype = "f16"; break;
            case UiRawDType::f32: fallback_tensor.dtype = "f32"; break;
            case UiRawDType::f64: fallback_tensor.dtype = "f64"; break;
            case UiRawDType::boolean: fallback_tensor.dtype = "bool"; break;
        }
        std::uint64_t total = 1;
        bool valid_total = true;
        for (std::int64_t d : raw.shape) {
            if (d < 0) {
                valid_total = false;
                break;
            }
            const std::uint64_t du = static_cast<std::uint64_t>(d);
            if (du > 0 && total > (std::numeric_limits<std::uint64_t>::max() / du)) {
                total = std::numeric_limits<std::uint64_t>::max();
                break;
            }
            total *= du;
        }
        if (valid_total) {
            const std::size_t esz = ui_raw_dtype_size(raw.dtype);
            const std::uint64_t max_by_bytes = esz > 0 ? static_cast<std::uint64_t>(raw.byte_len / esz) : 0;
            const std::uint64_t avail = std::min(total, max_by_bytes);
            const std::size_t take = static_cast<std::size_t>(avail);
            self->consume_guard(state, take, self->limits.max_tensor_values,
                                self->tensor_values_max_used, "tensor values");
            fallback_tensor.values.reserve(take);
            for (std::size_t i = 0; i < take; ++i) {
                fallback_tensor.values.push_back(ui_raw_read_scalar(raw.data + i * esz, raw.dtype));
            }
            entry_ptr = &fallback_tensor;
        }
    }
    if (!entry_ptr) {
        self->record_missing_source(slot_name, "sources.tensor(" + slot_name + ")");
        lua_pushnil(state);
        return 1;
    }
    const UiTensorData& entry = *entry_ptr;
    const std::size_t nshape = entry.shape.size();
    const std::size_t nvals = entry.values.size();
    if (entry_ptr != &fallback_tensor)
        self->consume_guard(state, nvals,
                            self->limits.max_tensor_values, self->tensor_values_max_used, "tensor values");
    const bool truncated = entry.truncated;
    if (nvals == 0)
        self->record_empty_source("sources.tensor(" + slot_name + ")");

    self->reclaim_if_pressured(state, (nvals + nshape + entry.steps.size()) * 32 + 256);

    bool found_nan = false;
    lua_createtable(state, 0, 4);

    lua_pushnumber(state, static_cast<double>(entry.generation));
    lua_setfield(state, -2, "generation");

    lua_createtable(state, static_cast<int>(nshape), 0);
    for (std::size_t i = 0; i < nshape; ++i) {
        lua_pushnumber(state, static_cast<double>(entry.shape[i]));
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "shape");

    lua_pushlstring(state, entry.dtype.data(), entry.dtype.size());
    lua_setfield(state, -2, "dtype");

    lua_createtable(state, static_cast<int>(nvals), 0);
    for (std::size_t i = 0; i < nvals; ++i) {
        if (!std::isfinite(entry.values[i]))
            found_nan = true;
        lua_pushnumber(state, entry.values[i]);
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "values");

    if (!entry.steps.empty()) {
        lua_createtable(state, static_cast<int>(entry.steps.size()), 0);
        for (std::size_t i = 0; i < entry.steps.size(); ++i) {
            lua_pushnumber(state, entry.steps[i]);
            lua_rawseti(state, -2, static_cast<int>(i) + 1);
        }
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "steps");
    }

    if (found_nan)
        self->record_nan_source("sources.tensor(" + slot_name + ")");

    lua_pushboolean(state, truncated ? 1 : 0);
    lua_setfield(state, -2, "truncated");

    lua_setreadonly(state, -1, 1);
    return 1;
}

bool json_contains_nonfinite(const nlohmann::json& v, int depth = 0) {
    if (depth > 8)
        return false;
    if (v.is_number_float())
        return !std::isfinite(v.get<double>());
    if (v.is_array()) {
        for (const auto& item : v) {
            if (json_contains_nonfinite(item, depth + 1))
                return true;
        }
    } else if (v.is_object()) {
        for (const auto& [k, item] : v.items()) {
            (void)k;
            if (json_contains_nonfinite(item, depth + 1))
                return true;
        }
    }
    return false;
}

int l_sources_table(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* slot = luaL_checklstring(state, 1, &len);
    const std::string slot_name(slot, len);
    self->active_backend->area_link_read(UiLinkReadKind::source, slot_name);
    if (self->active_input->source_read) self->active_input->source_read(slot_name);
    const auto it = self->active_input->tables.find(slot_name);
    if (it == self->active_input->tables.end()) {
        self->record_missing_source(slot_name, "sources.table(" + slot_name + ")");
        lua_pushnil(state);
        return 1;
    }
    const UiTableData& entry = it->second;
    const std::size_t ncols = std::min<std::size_t>(entry.columns.size(), limits::kTableColumnsMax);
    const std::size_t nrows = entry.rows.is_array() ? entry.rows.size() : 0;
    self->consume_guard(state, entry.total_rows > self->limits.max_table_rows ? entry.total_rows : nrows,
                        self->limits.max_table_rows, self->table_rows_max_used, "table rows");
    const bool truncated = entry.truncated;
    if (nrows == 0)
        self->record_empty_source("sources.table(" + slot_name + ")");

    self->reclaim_if_pressured(
        state,
        (nrows * std::max<std::size_t>(ncols, 1)) * 32 + nrows * 64 + 256);

    bool found_nan = false;
    lua_createtable(state, 0, 4);

    lua_createtable(state, static_cast<int>(ncols), 0);
    for (std::size_t i = 0; i < ncols; ++i) {
        lua_pushlstring(state, entry.columns[i].data(), entry.columns[i].size());
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "columns");

    lua_createtable(state, static_cast<int>(nrows), 0);
    for (std::size_t r = 0; r < nrows; ++r) {
        const nlohmann::json& row = entry.rows[r];
        if (row.is_array()) {
            const std::size_t ncells = std::min<std::size_t>(row.size(), limits::kTableColumnsMax);
            lua_createtable(state, static_cast<int>(ncells), 0);
            for (std::size_t c = 0; c < ncells; ++c) {
                if (!found_nan && json_contains_nonfinite(row[c]))
                    found_nan = true;
                push_json_value(state, row[c]);
                lua_rawseti(state, -2, static_cast<int>(c) + 1);
            }
        } else {
            lua_createtable(state, 0, 0);
        }
        lua_setreadonly(state, -1, 1);
        lua_rawseti(state, -2, static_cast<int>(r) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "rows");

    if (found_nan)
        self->record_nan_source("sources.table(" + slot_name + ")");

    lua_pushnumber(state, static_cast<double>(entry.total_rows));
    lua_setfield(state, -2, "total_rows");

    lua_pushboolean(state, truncated ? 1 : 0);
    lua_setfield(state, -2, "truncated");

    lua_setreadonly(state, -1, 1);
    return 1;
}

int l_sources_resource(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::size_t len = 0;
    const char* name = luaL_checklstring(state, 1, &len);
    const std::string res_name(name, len);
    self->active_backend->area_link_read(UiLinkReadKind::source, res_name);
    if (self->active_input->source_read) self->active_input->source_read(res_name);
    const auto it = self->active_input->resources.find(res_name);
    if (it == self->active_input->resources.end()) {
        self->record_missing_source(res_name, "sources.resource(" + res_name + ")");
        lua_pushnil(state);
        return 1;
    }
    const UiResourceData& entry = it->second;
    const std::size_t nfields = entry.fields.size();
    const std::size_t nvals = entry.values.is_array() ? entry.values.size() : 0;
    self->consume_guard(state, std::max<std::size_t>(nvals, entry.count),
                        self->limits.max_resource_elements, self->resource_elements_max_used, "resource elements");
    const bool truncated = entry.truncated;
    if (entry.count == 0 && nvals == 0)
        self->record_empty_source("sources.resource(" + res_name + ")");

    self->reclaim_if_pressured(state, (nvals + nfields) * 32 + 256);

    bool found_nan = false;
    lua_createtable(state, 0, 8);

    lua_pushnumber(state, static_cast<double>(entry.step));
    lua_setfield(state, -2, "step");
    lua_pushnumber(state, static_cast<double>(entry.count));
    lua_setfield(state, -2, "count");
    lua_pushnumber(state, static_cast<double>(entry.stride));
    lua_setfield(state, -2, "stride");
    lua_pushnumber(state, static_cast<double>(entry.width));
    lua_setfield(state, -2, "width");
    lua_pushnumber(state, static_cast<double>(entry.height));
    lua_setfield(state, -2, "height");

    lua_createtable(state, static_cast<int>(nfields), 0);
    for (std::size_t i = 0; i < nfields; ++i) {
        lua_pushlstring(state, entry.fields[i].data(), entry.fields[i].size());
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "fields");

    lua_createtable(state, static_cast<int>(nvals), 0);
    for (std::size_t i = 0; i < nvals; ++i) {
        const auto& row = entry.values[i];
        if (!found_nan && json_contains_nonfinite(row))
            found_nan = true;
        push_json_value(state, row);
        if (row.is_array() && entry.field_components.size() == nfields) {
            // Named fields and positional values refer to the same packed row.
            std::size_t column = 0;
            for (std::size_t field = 0; field < nfields; ++field) {
                const std::size_t components = entry.field_components[field];
                if (components > row.size() - column) break;
                const std::size_t first = column;
                column += components;
                const std::string& name = entry.fields[field];
                if (components == 0 || name.empty()) continue;
                if (components == 1) {
                    lua_rawgeti(state, -1, static_cast<int>(first + 1));
                } else {
                    lua_createtable(state, static_cast<int>(components), 0);
                    for (std::size_t j = 0; j < components; ++j) {
                        lua_rawgeti(state, -2, static_cast<int>(first + j + 1));
                        lua_rawseti(state, -2, static_cast<int>(j + 1));
                    }
                    lua_setreadonly(state, -1, 1);
                }
                lua_setfield(state, -2, name.c_str());
            }
        }
        if (lua_istable(state, -1))
            lua_setreadonly(state, -1, 1);
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "values");

    if (found_nan)
        self->record_nan_source("sources.resource(" + res_name + ")");

    lua_pushboolean(state, truncated ? 1 : 0);
    lua_setfield(state, -2, "truncated");

    lua_setreadonly(state, -1, 1);
    return 1;
}

bool parse_pick_target_arg(
    lua_State* state,
    UiVm::Impl* self,
    const char* fn_name,
    bool* out_clear,
    std::string* out_space,
    UiPickData* out_pick) {
    *out_clear = false;
    out_space->clear();
    *out_pick = UiPickData{};

    if (lua_isnoneornil(state, 1)) {
        *out_clear = true;
        return true;
    }

    const int t = lua_type(state, 1);
    if (t == LUA_TNUMBER) {
        const double n = lua_tonumber(state, 1);
        if (!std::isfinite(n))
            luaL_error(state, "%s number must be finite", fn_name);
        *out_space = "default";
        out_pick->entity = self->active_input->panel_id;
        out_pick->panel = self->active_input->panel_id;
        out_pick->space = *out_space;
        out_pick->key = UiPickKey::from_double(n);
        out_pick->value = n;
        if (out_pick->key->is_int())
            out_pick->index = out_pick->key->int_value;
        normalize_ui_pick_data(*out_pick, *out_space);
        return true;
    }

    if (t == LUA_TSTRING) {
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, 1, &slen);
        if (slen == 0 || slen > limits::kInputTextBytesMax)
            luaL_error(state, "%s string key must be 1..%zu bytes", fn_name, limits::kInputTextBytesMax);
        *out_space = "default";
        out_pick->entity = self->active_input->panel_id;
        out_pick->panel = self->active_input->panel_id;
        out_pick->space = *out_space;
        out_pick->key = UiPickKey::from_string(std::string(s, slen));
        normalize_ui_pick_data(*out_pick, *out_space);
        return true;
    }

    if (t != LUA_TTABLE)
        luaL_error(state, "%s target must be nil, a finite number, a string, or a table", fn_name);

    const int tbl = lua_absindex(state, 1);

    std::string explicit_space;
    lua_pushstring(state, "space");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'space' must be a string", fn_name);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        if (slen > limits::kInputTextBytesMax) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'space' exceeds maximum byte length", fn_name);
        }
        explicit_space = self->resolve_key_space(std::string_view(s, slen), "");
    }
    lua_pop(state, 1);

    lua_pushstring(state, "clear");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TBOOLEAN) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'clear' must be a boolean", fn_name);
        }
        const bool do_clear = lua_toboolean(state, -1) != 0;
        lua_pop(state, 1);
        if (do_clear) {
            *out_clear = true;
            *out_space = explicit_space;
            return true;
        }
    } else {
        lua_pop(state, 1);
    }

    *out_space = explicit_space.empty() ? std::string("default") : explicit_space;
    out_pick->space = *out_space;
    out_pick->panel = self->active_input->panel_id;
    out_pick->entity = (*out_space != "default") ? *out_space : self->active_input->panel_id;

    lua_pushstring(state, "entity");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'entity' must be a string", fn_name);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        if (slen > limits::kInputTextBytesMax) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'entity' exceeds maximum byte length", fn_name);
        }
        out_pick->entity = std::string(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "key");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        UiPickKey pk;
        if (!parse_lua_pick_key(state, -1, &pk, fn_name)) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'key' must be a finite number or non-empty string", fn_name);
        }
        out_pick->key = std::move(pk);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "keys");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        out_pick->keys = parse_lua_pick_keys_array(state, -1, fn_name);
    }
    lua_pop(state, 1);

    auto read_opt_int = [&](const char* key, std::optional<std::int64_t>& target) {
        lua_pushstring(state, key);
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TNUMBER) {
                lua_pop(state, 1);
                luaL_error(state, "%s field '%s' must be an integer", fn_name, key);
            }
            const double d = lua_tonumber(state, -1);
            lua_pop(state, 1);
            if (!std::isfinite(d) || std::floor(d) != d || std::fabs(d) > kMaxSafeInt)
                luaL_error(state, "%s field '%s' must be a finite integer", fn_name, key);
            target = static_cast<std::int64_t>(d);
            return;
        }
        lua_pop(state, 1);
    };

    auto read_opt_num = [&](const char* key, std::optional<double>& target) {
        lua_pushstring(state, key);
        lua_rawget(state, tbl);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TNUMBER) {
                lua_pop(state, 1);
                luaL_error(state, "%s field '%s' must be a finite number", fn_name, key);
            }
            const double d = lua_tonumber(state, -1);
            lua_pop(state, 1);
            if (!std::isfinite(d))
                luaL_error(state, "%s field '%s' must be a finite number", fn_name, key);
            target = d;
            return;
        }
        lua_pop(state, 1);
    };

    read_opt_int("index", out_pick->index);
    read_opt_int("row_id", out_pick->row_id);
    read_opt_int("row", out_pick->row);
    read_opt_int("column", out_pick->column);
    read_opt_num("x", out_pick->x);
    read_opt_num("y", out_pick->y);
    read_opt_num("z", out_pick->z);
    read_opt_num("value", out_pick->value);
    read_opt_int("step", out_pick->step);

    lua_pushstring(state, "annotation");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TSTRING) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'annotation' must be a string", fn_name);
        }
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, -1, &slen);
        if (slen > kPickAnnotationMaxBytes) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'annotation' exceeds %zu bytes", fn_name, kPickAnnotationMaxBytes);
        }
        out_pick->annotation = std::string(s, slen);
    }
    lua_pop(state, 1);

    lua_pushstring(state, "fields");
    lua_rawget(state, tbl);
    if (!lua_isnil(state, -1)) {
        if (lua_type(state, -1) != LUA_TTABLE) {
            lua_pop(state, 1);
            luaL_error(state, "%s field 'fields' must be a table", fn_name);
        }
        const int ftbl = lua_absindex(state, -1);
        lua_pushnil(state);
        while (lua_next(state, ftbl) != 0) {
            if (lua_type(state, -2) != LUA_TSTRING) {
                lua_pop(state, 3);
                luaL_error(state, "%s 'fields' keys must be strings", fn_name);
            }
            std::size_t klen = 0;
            const char* k = lua_tolstring(state, -2, &klen);
            if (klen == 0 || klen > kPickFieldKeyMaxBytes) {
                lua_pop(state, 3);
                luaL_error(state, "%s 'fields' key must be 1..%zu bytes", fn_name, kPickFieldKeyMaxBytes);
            }
            if (lua_type(state, -1) != LUA_TNUMBER) {
                lua_pop(state, 3);
                luaL_error(state, "%s 'fields' values must be finite numbers", fn_name);
            }
            const double v = lua_tonumber(state, -1);
            if (!std::isfinite(v)) {
                lua_pop(state, 3);
                luaL_error(state, "%s 'fields' values must be finite numbers", fn_name);
            }
            if (out_pick->fields.size() >= kPickFieldsMaxKeys) {
                lua_pop(state, 3);
                luaL_error(state, "%s 'fields' exceeds maximum of %zu keys", fn_name, kPickFieldsMaxKeys);
            }
            out_pick->fields[std::string(k, klen)] = v;
            lua_pop(state, 1);
        }
    }
    lua_pop(state, 1);

    normalize_ui_pick_data(*out_pick, *out_space);
    return true;
}

int l_picks_selection(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (lua_isnoneornil(state, 1)) {
        self->record_key_space_read({});
        self->active_backend->area_link_read(UiLinkReadKind::selection);
    }

    if (!lua_isnoneornil(state, 1)) {
        if (lua_type(state, 1) != LUA_TSTRING)
            luaL_error(state, "picks.selection space_or_panel must be a string or nil");
        std::size_t len = 0;
        const char* p = lua_tolstring(state, 1, &len);
        const std::string raw(p, len);
        const std::string resolved = self->resolve_key_space(raw, raw);
        self->record_key_space_read(resolved);
        if (resolved != raw) self->record_key_space_read(raw);
        self->active_backend->area_link_read(UiLinkReadKind::selection, resolved);

        if (const auto it = self->working_key_spaces.find(resolved); it != self->working_key_spaces.end()) {
            if (it->second.selection.has_value()) {
                push_pick_data_table_ex(state, *it->second.selection, /*ensure_keys=*/true);
                return 1;
            }
            lua_pushnil(state);
            return 1;
        }
        if (resolved != raw) {
            if (const auto it = self->working_key_spaces.find(raw); it != self->working_key_spaces.end()) {
                if (it->second.selection.has_value()) {
                    push_pick_data_table_ex(state, *it->second.selection, /*ensure_keys=*/true);
                    return 1;
                }
                lua_pushnil(state);
                return 1;
            }
        }
        if (self->cleared_all_selections ||
            self->cleared_selection_spaces.count(resolved) > 0 ||
            self->cleared_selection_spaces.count(raw) > 0) {
            lua_pushnil(state);
            return 1;
        }
        // Lookup by panel ID across key spaces (latest selection emitted by that panel).
        const UiPickData* by_panel = nullptr;
        std::uint64_t best_seq = 0;
        for (const auto& [sp, snap] : self->working_key_spaces) {
            (void)sp;
            if (snap.selection.has_value() && snap.selection->panel == raw) {
                if (!by_panel || snap.selection_seq >= best_seq) {
                    by_panel = &*snap.selection;
                    best_seq = snap.selection_seq;
                }
            }
        }
        if (by_panel) {
            push_pick_data_table_ex(state, *by_panel, /*ensure_keys=*/true);
            return 1;
        }
        // Fallback to legacy per-panel selection map when that selection's space is not managed/cleared.
        if (self->working_panel_selections.is_object()) {
            const auto it = self->working_panel_selections.find(raw);
            if (it != self->working_panel_selections.end() && it->is_object()) {
                UiPickData pk = ui_pick_data_from_json(*it);
                if (!pk.panel.has_value())
                    pk.panel = raw;
                const std::string leg_space = (pk.space.has_value() && !pk.space->empty())
                    ? self->resolve_key_space(*pk.space, *pk.space)
                    : std::string("default");
                if (self->working_key_spaces.count(leg_space) == 0 &&
                    self->cleared_selection_spaces.count(leg_space) == 0 &&
                    (!pk.space.has_value() ||
                     (self->working_key_spaces.count(*pk.space) == 0 &&
                      self->cleared_selection_spaces.count(*pk.space) == 0))) {
                    normalize_ui_pick_data(pk, "default");
                    push_pick_data_table_ex(state, pk, /*ensure_keys=*/true);
                    return 1;
                }
            }
        }
        lua_pushnil(state);
        return 1;
    }

    // Argument is nil: return latest active selection across key spaces, else legacy current panel.
    const UiPickData* latest = nullptr;
    std::uint64_t best_seq = 0;
    for (const auto& [sp, snap] : self->working_key_spaces) {
        (void)sp;
        if (snap.selection.has_value()) {
            if (!latest || snap.selection_seq >= best_seq) {
                latest = &*snap.selection;
                best_seq = snap.selection_seq;
            }
        }
    }
    if (latest) {
        push_pick_data_table_ex(state, *latest, /*ensure_keys=*/true);
        return 1;
    }
    if (!self->cleared_all_selections && self->working_panel_selections.is_object()) {
        const auto it = self->working_panel_selections.find(self->active_input->panel_id);
        if (it != self->working_panel_selections.end() && it->is_object()) {
            UiPickData pk = ui_pick_data_from_json(*it);
            if (!pk.panel.has_value())
                pk.panel = self->active_input->panel_id;
            const std::string leg_space = (pk.space.has_value() && !pk.space->empty())
                ? self->resolve_key_space(*pk.space, *pk.space)
                : std::string("default");
            if (self->working_key_spaces.count(leg_space) == 0 &&
                self->cleared_selection_spaces.count(leg_space) == 0 &&
                (!pk.space.has_value() ||
                 (self->working_key_spaces.count(*pk.space) == 0 &&
                  self->cleared_selection_spaces.count(*pk.space) == 0))) {
                normalize_ui_pick_data(pk, "default");
                push_pick_data_table_ex(state, pk, /*ensure_keys=*/true);
                return 1;
            }
        }
    }
    lua_pushnil(state);
    return 1;
}

int l_picks_hovered(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (lua_isnoneornil(state, 1)) self->active_backend->area_link_read(UiLinkReadKind::hover);

    if (!lua_isnoneornil(state, 1)) {
        if (lua_type(state, 1) != LUA_TSTRING)
            luaL_error(state, "picks.hovered space_or_panel must be a string or nil");
        std::size_t len = 0;
        const char* p = lua_tolstring(state, 1, &len);
        const std::string raw(p, len);
        const std::string resolved = self->resolve_key_space(raw, raw);
        self->active_backend->area_link_read(UiLinkReadKind::hover, resolved);

        if (const auto it = self->working_key_spaces.find(resolved); it != self->working_key_spaces.end()) {
            if (it->second.hovered.has_value()) {
                push_pick_data_table_ex(state, *it->second.hovered, /*ensure_keys=*/false);
                return 1;
            }
            lua_pushnil(state);
            return 1;
        }
        if (resolved != raw) {
            if (const auto it = self->working_key_spaces.find(raw); it != self->working_key_spaces.end()) {
                if (it->second.hovered.has_value()) {
                    push_pick_data_table_ex(state, *it->second.hovered, /*ensure_keys=*/false);
                    return 1;
                }
                lua_pushnil(state);
                return 1;
            }
        }
        if (self->cleared_all_hovers ||
            self->cleared_hover_spaces.count(resolved) > 0 ||
            self->cleared_hover_spaces.count(raw) > 0) {
            lua_pushnil(state);
            return 1;
        }
        const UiPickData* by_panel = nullptr;
        std::uint64_t best_seq = 0;
        for (const auto& [sp, snap] : self->working_key_spaces) {
            (void)sp;
            if (snap.hovered.has_value() && snap.hovered->panel == raw) {
                if (!by_panel || snap.hover_seq >= best_seq) {
                    by_panel = &*snap.hovered;
                    best_seq = snap.hover_seq;
                }
            }
        }
        if (by_panel) {
            push_pick_data_table_ex(state, *by_panel, /*ensure_keys=*/false);
            return 1;
        }
        if (self->working_legacy_hovered.is_object()) {
            UiPickData pk = ui_pick_data_from_json(self->working_legacy_hovered);
            const std::string leg_space = (pk.space.has_value() && !pk.space->empty())
                ? self->resolve_key_space(*pk.space, *pk.space)
                : std::string("default");
            if (self->working_key_spaces.count(leg_space) == 0 &&
                self->cleared_hover_spaces.count(leg_space) == 0 &&
                (!pk.space.has_value() ||
                 (self->working_key_spaces.count(*pk.space) == 0 &&
                  self->cleared_hover_spaces.count(*pk.space) == 0))) {
                normalize_ui_pick_data(pk, "default");
                if (pk.space == resolved || pk.space == raw || pk.panel == raw || pk.entity == raw ||
                    raw == self->active_input->panel_id) {
                    push_pick_data_table_ex(state, pk, /*ensure_keys=*/false);
                    return 1;
                }
            }
        }
        lua_pushnil(state);
        return 1;
    }

    const UiPickData* latest = nullptr;
    std::uint64_t best_seq = 0;
    for (const auto& [sp, snap] : self->working_key_spaces) {
        (void)sp;
        if (snap.hovered.has_value()) {
            if (!latest || snap.hover_seq >= best_seq) {
                latest = &*snap.hovered;
                best_seq = snap.hover_seq;
            }
        }
    }
    if (latest) {
        push_pick_data_table_ex(state, *latest, /*ensure_keys=*/false);
        return 1;
    }
    if (!self->cleared_all_hovers && self->working_legacy_hovered.is_object()) {
        UiPickData pk = ui_pick_data_from_json(self->working_legacy_hovered);
        const std::string leg_space = (pk.space.has_value() && !pk.space->empty())
            ? self->resolve_key_space(*pk.space, *pk.space)
            : std::string("default");
        if (self->working_key_spaces.count(leg_space) == 0 &&
            self->cleared_hover_spaces.count(leg_space) == 0 &&
            (!pk.space.has_value() ||
             (self->working_key_spaces.count(*pk.space) == 0 &&
              self->cleared_hover_spaces.count(*pk.space) == 0))) {
            normalize_ui_pick_data(pk, "default");
            push_pick_data_table_ex(state, pk, /*ensure_keys=*/false);
            return 1;
        }
    }
    lua_pushnil(state);
    return 1;
}

int l_picks_select(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);

    bool do_clear = false;
    std::string space;
    UiPickData pick;
    parse_pick_target_arg(state, self, "picks.select", &do_clear, &space, &pick);

    if (do_clear) {
        self->apply_local_pick_write(UiPickWrite{true, nlohmann::json::object(), space});
        return 0;
    }
    if (pick.key.has_value() && pick.keys.empty())
        pick.keys.push_back(*pick.key);
    self->apply_local_pick_write(UiPickWrite{false, ui_pick_data_to_json(pick), space});
    return 0;
}

int l_picks_hover(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);

    bool do_clear = false;
    std::string space;
    UiPickData pick;
    parse_pick_target_arg(state, self, "picks.hover", &do_clear, &space, &pick);

    if (do_clear) {
        self->apply_local_hover_write(UiHoverWrite{true, space, std::nullopt, /*explicit_write=*/true});
        return 0;
    }
    self->apply_local_hover_write(UiHoverWrite{false, space, std::move(pick), /*explicit_write=*/true});
    return 0;
}

std::shared_ptr<const caliper_pick::MaskSnapshot> read_mask(lua_State* state, int argument) {
    auto* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    std::string space;
    if (!lua_isnoneornil(state, argument)) {
        if (lua_type(state, argument) != LUA_TSTRING) luaL_error(state, "pick space must be a string or nil");
        std::size_t size = 0;
        const char* raw = lua_tolstring(state, argument, &size);
        space = self->resolve_key_space(std::string_view(raw, size), std::string_view(raw, size));
    }
    self->record_key_space_read(space);
    if (self->active_backend) {
        self->active_backend->area_link_read(UiLinkReadKind::selection, space);
        if (auto snapshot = self->active_backend->key_mask_snapshot(space)) return snapshot;
    }
    const UiKeySpaceSnapshot* selected = nullptr;
    if (!space.empty()) {
        const auto it = self->working_key_spaces.find(space);
        if (it != self->working_key_spaces.end()) selected = &it->second;
    } else {
        for (const auto& [name, snapshot] : self->working_key_spaces)
            if (!selected || snapshot.selection_seq > selected->selection_seq) selected = &snapshot;
    }
    if (!selected) return {};
    if (selected->mask) return selected->mask;
    std::uint32_t capacity = 0;
    const auto measure = [&](const UiPickKey& key) {
        const auto value = key.as_int();
        if (value && *value >= 0 && *value < caliper_pick::kMaskKeysMax)
            capacity = std::max(capacity, std::uint32_t(*value) + 1);
    };
    if (selected->selection) {
        if (selected->selection->key) measure(*selected->selection->key);
        for (const auto& key : selected->selection->keys) measure(key);
    }
    self->consume_guard(state, ((capacity + 31u) / 32u) * 4u, self->limits.max_pick_mask_bytes,
                        self->pick_mask_bytes_used, "pick mask bytes");
    auto mask = std::make_shared<caliper_pick::MaskSnapshot>();
    mask->version = selected->version;
    const auto add = [&](const UiPickKey& key) {
        const auto value = key.as_int();
        if (!value || *value < 0 || *value >= caliper_pick::kMaskKeysMax) return;
        const auto k = std::uint32_t(*value), word = k >> 5u, bit = 1u << (k & 31u);
        mask->capacity = std::max(mask->capacity, k + 1);
        if (mask->bits.size() <= word) mask->bits.resize(word + 1);
        if (!(mask->bits[word] & bit)) { mask->bits[word] |= bit; ++mask->count; }
    };
    if (selected->selection) {
        if (selected->selection->key) add(*selected->selection->key);
        for (const auto& key : selected->selection->keys) add(key);
    }
    return mask;
}

int l_picks_count(lua_State* state) {
    const auto mask = read_mask(state, 1);
    lua_pushnumber(state, mask ? mask->count : 0);
    lua_pushnumber(state, mask ? double(mask->version) : 0);
    return 2;
}

int l_picks_mask(lua_State* state) {
    const auto mask = read_mask(state, 1);
    if (mask) {
        const auto bytes = (mask->capacity + 7u) / 8u;
        auto* self = UiVm::Impl::from_state(state);
        self->consume_guard(state, bytes, self->limits.max_pick_mask_bytes,
                            self->pick_mask_bytes_used, "pick mask bytes");
        auto* buffer = static_cast<std::uint8_t*>(lua_newbuffer(state, bytes));
        for (std::size_t i = 0; i < bytes; ++i)
            buffer[i] = i / 4 < mask->bits.size() ? std::uint8_t(mask->bits[i / 4] >> ((i & 3u) * 8u)) : 0;
    } else lua_pushnil(state);
    lua_pushnumber(state, mask ? double(mask->version) : 0);
    return 2;
}

int l_picks_is_selected(lua_State* state) {
    const auto mask = read_mask(state, 2);
    bool selected = false;
    if (lua_type(state, 1) == LUA_TNUMBER) {
        const auto value = lua_tonumber(state, 1);
        selected = mask && std::isfinite(value) && value >= 0 && value < caliper_pick::kMaskKeysMax &&
                   std::floor(value) == value && mask->selected(std::uint32_t(value));
    } else if (lua_type(state, 1) == LUA_TSTRING) {
        auto* self = UiVm::Impl::from_state(state);
        std::size_t size = 0;
        const char* raw = lua_tolstring(state, 1, &size);
        const auto key = UiPickKey::from_string(std::string(raw, size));
        std::string space = lua_isnoneornil(state, 2) ? "" : lua_tostring(state, 2);
        space = self->resolve_key_space(space, space);
        for (const auto& [name, snapshot] : self->working_key_spaces)
            if (space.empty() || name == space) selected = selected || snapshot.is_key_selected(key);
    } else luaL_error(state, "picks.is_selected key must be a number or string");
    lua_pushboolean(state, selected);
    return 1;
}

int l_picks_version(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);
    if (lua_isnoneornil(state, 1)) {
        self->record_key_space_read({});
        self->active_backend->area_link_read(UiLinkReadKind::selection);
        self->active_backend->area_link_read(UiLinkReadKind::hover);
    }

    if (!lua_isnoneornil(state, 1)) {
        if (lua_type(state, 1) != LUA_TSTRING)
            luaL_error(state, "picks.version space must be a string or nil");
        std::size_t len = 0;
        const char* s = lua_tolstring(state, 1, &len);
        const std::string raw(s, len);
        const std::string resolved = self->resolve_key_space(raw, raw);
        self->record_key_space_read(resolved);
        if (resolved != raw) self->record_key_space_read(raw);
        self->active_backend->area_link_read(UiLinkReadKind::selection, resolved);
        self->active_backend->area_link_read(UiLinkReadKind::hover, resolved);

        if (const auto it = self->working_key_spaces.find(resolved); it != self->working_key_spaces.end()) {
            lua_pushnumber(state, static_cast<double>(it->second.version));
            return 1;
        }
        if (resolved != raw) {
            if (const auto it = self->working_key_spaces.find(raw); it != self->working_key_spaces.end()) {
                lua_pushnumber(state, static_cast<double>(it->second.version));
                return 1;
            }
        }
        lua_pushnumber(state, 0.0);
        return 1;
    }

    lua_pushnumber(state, static_cast<double>(self->working_picks_global_version));
    return 1;
}

using CursorFrameState = UiVm::Impl::CursorFrameState;

UiCursorWrite fold_working_cursor(const UiCursorInfo& cur) {
    UiCursorWrite out;
    out.kind = UiCursorWrite::Kind::set;
    out.live = cur.live;
    out.playing = cur.playing;
    out.speed = cur.speed;
    if (!cur.live && cur.has_history)
        out.step = cur.step;
    return out;
}

void record_cursor_write(CursorFrameState* cf, UiCursorWrite w) {
    const auto current = fold_working_cursor(cf->working_cursor);
    const auto& previous = cf->area_cursor;
    if (current.step != previous.step || current.live != previous.live ||
        current.playing != previous.playing || current.speed != previous.speed)
        cf->owner->active_backend->area_link_write();
    cf->area_cursor = current;
    ++cf->write_count;
    if (cf->write_count == 1) {
        cf->folded_write = std::move(w);
    } else {
        cf->folded_write = fold_working_cursor(cf->working_cursor);
    }
}

thread_local CursorFrameState* t_active_cursor_frame = nullptr;

CursorFrameState* require_cursor_frame(lua_State* state, UiVm::Impl* self) {
    self->require_frame(state);
    CursorFrameState* cf = t_active_cursor_frame;
    if (!cf || cf->owner != self)
        luaL_error(state, "UI piece host API may only be called inside draw(ctx)");
    return cf;
}

std::int64_t snap_cursor_step(const std::vector<std::int64_t>& steps, std::int64_t step) {
    if (steps.empty())
        return step;
    const auto hi = std::lower_bound(steps.begin(), steps.end(), step);
    if (hi == steps.end())
        return steps.back();
    if (*hi == step || hi == steps.begin())
        return *hi;
    const std::int64_t below = *(hi - 1);
    const std::uint64_t down = static_cast<std::uint64_t>(step) - static_cast<std::uint64_t>(below);
    const std::uint64_t up = static_cast<std::uint64_t>(*hi) - static_cast<std::uint64_t>(step);
    return down <= up ? below : *hi;
}

int l_cursor_get(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    CursorFrameState* cf = require_cursor_frame(state, self);
    self->active_backend->area_link_read(UiLinkReadKind::cursor);
    const UiCursorInfo& cur = cf->working_cursor;

    lua_createtable(state, 0, 8);
    lua_pushnumber(state, static_cast<double>(cur.step));
    lua_setfield(state, -2, "step");
    lua_pushnumber(state, static_cast<double>(cur.first));
    lua_setfield(state, -2, "first");
    lua_pushnumber(state, static_cast<double>(cur.latest));
    lua_setfield(state, -2, "latest");
    lua_pushboolean(state, cur.live ? 1 : 0);
    lua_setfield(state, -2, "live");
    lua_pushboolean(state, cur.playing ? 1 : 0);
    lua_setfield(state, -2, "playing");
    lua_pushnumber(state, cur.speed);
    lua_setfield(state, -2, "speed");
    lua_pushboolean(state, cur.has_history ? 1 : 0);
    lua_setfield(state, -2, "has_history");

    const std::size_t nsteps = std::min<std::size_t>(cur.steps.size(), self->limits.max_resource_elements);
    const std::size_t start = cur.steps.size() - nsteps;
    lua_createtable(state, static_cast<int>(nsteps), 0);
    for (std::size_t i = 0; i < nsteps; ++i) {
        lua_pushnumber(state, static_cast<double>(cur.steps[start + i]));
        lua_rawseti(state, -2, static_cast<int>(i) + 1);
    }
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "steps");

    lua_setreadonly(state, -1, 1);
    return 1;
}

int l_cursor_set(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    CursorFrameState* cf = require_cursor_frame(state, self);

    UiCursorWrite w;
    w.kind = UiCursorWrite::Kind::set;

    const int t = lua_type(state, 1);
    if (t == LUA_TNUMBER) {
        const double d = lua_tonumber(state, 1);
        if (!std::isfinite(d) || std::fabs(d) > kMaxSafeInt)
            luaL_argerror(state, 1, "cursor step must be a finite number");
        w.step = static_cast<std::int64_t>(std::llround(d));
        w.live = false;
        w.playing = false;
    } else if (t == LUA_TTABLE) {
        const int tbl = lua_absindex(state, 1);
        lua_pushnil(state);
        while (lua_next(state, tbl) != 0) {
            if (lua_type(state, -2) != LUA_TSTRING) {
                lua_pop(state, 2);
                luaL_error(state, "cursor.set options keys must be strings");
            }
            std::size_t klen = 0;
            const char* k = lua_tolstring(state, -2, &klen);
            const std::string_view key(k, klen);
            if (key == "step") {
                if (lua_type(state, -1) != LUA_TNUMBER) {
                    lua_pop(state, 2);
                    luaL_error(state, "cursor.set field 'step' must be a finite number");
                }
                const double d = lua_tonumber(state, -1);
                if (!std::isfinite(d) || std::fabs(d) > kMaxSafeInt) {
                    lua_pop(state, 2);
                    luaL_error(state, "cursor.set field 'step' must be a finite number");
                }
                w.step = static_cast<std::int64_t>(std::llround(d));
            } else if (key == "live") {
                if (lua_type(state, -1) != LUA_TBOOLEAN) {
                    lua_pop(state, 2);
                    luaL_error(state, "cursor.set field 'live' must be a boolean");
                }
                w.live = (lua_toboolean(state, -1) != 0);
            } else if (key == "playing") {
                if (lua_type(state, -1) != LUA_TBOOLEAN) {
                    lua_pop(state, 2);
                    luaL_error(state, "cursor.set field 'playing' must be a boolean");
                }
                w.playing = (lua_toboolean(state, -1) != 0);
            } else if (key == "speed") {
                if (lua_type(state, -1) != LUA_TNUMBER) {
                    lua_pop(state, 2);
                    luaL_error(state, "cursor.set field 'speed' must be a finite positive number");
                }
                const double d = lua_tonumber(state, -1);
                if (!std::isfinite(d) || d <= 0.0) {
                    lua_pop(state, 2);
                    luaL_error(state, "cursor.set field 'speed' must be a finite positive number");
                }
                w.speed = d;
            } else {
                const std::string unknown(key);
                lua_pop(state, 2);
                luaL_error(state, "cursor.set unknown option '%s'", unknown.c_str());
            }
            lua_pop(state, 1);
        }
        if (w.step.has_value() && !w.live.has_value()) {
            w.live = false;
            if (!w.playing.has_value())
                w.playing = false;
        } else if (w.playing.value_or(false) && !w.live.has_value()) {
            w.live = false;
        }
        if (w.live.value_or(false))
            w.playing = false;
    } else {
        luaL_argerror(state, 1, "expected finite number or CursorSetOpts table");
    }

    if (!w.step && !w.live && !w.playing && !w.speed)
        return 0;

    UiCursorInfo& cur = cf->working_cursor;
    double next_speed = cur.speed;
    if (w.speed)
        next_speed = std::clamp(*w.speed, 0.1, 1000.0);
    bool want_live = cur.live;
    bool want_playing = cur.playing;
    if (w.step && !w.live.has_value()) {
        want_live = false;
        if (!w.playing.has_value())
            want_playing = false;
    } else if (w.playing && *w.playing && !w.live.has_value()) {
        want_live = false;
    }
    if (w.playing)
        want_playing = *w.playing;
    if (w.live)
        want_live = *w.live;
    if (want_live)
        want_playing = false;

    const bool holds_or_moves =
        w.step.has_value() || w.playing.has_value() || (w.live.has_value() && !*w.live);
    if (holds_or_moves && !want_live && !cur.has_history)
        return 0;

    cur.speed = next_speed;
    if (want_live) {
        cur.live = true;
        cur.playing = false;
        cur.step = cur.latest;
    } else {
        cur.live = false;
        cur.playing = want_playing;
        if (w.step)
            cur.step = snap_cursor_step(cur.steps, *w.step);
    }

    record_cursor_write(cf, std::move(w));
    return 0;
}

int l_cursor_step(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    CursorFrameState* cf = require_cursor_frame(state, self);

    if (lua_type(state, 1) != LUA_TNUMBER)
        luaL_argerror(state, 1, "expected finite number");
    const double raw = lua_tonumber(state, 1);
    if (!std::isfinite(raw))
        luaL_argerror(state, 1, "cursor step delta must be a finite number");

    const std::int64_t d = static_cast<std::int64_t>(std::trunc(std::clamp(raw, -1000.0, 1000.0)));
    if (d == 0)
        return 0;

    UiCursorInfo& cur = cf->working_cursor;
    if (!cur.has_history || cur.steps.empty())
        return 0;

    const std::int64_t n = static_cast<std::int64_t>(cur.steps.size());
    std::int64_t target = 0;
    if (d < 0) {
        const std::int64_t lo = std::lower_bound(cur.steps.begin(), cur.steps.end(), cur.step) - cur.steps.begin();
        target = lo + d;
    } else {
        const std::int64_t up = std::upper_bound(cur.steps.begin(), cur.steps.end(), cur.step) - cur.steps.begin();
        target = up + d - 1;
    }
    target = std::clamp<std::int64_t>(target, 0, n - 1);
    cur.live = false;
    cur.playing = false;
    cur.step = cur.steps[static_cast<std::size_t>(target)];

    UiCursorWrite w;
    w.kind = UiCursorWrite::Kind::step_delta;
    w.delta = d;
    record_cursor_write(cf, std::move(w));
    return 0;
}

int l_cursor_follow(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    CursorFrameState* cf = require_cursor_frame(state, self);

    UiCursorInfo& cur = cf->working_cursor;
    cur.live = true;
    cur.playing = false;
    cur.step = cur.latest;

    UiCursorWrite w;
    w.kind = UiCursorWrite::Kind::set;
    w.live = true;
    w.playing = false;
    record_cursor_write(cf, std::move(w));
    return 0;
}

std::string next_evaluation_id() {
    static const std::uint64_t prefix = [] {
        std::random_device random;
        const auto high = static_cast<std::uint64_t>(random());
        return (high << 32) | static_cast<std::uint64_t>(random());
    }();
    static std::atomic<std::uint64_t> next{0};
    std::uint64_t serial = next.load(std::memory_order_relaxed);
    do {
        if (serial == std::numeric_limits<std::uint64_t>::max()) return {};
    } while (!next.compare_exchange_weak(serial, serial + 1, std::memory_order_relaxed));
    char id[33];
    std::snprintf(id, sizeof(id), "%016" PRIx64 "%016" PRIx64, prefix, serial);
    return id;
}

int l_cmd_run(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->require_frame(state);

    if (lua_type(state, 1) != LUA_TSTRING)
        luaL_error(state, "cmd.run command name must be a string");
    std::size_t nlen = 0;
    const char* name_raw = lua_tolstring(state, 1, &nlen);
    const std::string name(name_raw, nlen);
    if (!is_valid_command_name(name))
        luaL_error(state, "cmd.run command name must match group.verb (<= 64 bytes)");

    nlohmann::json args = nlohmann::json::object();
    std::map<std::string, std::shared_ptr<const std::vector<std::uint8_t>>> buffers;
    if (!lua_isnoneornil(state, 2)) {
        if (lua_type(state, 2) != LUA_TTABLE)
            luaL_error(state, "cmd.run args must be a table or nil");
        std::vector<const void*> ancestors;
        CmdJsonBudget budget;
        budget.max_array_values = self->limits.max_cmd_array_values;
        budget.max_total_scalars = self->limits.max_cmd_array_values + kCmdArgsMaxContainerEntries;
        budget.max_buffer_bytes = self->limits.max_cmd_buffer_bytes;
        budget.buffer_bytes = self->cmd_buffer_bytes_used;
        budget.owner = self;
        budget.buffers = &buffers;
        args = lua_table_to_cmd_json(state, 2, 1, ancestors, budget);
        if (budget.peak_array_values > self->cmd_array_values_max_used)
            self->cmd_array_values_max_used = budget.peak_array_values;
        self->cmd_buffer_bytes_used = budget.buffer_bytes;
    }

    self->consume_command(state);

    if (self->active_input->viewer_only) return 0;

    std::string evaluation_id;
    std::string parent_evaluation;
    if (name == "run.eval" && !args.contains("request_id")) {
        evaluation_id = next_evaluation_id();
        if (evaluation_id.empty()) luaL_error(state, "This app has no evaluation IDs left.");
    }
    if (!lua_isnoneornil(state, 3)) {
        if (evaluation_id.empty()) luaL_error(state, "A parent evaluation needs run.eval.");
        std::size_t len = 0;
        const char* bytes = luaL_checklstring(state, 3, &len);
        const std::string_view parent(bytes, len);
        const bool hex = len == 32 && std::all_of(parent.begin(), parent.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
        if (!hex) luaL_error(state, "A parent evaluation needs an evaluation ID.");
        const auto reply = args.find("reply");
        if (reply == args.end() || *reply != "scores")
            luaL_error(state, "A parent evaluation needs a scores reply.");
        parent_evaluation.assign(parent);
    }
    self->pending_commands.push_back(UiCommandCall{name, std::move(args), std::move(buffers), evaluation_id,
                                                   std::move(parent_evaluation), self->active_input->run});
    if (evaluation_id.empty()) return 0;
    lua_pushlstring(state, evaluation_id.data(), evaluation_id.size());
    return 1;
}

int setup_vm_protected(lua_State* state) {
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
        {"series_bounds", &l_sources_series_bounds},
        {"series_nearest", &l_sources_series_nearest},
        {"tensor", &l_sources_tensor},
        {"tensor_step", &l_sources_tensor_step},
        {"tensor_generation", &l_sources_tensor_generation},
        {"evaluation_id", &l_sources_evaluation_id},
        {"table", &l_sources_table},
        {"resource", &l_sources_resource},
        {nullptr, nullptr},
    };
    static const luaL_Reg kPicksFuncs[] = {
        {"selection", &l_picks_selection},
        {"hovered", &l_picks_hovered},
        {"select", &l_picks_select},
        {"hover", &l_picks_hover},
        {"version", &l_picks_version},
        {"count", &l_picks_count},
        {"mask", &l_picks_mask},
        {"is_selected", &l_picks_is_selected},
        {nullptr, nullptr},
    };
    static const luaL_Reg kCursorFuncs[] = {
        {"get", &l_cursor_get},
        {"set", &l_cursor_set},
        {"step", &l_cursor_step},
        {"follow", &l_cursor_follow},
        {nullptr, nullptr},
    };
    static const luaL_Reg kCmdFuncs[] = {
        {"run", &l_cmd_run},
        {nullptr, nullptr},
    };

    register_ui_module(state);
    register_plot_canvas_theme_modules(state);
    register_anim_module(state);
    register_table_funcs(state, "state", kStateFuncs);
    register_table_funcs(state, "params", kParamsFuncs);
    register_table_funcs(state, "sources", kSourcesFuncs);
    register_table_funcs(state, "picks", kPicksFuncs);
    register_table_funcs(state, "cursor", kCursorFuncs);
    register_table_funcs(state, "cmd", kCmdFuncs);

    install_host_modules(state);
    if (caliper_audio::enabled()) {
        register_ui_audio_library(state);
    }

    luaL_sandbox(state);
    lua_gc(state, LUA_GCSETGOAL, 125);
    lua_gc(state, LUA_GCSETSTEPMUL, 300);
    return 0;
}

int create_sandboxed_thread_protected(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->T = lua_newthread(state);
    self->thread_ref = lua_ref(state, -1);
    lua_pop(state, 1);
#ifdef __EMSCRIPTEN__
    if (self->deadline_ms > 0) return 0; // Sandbox on T under its own protected call.
#endif
    luaL_sandboxthread(self->T);
    return 0;
}

int prepare_draw(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    const UiFrameInput& in = *self->active_input;

    lua_getref(state, self->draw_ref);

    lua_createtable(state, 0, 7);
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
    lua_pushboolean(state, in.can_evaluate && !in.viewer_only);
    lua_setfield(state, -2, "can_evaluate");
    if (in.run_state.has_value()) {
        lua_pushlstring(state, in.run_state->data(), in.run_state->size());
    } else {
        lua_pushnil(state);
    }
    lua_setfield(state, -2, "run_state");
    if (!in.run.empty()) {
        lua_pushlstring(state, in.run.data(), in.run.size());
        lua_setfield(state, -2, "run");
    }
    if (!in.props.is_null()) {
        push_json_value(state, in.props, 0, /*freeze=*/true);
    } else {
        lua_pushnil(state);
    }
    lua_setfield(state, -2, "props");
    lua_setreadonly(state, -1, 1);
    return 2;
}

int call_draw_protected(lua_State* state) {
    prepare_draw(state);
    lua_call(state, 1, 0);
    return 0;
}

#ifdef __EMSCRIPTEN__
int resolve_draw(lua_State* state) {
    if (lua_istable(state, 1)) {
        lua_pushstring(state, "draw");
        lua_rawget(state, 1);
        if (!lua_isfunction(state, -1)) lua_getglobal(state, "draw");
    } else {
        lua_getglobal(state, "draw");
    }
    if (lua_isfunction(state, -1))
        UiVm::Impl::from_state(state)->draw_ref = lua_ref(state, -1);
    return 0;
}

// Allocate the C closures once under protection, including the one that
// prepares the frozen draw argument when the heap is close to its limit.
int setup_slice_thread(lua_State* state) {
    auto* self = UiVm::Impl::from_state(state);
    luaL_sandboxthread(state);
    lua_pushcfunction(state, &prepare_draw, "caliper_prepare_draw");
    self->prepare_ref = lua_ref(state, -1);
    lua_pushcfunction(state, &resolve_draw, "caliper_resolve_draw");
    self->export_ref = lua_ref(state, -1);
    return 0;
}
#endif

}  // namespace

const std::uint32_t* lookup_ui_colormap_lut(std::string_view name) {
    return lookup_colormap_lut(name);
}

namespace {
constexpr std::string_view kUiColormapNames[] = {
    "viridis", "magma", "rdbu", "greys",
    "cividis", "inferno", "plasma", "turbo",
    "twilight", "coolwarm", "batlow", "vik",
    "roma", "oslo", "lajolla", "berlin",
};
}  // namespace

int lookup_ui_colormap_id(std::string_view name) {
    for (std::size_t i = 0; i < std::size(kUiColormapNames); ++i) {
        if (kUiColormapNames[i] == name)
            return static_cast<int>(i);
    }
    return -1;
}

const char* ui_colormap_names_text() {
    static const std::string names = [] {
        std::string text;
        for (const auto name : kUiColormapNames) {
            if (!text.empty()) text += ", ";
            text += name;
        }
        return text;
    }();
    return names.c_str();
}

bool resolve_ui_raw_source(const UiFrameInput& input, std::string_view slot, UiRawSource* out) {
    if (!out || slot.empty())
        return false;
    if (input.source_read) input.source_read(slot);
    if (input.source_resolver && input.source_resolver(slot, out))
        return true;
    const auto it = input.raw_sources.find(std::string(slot));
    if (it != input.raw_sources.end()) {
        *out = it->second;
        return true;
    }
    return false;
}

std::size_t ui_raw_dtype_size(UiRawDType dtype) {
    switch (dtype) {
        case UiRawDType::u8:
        case UiRawDType::i8:
        case UiRawDType::boolean: return 1;
        case UiRawDType::u16:
        case UiRawDType::i16:
        case UiRawDType::f16: return 2;
        case UiRawDType::u32:
        case UiRawDType::i32:
        case UiRawDType::f32: return 4;
        case UiRawDType::u64:
        case UiRawDType::i64:
        case UiRawDType::f64: return 8;
    }
    return 4;
}

bool ui_raw_dtype_is_float(UiRawDType dtype) {
    return dtype == UiRawDType::f16 || dtype == UiRawDType::f32 || dtype == UiRawDType::f64;
}

bool ui_raw_dtype_is_signed(UiRawDType dtype) {
    return dtype == UiRawDType::i8 || dtype == UiRawDType::i16 ||
           dtype == UiRawDType::i32 || dtype == UiRawDType::i64 ||
           ui_raw_dtype_is_float(dtype);
}

double ui_raw_read_scalar(const std::uint8_t* ptr, UiRawDType dtype) {
    switch (dtype) {
        case UiRawDType::u8: return static_cast<double>(ptr[0]);
        case UiRawDType::i8: return static_cast<double>(static_cast<std::int8_t>(ptr[0]));
        case UiRawDType::boolean: return ptr[0] != 0 ? 1.0 : 0.0;
        case UiRawDType::u16: {
            std::uint16_t v = 0;
            std::memcpy(&v, ptr, 2);
            return static_cast<double>(v);
        }
        case UiRawDType::i16: {
            std::int16_t v = 0;
            std::memcpy(&v, ptr, 2);
            return static_cast<double>(v);
        }
        case UiRawDType::f16: {
            std::uint16_t h = 0;
            std::memcpy(&h, ptr, 2);
            const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
            const std::uint32_t exp = (h >> 10) & 0x1fu;
            const std::uint32_t mant = h & 0x03ffu;
            std::uint32_t bits = 0;
            if (exp == 0) {
                if (mant == 0) {
                    bits = sign;
                } else {
                    std::uint32_t m = mant;
                    std::uint32_t e = 127 - 14;
                    while ((m & 0x0400u) == 0) {
                        m <<= 1;
                        --e;
                    }
                    m &= 0x03ffu;
                    bits = sign | (e << 23) | (m << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7f800000u | (mant << 13);
            } else {
                bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            return static_cast<double>(f);
        }
        case UiRawDType::u32: {
            std::uint32_t v = 0;
            std::memcpy(&v, ptr, 4);
            return static_cast<double>(v);
        }
        case UiRawDType::i32: {
            std::int32_t v = 0;
            std::memcpy(&v, ptr, 4);
            return static_cast<double>(v);
        }
        case UiRawDType::f32: {
            float v = 0.0f;
            std::memcpy(&v, ptr, 4);
            return static_cast<double>(v);
        }
        case UiRawDType::u64: {
            std::uint64_t v = 0;
            std::memcpy(&v, ptr, 8);
            return static_cast<double>(v);
        }
        case UiRawDType::i64: {
            std::int64_t v = 0;
            std::memcpy(&v, ptr, 8);
            return static_cast<double>(v);
        }
        case UiRawDType::f64: {
            double v = 0.0;
            std::memcpy(&v, ptr, 8);
            return v;
        }
    }
    return 0.0;
}

bool parse_ui_source_image_dims(
    const UiRawSource& src,
    bool scalar_only,
    int* out_w,
    int* out_h,
    int* out_channels,
    bool* out_chw,
    std::string* out_err,
    std::uint64_t* out_side,
    std::uint64_t* out_texels) {
    auto fail = [&](std::string msg) -> bool {
        if (out_err)
            *out_err = std::move(msg);
        return false;
    };
    const std::size_t ndim = src.shape.size();
    if (ndim != 2 && ndim != 3)
        return fail("source tensor shape must be 2-D or 3-D");
    for (std::size_t i = 0; i < ndim; ++i) {
        if (src.shape[i] <= 0)
            return fail("source tensor shape dimensions must be positive");
    }

    std::int64_t h = 0;
    std::int64_t w = 0;
    int channels = 1;
    bool chw = false;

    if (ndim == 2) {
        h = src.shape[0];
        w = src.shape[1];
        channels = 1;
        chw = false;
    } else {
        const std::int64_t d0 = src.shape[0];
        const std::int64_t d1 = src.shape[1];
        const std::int64_t d2 = src.shape[2];
        if (d2 == 1) {
            h = d0;
            w = d1;
            channels = 1;
            chw = false;
        } else if (d0 == 1) {
            h = d1;
            w = d2;
            channels = 1;
            chw = false;
        } else if (!scalar_only && (d2 == 3 || d2 == 4)) {
            h = d0;
            w = d1;
            channels = static_cast<int>(d2);
            chw = false;
        } else if (!scalar_only && (d0 == 3 || d0 == 4)) {
            channels = static_cast<int>(d0);
            h = d1;
            w = d2;
            chw = true;
        } else {
            return fail(
                scalar_only
                    ? "source tensor 3-D shape must be {1, rows, cols} or {rows, cols, 1}"
                    : "source tensor 3-D shape must be {H,W,1}, {1,H,W}, {H,W,3|4}, or {3|4,H,W}");
        }
    }

    if (out_side) *out_side = static_cast<std::uint64_t>(std::max(w, h));
    // Saturate before multiplication for malformed dimensions on both builds.
    const std::uint64_t uw = static_cast<std::uint64_t>(w);
    const std::uint64_t uh = static_cast<std::uint64_t>(h);
    const std::uint64_t size = uw > UINT64_MAX / uh ? UINT64_MAX : uw * uh;
    if (out_texels) *out_texels = size;
    if (w > static_cast<std::int64_t>(limits::kSourceTextureSideMax) ||
        h > static_cast<std::int64_t>(limits::kSourceTextureSideMax)) {
        return fail(
            "source texture dimensions (" + std::to_string(w) + "x" + std::to_string(h) +
            ") exceed maximum side " + std::to_string(limits::kSourceTextureSideMax));
    }
    const std::uint64_t texels = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
    if (texels > limits::kSourceTextureTexelsMax) {
        return fail(
            "source texture texels (" + std::to_string(texels) + ") exceed maximum " +
            std::to_string(limits::kSourceTextureTexelsMax));
    }
    const std::size_t elem_bytes = ui_raw_dtype_size(src.dtype);
    const std::uint64_t need_bytes = texels * static_cast<std::uint64_t>(channels) * elem_bytes;
    if (!src.data || src.byte_len < need_bytes) {
        return fail("source tensor byte buffer is shorter than its declared shape");
    }

    if (out_w) *out_w = static_cast<int>(w);
    if (out_h) *out_h = static_cast<int>(h);
    if (out_channels) *out_channels = channels;
    if (out_chw) *out_chw = chw;
    return true;
}

bool evaluate_ui_colormap(std::string_view name, double t, std::uint32_t* out_rgba) {
    const std::uint32_t* lut = lookup_colormap_lut(name);
    if (!lut || !out_rgba)
        return false;
    int idx = 0;
    if (!std::isnan(t)) {
        const double clamped = std::max(0.0, std::min(1.0, t));
        idx = static_cast<int>(clamped * 255.0 + 0.5);
        idx = std::max(0, std::min(255, idx));
    }
    *out_rgba = lut[idx];
    return true;
}

std::uint32_t evaluate_ui_series_color(std::size_t index_1based) {
    // Matches Sternbild data pigments (smalt, verdigris, olive_ochre, madder, slate)
    // followed by the 16-color categorical palette (BlueprintColorKey / blueprint_palette_color).
    static constexpr std::uint32_t kHouse[5] = {
        0xffad7746u,  // smalt
        0xff9ca93cu,  // verdigris
        0xff247486u,  // olive_ochre
        0xff745aa3u,  // madder
        0xff4c5255u,  // slate
    };
    static constexpr std::uint32_t kPalette[16] = CALIPER_SCENE_PALETTE_INIT;
    const std::size_t idx = index_1based > 0 ? (index_1based - 1) : 0;
    return idx < 5 ? kHouse[idx] : kPalette[(idx - 5) % 16];
}

std::uint32_t UiBackend::theme_series_color(std::size_t index_1based) const {
    return evaluate_ui_series_color(index_1based);
}

bool UiBackend::theme_colormap(std::string_view name, double t, std::uint32_t* out_rgba) const {
    return evaluate_ui_colormap(name, t, out_rgba);
}

void push_json_value(lua_State* L, const nlohmann::json& v, int depth, bool freeze) {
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
            push_json_value(L, v[static_cast<std::size_t>(i)], depth + 1, freeze);
            lua_rawseti(L, -2, i + 1);
        }
        if (freeze)
            lua_setreadonly(L, -1, 1);
        return;
    }
    if (v.is_object()) {
        lua_createtable(L, 0, static_cast<int>(std::min<std::size_t>(v.size(), 1024)));
        for (auto it = v.begin(); it != v.end(); ++it) {
            lua_pushlstring(L, it.key().data(), it.key().size());
            push_json_value(L, it.value(), depth + 1, freeze);
            lua_rawset(L, -3);
        }
        if (freeze)
            lua_setreadonly(L, -1, 1);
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

bool validate_ui_numeric_format(std::string_view fmt) {
    constexpr std::size_t kMaxFormatBytes = 32;
    if (fmt.size() > kMaxFormatBytes)
        return false;
    if (fmt.find('\0') != std::string_view::npos)
        return false;

    int conversions = 0;
    std::size_t i = 0;
    while (i < fmt.size()) {
        if (fmt[i] != '%') {
            ++i;
            continue;
        }
        if (i + 1 >= fmt.size())
            return false;
        if (fmt[i + 1] == '%') {
            i += 2;
            continue;
        }

        ++conversions;
        if (conversions > 1)
            return false;
        ++i;

        // Flags: [-+ #0]*
        while (i < fmt.size() &&
               (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '#' || fmt[i] == '0')) {
            ++i;
        }

        // Optional width: [0-9]{0,2}
        int width_digits = 0;
        while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') {
            ++width_digits;
            if (width_digits > 2)
                return false;
            ++i;
        }

        // Optional precision: (\.[0-9]{1,2})?
        if (i < fmt.size() && fmt[i] == '.') {
            ++i;
            int prec_digits = 0;
            while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') {
                ++prec_digits;
                if (prec_digits > 2)
                    return false;
                ++i;
            }
            if (prec_digits == 0)
                return false;
        }

        // Conversion character: [fFeEgG]
        if (i >= fmt.size())
            return false;
        const char ch = fmt[i];
        if (ch != 'f' && ch != 'F' && ch != 'e' && ch != 'E' && ch != 'g' && ch != 'G')
            return false;
        ++i;
    }

    return true;
}

bool validate_ui_int_format(std::string_view fmt) {
    constexpr std::size_t kMaxFormatBytes = 32;
    if (fmt.size() > kMaxFormatBytes)
        return false;
    if (fmt.find('\0') != std::string_view::npos)
        return false;

    int conversions = 0;
    std::size_t i = 0;
    while (i < fmt.size()) {
        if (fmt[i] != '%') {
            ++i;
            continue;
        }
        if (i + 1 >= fmt.size())
            return false;
        if (fmt[i + 1] == '%') {
            i += 2;
            continue;
        }

        ++conversions;
        if (conversions > 1)
            return false;
        ++i;

        // Flags: [-+ #0]*
        while (i < fmt.size() &&
               (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '#' || fmt[i] == '0')) {
            ++i;
        }

        // Optional width: [0-9]{0,2}
        int width_digits = 0;
        while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') {
            ++width_digits;
            if (width_digits > 2)
                return false;
            ++i;
        }

        // Optional precision: (\.[0-9]{1,2})?
        if (i < fmt.size() && fmt[i] == '.') {
            ++i;
            int prec_digits = 0;
            while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') {
                ++prec_digits;
                if (prec_digits > 2)
                    return false;
                ++i;
            }
            if (prec_digits == 0)
                return false;
        }

        // Conversion character: [di]
        if (i >= fmt.size())
            return false;
        const char ch = fmt[i];
        if (ch != 'd' && ch != 'i')
            return false;
        ++i;
    }

    return true;
}

void push_canvas_input_fields(
    lua_State* state,
    const UiCanvasInput& inp,
    bool include_canvas_extras = false) {
    auto push_buttons = [&](const UiMouseButtons& b) {
        lua_createtable(state, 0, 3);
        lua_pushboolean(state, b.left ? 1 : 0);
        lua_setfield(state, -2, "left");
        lua_pushboolean(state, b.right ? 1 : 0);
        lua_setfield(state, -2, "right");
        lua_pushboolean(state, b.middle ? 1 : 0);
        lua_setfield(state, -2, "middle");
        lua_setreadonly(state, -1, 1);
    };

    lua_pushboolean(state, inp.hovered ? 1 : 0);
    lua_setfield(state, -2, "hovered");
    lua_pushboolean(state, inp.active ? 1 : 0);
    lua_setfield(state, -2, "active");
    lua_pushnumber(state, static_cast<double>(inp.x));
    lua_setfield(state, -2, "x");
    lua_pushnumber(state, static_cast<double>(inp.y));
    lua_setfield(state, -2, "y");
    lua_pushnumber(state, static_cast<double>(inp.dx));
    lua_setfield(state, -2, "dx");
    lua_pushnumber(state, static_cast<double>(inp.dy));
    lua_setfield(state, -2, "dy");
    if (include_canvas_extras) {
        lua_pushnumber(state, static_cast<double>(inp.origin_x));
        lua_setfield(state, -2, "origin_x");
        lua_pushnumber(state, static_cast<double>(inp.origin_y));
        lua_setfield(state, -2, "origin_y");
    }
    lua_pushnumber(state, static_cast<double>(inp.drag_x));
    lua_setfield(state, -2, "drag_x");
    lua_pushnumber(state, static_cast<double>(inp.drag_y));
    lua_setfield(state, -2, "drag_y");
    lua_pushnumber(state, static_cast<double>(inp.wheel));
    lua_setfield(state, -2, "wheel");
    lua_pushnumber(state, static_cast<double>(inp.wheel_x));
    lua_setfield(state, -2, "wheel_x");

    lua_pushboolean(state, inp.down.left ? 1 : 0);
    lua_setfield(state, -2, "down");
    if (include_canvas_extras) {
        lua_pushboolean(state, inp.pressed.left ? 1 : 0);
        lua_setfield(state, -2, "pressed");
        lua_pushboolean(state, inp.dragging ? 1 : 0);
        lua_setfield(state, -2, "dragging");
    }
    lua_pushboolean(state, inp.clicked.left ? 1 : 0);
    lua_setfield(state, -2, "clicked");
    lua_pushboolean(state, inp.double_clicked.left ? 1 : 0);
    lua_setfield(state, -2, "double_clicked");
    lua_pushboolean(state, inp.released.left ? 1 : 0);
    lua_setfield(state, -2, "released");

    push_buttons(inp.down);
    lua_setfield(state, -2, "buttons_down");
    if (include_canvas_extras) {
        push_buttons(inp.pressed);
        lua_setfield(state, -2, "buttons_pressed");
    }
    push_buttons(inp.clicked);
    lua_setfield(state, -2, "buttons_clicked");
    push_buttons(inp.double_clicked);
    lua_setfield(state, -2, "buttons_double_clicked");
    push_buttons(inp.released);
    lua_setfield(state, -2, "buttons_released");

    lua_createtable(state, 0, 4);
    lua_pushboolean(state, inp.mods.ctrl ? 1 : 0);
    lua_setfield(state, -2, "ctrl");
    lua_pushboolean(state, inp.mods.shift ? 1 : 0);
    lua_setfield(state, -2, "shift");
    lua_pushboolean(state, inp.mods.alt ? 1 : 0);
    lua_setfield(state, -2, "alt");
    lua_pushboolean(state, inp.mods.super ? 1 : 0);
    lua_setfield(state, -2, "super");
    lua_setreadonly(state, -1, 1);
    lua_setfield(state, -2, "mods");
}

void push_pick_key(lua_State* state, const UiPickKey& k) {
    switch (k.kind) {
        case UiPickKey::Kind::Int:
            lua_pushnumber(state, static_cast<double>(k.int_value));
            break;
        case UiPickKey::Kind::Number:
            lua_pushnumber(state, k.num_value);
            break;
        case UiPickKey::Kind::String:
            lua_pushlstring(state, k.str_value.data(), k.str_value.size());
            break;
        case UiPickKey::Kind::None:
        default:
            lua_pushnil(state);
            break;
    }
}

bool parse_lua_pick_key(lua_State* state, int idx, UiPickKey* out, const char* /*err_ctx*/) {
    if (!out)
        return false;
    const int abs_idx = lua_absindex(state, idx);
    const int t = lua_type(state, abs_idx);
    if (t == LUA_TNUMBER) {
        const double d = lua_tonumber(state, abs_idx);
        if (!std::isfinite(d))
            return false;
        *out = UiPickKey::from_double(d);
        return true;
    }
    if (t == LUA_TSTRING) {
        std::size_t slen = 0;
        const char* s = lua_tolstring(state, abs_idx, &slen);
        if (slen == 0 || slen > limits::kInputTextBytesMax)
            return false;
        *out = UiPickKey::from_string(std::string(s, slen));
        return true;
    }
    return false;
}

std::vector<UiPickKey> parse_lua_pick_keys_array(lua_State* state, int idx, const char* err_ctx) {
    const int abs_idx = lua_absindex(state, idx);
    if (lua_type(state, abs_idx) != LUA_TTABLE)
        luaL_error(state, "%s field 'keys' must be an array of numbers or strings", err_ctx);
    const std::size_t len = static_cast<std::size_t>(std::max(0, lua_objlen(state, abs_idx)));
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    self->consume_guard(state, len, self->limits.max_resource_elements,
                        self->resource_elements_max_used, "pick keys");
    if (len > kPickKeysMax)
        self->fail_guard(state, std::string(err_ctx) + " field 'keys' exceeds maximum of " +
            std::to_string(kPickKeysMax) + " entries");
    std::vector<UiPickKey> out;
    out.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
        lua_rawgeti(state, abs_idx, static_cast<int>(i) + 1);
        UiPickKey pk;
        const bool ok = parse_lua_pick_key(state, -1, &pk, err_ctx);
        lua_pop(state, 1);
        if (!ok) {
            luaL_error(
                state,
                "%s field 'keys' element %zu must be a finite number or non-empty string",
                err_ctx,
                i + 1);
        }
        out.push_back(std::move(pk));
    }
    return out;
}

void push_pick_data_table_ex(lua_State* state, const UiPickData& p, bool ensure_keys) {
    lua_createtable(state, 0, 19);
    if (p.key.has_value() && !p.key->empty()) {
        push_pick_key(state, *p.key);
        lua_setfield(state, -2, "key");
    } else if (p.index.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.index));
        lua_setfield(state, -2, "key");
    }
    if (!p.keys.empty()) {
        lua_createtable(state, static_cast<int>(p.keys.size()), 0);
        for (std::size_t i = 0; i < p.keys.size(); ++i) {
            push_pick_key(state, p.keys[i]);
            lua_rawseti(state, -2, static_cast<int>(i) + 1);
        }
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "keys");
    } else if (ensure_keys) {
        if (p.key.has_value() && !p.key->empty()) {
            lua_createtable(state, 1, 0);
            push_pick_key(state, *p.key);
            lua_rawseti(state, -2, 1);
            lua_setreadonly(state, -1, 1);
            lua_setfield(state, -2, "keys");
        } else if (p.index.has_value()) {
            lua_createtable(state, 1, 0);
            lua_pushnumber(state, static_cast<double>(*p.index));
            lua_rawseti(state, -2, 1);
            lua_setreadonly(state, -1, 1);
            lua_setfield(state, -2, "keys");
        }
    }
    if (p.panel.has_value() && !p.panel->empty()) {
        lua_pushlstring(state, p.panel->data(), p.panel->size());
        lua_setfield(state, -2, "panel");
    }
    lua_pushnumber(state, static_cast<double>(p.version));
    lua_setfield(state, -2, "version");
    if (p.entity.has_value()) {
        lua_pushlstring(state, p.entity->data(), p.entity->size());
        lua_setfield(state, -2, "entity");
    }
    if (p.space.has_value() && !p.space->empty()) {
        lua_pushlstring(state, p.space->data(), p.space->size());
        lua_setfield(state, -2, "space");
    } else {
        lua_pushliteral(state, "default");
        lua_setfield(state, -2, "space");
    }
    if (p.index.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.index));
        lua_setfield(state, -2, "index");
    }
    if (p.row_id.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.row_id));
        lua_setfield(state, -2, "row_id");
    }
    if (p.row.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.row));
        lua_setfield(state, -2, "row");
    }
    if (p.column.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.column));
        lua_setfield(state, -2, "column");
    }
    if (p.x.has_value()) {
        lua_pushnumber(state, *p.x);
        lua_setfield(state, -2, "x");
    }
    if (p.y.has_value()) {
        lua_pushnumber(state, *p.y);
        lua_setfield(state, -2, "y");
    }
    if (p.z.has_value()) {
        lua_pushnumber(state, *p.z);
        lua_setfield(state, -2, "z");
    }
    if (p.value.has_value()) {
        lua_pushnumber(state, *p.value);
        lua_setfield(state, -2, "value");
    }
    if (p.step.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.step));
        lua_setfield(state, -2, "step");
    }
    if (p.annotation.has_value()) {
        lua_pushlstring(state, p.annotation->data(), p.annotation->size());
        lua_setfield(state, -2, "annotation");
    }
    if (p.program.has_value()) {
        lua_pushlstring(state, p.program->data(), p.program->size());
        lua_setfield(state, -2, "program");
    }
    if (p.item.has_value()) {
        lua_pushnumber(state, static_cast<double>(*p.item));
        lua_setfield(state, -2, "item");
    }
    if (!p.fields.empty()) {
        lua_createtable(state, 0, static_cast<int>(p.fields.size()));
        for (const auto& kv : p.fields) {
            lua_pushlstring(state, kv.first.data(), kv.first.size());
            lua_pushnumber(state, kv.second);
            lua_rawset(state, -3);
        }
        lua_setreadonly(state, -1, 1);
        lua_setfield(state, -2, "fields");
    }
    lua_setreadonly(state, -1, 1);
}

void push_pick_data_table(lua_State* state, const UiPickData& p) {
    push_pick_data_table_ex(state, p, /*ensure_keys=*/false);
}

void push_canvas_input_table(lua_State* state, const UiCanvasInput& inp, bool include_tex) {
    lua_createtable(state, 0, include_tex ? 25 : 25);
    push_canvas_input_fields(state, inp, /*include_canvas_extras=*/!include_tex);

    if (!include_tex) {
        if (!inp.hit.empty())
            lua_pushlstring(state, inp.hit.data(), inp.hit.size());
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "hit");
    }

    if (include_tex) {
        if (inp.tex_x.has_value())
            lua_pushnumber(state, static_cast<double>(*inp.tex_x));
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "tex_x");

        if (inp.tex_y.has_value())
            lua_pushnumber(state, static_cast<double>(*inp.tex_y));
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "tex_y");

        if (inp.texel_index.has_value())
            lua_pushnumber(state, static_cast<double>(*inp.texel_index));
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "index");

        if (inp.space.has_value())
            lua_pushlstring(state, inp.space->data(), inp.space->size());
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "space");

        if (inp.pick.has_value())
            push_pick_data_table(state, *inp.pick);
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "pick");

        if (inp.hover_pick.has_value())
            push_pick_data_table(state, *inp.hover_pick);
        else
            lua_pushnil(state);
        lua_setfield(state, -2, "hover_pick");
    }

    lua_setreadonly(state, -1, 1);
}

void push_scene_input_table(lua_State* state, const UiSceneInput& inp) {
    lua_createtable(state, 0, 21);
    push_canvas_input_fields(state, inp.canvas, /*include_canvas_extras=*/false);

    if (inp.pick.has_value())
        push_pick_data_table(state, *inp.pick);
    else
        lua_pushnil(state);
    lua_setfield(state, -2, "pick");

    if (inp.hover_pick.has_value())
        push_pick_data_table(state, *inp.hover_pick);
    else
        lua_pushnil(state);
    lua_setfield(state, -2, "hover_pick");

    lua_setreadonly(state, -1, 1);
}

void push_canvas_local_pointer_table(lua_State* state, const UiCanvasLocalPointer& lp) {
    lua_createtable(state, 0, 16);
    lua_pushboolean(state, lp.hovered ? 1 : 0);
    lua_setfield(state, -2, "hovered");
    lua_pushboolean(state, lp.active ? 1 : 0);
    lua_setfield(state, -2, "active");
    lua_pushnumber(state, static_cast<double>(lp.x));
    lua_setfield(state, -2, "x");
    lua_pushnumber(state, static_cast<double>(lp.y));
    lua_setfield(state, -2, "y");
    lua_pushnumber(state, static_cast<double>(lp.dx));
    lua_setfield(state, -2, "dx");
    lua_pushnumber(state, static_cast<double>(lp.dy));
    lua_setfield(state, -2, "dy");
    lua_pushnumber(state, static_cast<double>(lp.origin_x));
    lua_setfield(state, -2, "origin_x");
    lua_pushnumber(state, static_cast<double>(lp.origin_y));
    lua_setfield(state, -2, "origin_y");
    lua_pushnumber(state, static_cast<double>(lp.drag_x));
    lua_setfield(state, -2, "drag_x");
    lua_pushnumber(state, static_cast<double>(lp.drag_y));
    lua_setfield(state, -2, "drag_y");
    lua_pushboolean(state, lp.down ? 1 : 0);
    lua_setfield(state, -2, "down");
    lua_pushboolean(state, lp.pressed ? 1 : 0);
    lua_setfield(state, -2, "pressed");
    lua_pushboolean(state, lp.dragging ? 1 : 0);
    lua_setfield(state, -2, "dragging");
    lua_pushboolean(state, lp.released ? 1 : 0);
    lua_setfield(state, -2, "released");
    lua_pushboolean(state, lp.clicked ? 1 : 0);
    lua_setfield(state, -2, "clicked");
    lua_pushboolean(state, lp.double_clicked ? 1 : 0);
    lua_setfield(state, -2, "double_clicked");
    lua_setreadonly(state, -1, 1);
}

UiImageOptions parse_ui_image_opts(
    lua_State* state,
    int opts_idx,
    const char* fn_name,
    const char* default_colormap) {
    UiImageOptions opts;
    opts.colormap = default_colormap ? std::string(default_colormap) : std::string("greys");
    if (!lua_isnoneornil(state, opts_idx)) {
        luaL_checktype(state, opts_idx, LUA_TTABLE);
        const int oidx = lua_absindex(state, opts_idx);

        auto read_opt_nonneg_float = [&](const char* key, float& target) {
            lua_pushstring(state, key);
            lua_rawget(state, oidx);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v) || v < 0.0 ||
                    std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max()) ||
                    !std::isfinite(static_cast<float>(v)))
                    luaL_error(state, "%s option '%s' must be a finite non-negative number", fn_name, key);
                target = static_cast<float>(v);
                return;
            }
            lua_pop(state, 1);
        };

        auto read_opt_double = [&](const char* key, std::optional<double>& target) {
            lua_pushstring(state, key);
            lua_rawget(state, oidx);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v))
                    luaL_error(state, "%s option '%s' must be a finite number", fn_name, key);
                target = v;
                return;
            }
            lua_pop(state, 1);
        };

        read_opt_nonneg_float("width", opts.width);
        read_opt_nonneg_float("height", opts.height);
        read_opt_double("min", opts.min_val);
        read_opt_double("max", opts.max_val);

        lua_pushstring(state, "colormap");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'colormap' must be a string", fn_name);
            }
            std::size_t clen = 0;
            const char* cs = lua_tolstring(state, -1, &clen);
            opts.colormap.assign(cs, clen);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "border");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'border' must be a boolean", fn_name);
            }
            opts.border = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "selectable");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'selectable' must be a boolean", fn_name);
            }
            opts.selectable = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "space");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'space' must be a string ('pixels', 'plot', or 'world')", fn_name);
            }
            std::size_t slen = 0;
            const char* ss = lua_tolstring(state, -1, &slen);
            const std::string space_str(ss, slen);
            lua_pop(state, 1);
            if (space_str == "pixels") {
                opts.space = UiCoordSpace::Pixels;
            } else if (space_str == "plot") {
                opts.space = UiCoordSpace::Plot;
            } else if (space_str == "world") {
                opts.space = UiCoordSpace::World;
            } else {
                luaL_error(
                    state,
                    "unknown %s option 'space' value '%s' (expected 'pixels', 'plot', or 'world')",
                    fn_name,
                    space_str.c_str());
            }
        } else {
            lua_pop(state, 1);
        }

        read_opt_double("z", opts.z);

        lua_pushstring(state, "key");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            UiPickKey pk;
            if (!parse_lua_pick_key(state, -1, &pk, fn_name)) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'key' must be a finite number or non-empty string", fn_name);
            }
            opts.key = std::move(pk);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "key_space");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'key_space' must be a string", fn_name);
            }
            std::size_t klen = 0;
            const char* ks = lua_tolstring(state, -1, &klen);
            if (klen > limits::kInputTextBytesMax) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'key_space' exceeds maximum byte length", fn_name);
            }
            opts.key_space.assign(ks, klen);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "auto_highlight");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'auto_highlight' must be a boolean", fn_name);
            }
            opts.auto_highlight = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    }

    if (!lookup_colormap_lut(opts.colormap))
        luaL_error(state, "unknown colormap '%s'. Valid names: %s", opts.colormap.c_str(), ui_colormap_names_text());

    return opts;
}

DecodedUiImage parse_and_rasterize_ui_image(
    lua_State* state,
    UiVm::Impl* self,
    int first_arg,
    const char* fn_name) {
    luaL_checktype(state, first_arg, LUA_TTABLE);
    const int arg_table = lua_absindex(state, first_arg);

    int img_w = 0;
    int img_h = 0;
    int channels = 1;
    bool chw = false;
    int values_idx = arg_table;
    int opts_idx = first_arg + 1;
    bool pushed_values = false;

    auto check_pos_dim = [&](double d, const char* dim_name) -> int {
        constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
        if (!std::isfinite(d) || std::floor(d) != d || d < 1.0 || d > kMaxInt)
            luaL_error(state, "%s %s must be a positive integer", fn_name, dim_name);
        return static_cast<int>(d);
    };

    if (lua_type(state, first_arg + 1) == LUA_TNUMBER) {
        img_w = check_pos_dim(luaL_checknumber(state, first_arg + 1), "width");
        img_h = check_pos_dim(luaL_checknumber(state, first_arg + 2), "height");
        channels = 1;
        chw = false;
        values_idx = arg_table;
        opts_idx = first_arg + 3;
    } else {
        lua_pushstring(state, "shape");
        lua_rawget(state, arg_table);
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "%s tensor must have a 'shape' table", fn_name);
        }
        const int shape_idx = lua_absindex(state, -1);
        const int ndim = lua_objlen(state, shape_idx);
        if (ndim != 2 && ndim != 3) {
            lua_pop(state, 1);
            luaL_error(state, "%s tensor shape must be 2-D or 3-D", fn_name);
        }
        int dims[3] = {0, 0, 0};
        for (int i = 0; i < ndim; ++i) {
            lua_rawgeti(state, shape_idx, i + 1);
            int isnum = 0;
            const double dv = lua_tonumberx(state, -1, &isnum);
            lua_pop(state, 1);
            if (!isnum) {
                lua_pop(state, 1);
                luaL_error(state, "%s tensor shape dimension %d must be a positive integer", fn_name, i + 1);
            }
            dims[i] = check_pos_dim(dv, "shape dimension");
        }
        lua_pop(state, 1);

        if (ndim == 2) {
            img_h = dims[0];
            img_w = dims[1];
            channels = 1;
            chw = false;
        } else {
            const int d0 = dims[0];
            const int d1 = dims[1];
            const int d2 = dims[2];
            if (d2 == 1) {
                img_h = d0;
                img_w = d1;
                channels = 1;
                chw = false;
            } else if (d0 == 1) {
                img_h = d1;
                img_w = d2;
                channels = 1;
                chw = false;
            } else if (d2 == 3 || d2 == 4) {
                img_h = d0;
                img_w = d1;
                channels = d2;
                chw = false;
            } else if (d0 == 3 || d0 == 4) {
                channels = d0;
                img_h = d1;
                img_w = d2;
                chw = true;
            } else {
                luaL_error(
                    state,
                    "%s tensor 3-D shape must be {H,W,1}, {1,H,W}, {H,W,3|4}, or {3|4,H,W}",
                    fn_name);
            }
        }

        lua_pushstring(state, "values");
        lua_rawget(state, arg_table);
        if (!lua_istable(state, -1)) {
            lua_pop(state, 1);
            luaL_error(state, "%s tensor must have a 'values' table", fn_name);
        }
        values_idx = lua_absindex(state, -1);
        pushed_values = true;
        opts_idx = first_arg + 1;
    }

    const std::size_t uw = static_cast<std::size_t>(img_w);
    const std::size_t uh = static_cast<std::size_t>(img_h);
    const std::size_t pixels =
        (uh != 0 && uw > std::numeric_limits<std::size_t>::max() / uh)
            ? std::numeric_limits<std::size_t>::max()
            : (uw * uh);
    self->consume_image_pixels(state, pixels);

    UiImageOptions opts;
    if (!lua_isnoneornil(state, opts_idx)) {
        luaL_checktype(state, opts_idx, LUA_TTABLE);
        const int oidx = lua_absindex(state, opts_idx);

        auto read_opt_nonneg_float = [&](const char* key, float& target) {
            lua_pushstring(state, key);
            lua_rawget(state, oidx);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v) || v < 0.0 ||
                    std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max()) ||
                    !std::isfinite(static_cast<float>(v)))
                    luaL_error(state, "%s option '%s' must be a finite non-negative number", fn_name, key);
                target = static_cast<float>(v);
                return;
            }
            lua_pop(state, 1);
        };

        auto read_opt_double = [&](const char* key, std::optional<double>& target) {
            lua_pushstring(state, key);
            lua_rawget(state, oidx);
            if (!lua_isnil(state, -1)) {
                int isnum = 0;
                const double v = lua_tonumberx(state, -1, &isnum);
                lua_pop(state, 1);
                if (!isnum || !std::isfinite(v))
                    luaL_error(state, "%s option '%s' must be a finite number", fn_name, key);
                target = v;
                return;
            }
            lua_pop(state, 1);
        };

        read_opt_nonneg_float("width", opts.width);
        read_opt_nonneg_float("height", opts.height);
        read_opt_double("min", opts.min_val);
        read_opt_double("max", opts.max_val);

        lua_pushstring(state, "colormap");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'colormap' must be a string", fn_name);
            }
            std::size_t clen = 0;
            const char* cs = lua_tolstring(state, -1, &clen);
            opts.colormap.assign(cs, clen);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "border");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'border' must be a boolean", fn_name);
            }
            opts.border = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "selectable");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'selectable' must be a boolean", fn_name);
            }
            opts.selectable = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "space");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'space' must be a string ('pixels', 'plot', or 'world')", fn_name);
            }
            std::size_t slen = 0;
            const char* ss = lua_tolstring(state, -1, &slen);
            const std::string space_str(ss, slen);
            lua_pop(state, 1);
            if (space_str == "pixels") {
                opts.space = UiCoordSpace::Pixels;
            } else if (space_str == "plot") {
                opts.space = UiCoordSpace::Plot;
            } else if (space_str == "world") {
                opts.space = UiCoordSpace::World;
            } else {
                luaL_error(
                    state,
                    "unknown %s option 'space' value '%s' (expected 'pixels', 'plot', or 'world')",
                    fn_name,
                    space_str.c_str());
            }
        } else {
            lua_pop(state, 1);
        }

        read_opt_double("z", opts.z);

        lua_pushstring(state, "key");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            UiPickKey pk;
            if (!parse_lua_pick_key(state, -1, &pk, fn_name)) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'key' must be a finite number or non-empty string", fn_name);
            }
            opts.key = std::move(pk);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "key_space");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TSTRING) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'key_space' must be a string", fn_name);
            }
            std::size_t klen = 0;
            const char* ks = lua_tolstring(state, -1, &klen);
            if (klen > limits::kInputTextBytesMax) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'key_space' exceeds maximum byte length", fn_name);
            }
            opts.key_space.assign(ks, klen);
        }
        lua_pop(state, 1);

        lua_pushstring(state, "auto_highlight");
        lua_rawget(state, oidx);
        if (!lua_isnil(state, -1)) {
            if (lua_type(state, -1) != LUA_TBOOLEAN) {
                lua_pop(state, 1);
                luaL_error(state, "%s option 'auto_highlight' must be a boolean", fn_name);
            }
            opts.auto_highlight = (lua_toboolean(state, -1) != 0);
        }
        lua_pop(state, 1);
    }

    const std::uint32_t* lut = lookup_colormap_lut(opts.colormap);
    if (!lut)
        luaL_error(state, "unknown colormap '%s'. Valid names: %s", opts.colormap.c_str(), ui_colormap_names_text());

    // Checked product: on wasm32 size_t has 32 bits, and a wrapped count would pass the length check below.
    const std::size_t uch = static_cast<std::size_t>(channels);
    if (uch == 0 || pixels > std::numeric_limits<std::size_t>::max() / uch)
        luaL_error(state, "%s image size overflows the element count", fn_name);
    const std::size_t total_elems = pixels * uch;
    const int avail_elems = lua_objlen(state, values_idx);
    if (avail_elems < 0 || static_cast<std::size_t>(avail_elems) < total_elems) {
        luaL_error(
            state,
            "%s values array must contain at least %zu elements (got %d)",
            fn_name,
            total_elems,
            avail_elems);
    }

    std::vector<double> raw(total_elems);
    bool image_has_nonfinite = false;
    for (std::size_t i = 0; i < total_elems; ++i) {
        lua_rawgeti(state, values_idx, static_cast<int>(i) + 1);
        int isnum = 0;
        const double v = lua_tonumberx(state, -1, &isnum);
        lua_pop(state, 1);
        if (!isnum)
            luaL_error(state, "%s values element %d must be a number", fn_name, static_cast<int>(i) + 1);
        if (!std::isfinite(v))
            image_has_nonfinite = true;
        raw[i] = v;
    }
    if (image_has_nonfinite && self)
        self->record_nan_source(std::string(fn_name));

    if (pushed_values)
        lua_pop(state, 1);

    DecodedUiImage out;
    out.width = img_w;
    out.height = img_h;
    out.opts = std::move(opts);
    out.rgba.resize(pixels);

    if (channels == 1) {
        double data_min = std::numeric_limits<double>::infinity();
        double data_max = -std::numeric_limits<double>::infinity();
        bool any_finite = false;
        if (!out.opts.min_val.has_value() || !out.opts.max_val.has_value()) {
            for (double v : raw) {
                if (std::isfinite(v)) {
                    any_finite = true;
                    if (v < data_min) data_min = v;
                    if (v > data_max) data_max = v;
                }
            }
        }
        const double lo = out.opts.min_val.value_or(any_finite ? data_min : 0.0);
        const double hi = out.opts.max_val.value_or(any_finite ? data_max : 1.0);
        const double span = hi - lo;
        for (std::size_t i = 0; i < pixels; ++i) {
            const double v = raw[i];
            double t = 0.0;
            if (std::isfinite(v)) {
                if (hi <= lo) {
                    t = (v > lo) ? 1.0 : 0.0;
                } else {
                    t = std::clamp((v - lo) / span, 0.0, 1.0);
                }
            }
            const int idx = std::clamp(static_cast<int>(t * 255.0 + 0.5), 0, 255);
            out.rgba[i] = lut[idx];
        }
    } else {
        const bool has_explicit_range = out.opts.min_val.has_value() && out.opts.max_val.has_value();
        bool unit_scale = false;
        if (!has_explicit_range) {
            double min_c = std::numeric_limits<double>::infinity();
            double max_c = -std::numeric_limits<double>::infinity();
            bool any_finite = false;
            for (double v : raw) {
                if (std::isfinite(v)) {
                    any_finite = true;
                    if (v < min_c) min_c = v;
                    if (v > max_c) max_c = v;
                }
            }
            unit_scale = any_finite && min_c >= 0.0 && max_c <= 1.0;
        }

        const double lo = has_explicit_range ? *out.opts.min_val : 0.0;
        const double hi = has_explicit_range ? *out.opts.max_val : 1.0;
        const double span = hi - lo;

        auto to_u8 = [&](double v) -> std::uint32_t {
            if (!std::isfinite(v))
                return 0u;
            double scaled = 0.0;
            if (has_explicit_range) {
                if (hi <= lo)
                    scaled = (v > lo) ? 255.0 : 0.0;
                else
                    scaled = ((v - lo) / span) * 255.0;
            } else if (unit_scale) {
                scaled = v * 255.0;
            } else {
                scaled = v;
            }
            if (scaled <= 0.0)
                return 0u;
            if (scaled >= 255.0)
                return 255u;
            return static_cast<std::uint32_t>(scaled + 0.5);
        };

        for (std::size_t i = 0; i < pixels; ++i) {
            double rv = 0.0;
            double gv = 0.0;
            double bv = 0.0;
            std::uint32_t a8 = 255u;
            if (chw) {
                rv = raw[i];
                gv = raw[pixels + i];
                bv = raw[2 * pixels + i];
                if (channels == 4)
                    a8 = to_u8(raw[3 * pixels + i]);
            } else {
                const std::size_t base = i * static_cast<std::size_t>(channels);
                rv = raw[base + 0];
                gv = raw[base + 1];
                bv = raw[base + 2];
                if (channels == 4)
                    a8 = to_u8(raw[base + 3]);
            }
            out.rgba[i] = to_u8(rv) | (to_u8(gv) << 8) | (to_u8(bv) << 16) | (a8 << 24);
        }
    }

    return out;
}

UiCheckResult check_and_compile_ui_piece(
    std::string_view source,
    std::size_t max_source_bytes,
    std::string_view piece) {
    UiCheckResult out;

    // Analysis can create a VM too. Publish both process flags before
    // any frontend, sandbox or host module can observe them.
    static std::once_flag luau_flags;
    std::call_once(luau_flags, []() {
        DFFlag::LuauGcHeapShrinkFix.value = true;
        FInt::DebugLuauTypeFunctionRuntimeHeapLimit.value = kTypeFunctionHeapLimitBytes;
    });

    if (max_source_bytes > 0 && source.size() > max_source_bytes) {
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        out.diagnostic.message =
            "UI piece source exceeds maximum size of " +
            std::to_string(max_source_bytes) + " bytes (" +
            std::to_string(source.size()) + " bytes).";
        return out;
    }

    try {
        caliper_load::Span check{"luau.check", piece};
        InMemoryFileResolver file_resolver;
        file_resolver.sources.emplace(kUiModuleName, std::string(source));

        StrictConfigResolver config_resolver;

        Luau::FrontendOptions options;
        options.retainFullTypeGraphs = false;
        options.runLintChecks = false;

#ifndef __EMSCRIPTEN__
        // Luau frontends share Unifiable counters during construction and type checks.
        // Protect the frontend lifetime, then compile bytecode and run scripts independently.
        static std::mutex analysis_mutex;
        std::lock_guard analysis_lock(analysis_mutex);
#endif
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
        bool audio_defs_ok = true;
        if (caliper_audio::enabled()) {
            const Luau::LoadDefinitionFileResult audio_def_res = frontend.loadDefinitionFile(
                frontend.globals,
                frontend.globals.globalScope,
                kUiAudioDefinitions,
                "@caliper_audio",
                /*captureComments=*/false);
            audio_defs_ok = audio_def_res.success;
        }
        Luau::freeze(frontend.globals.globalTypes);

        if (!def_res.success || !audio_defs_ok) {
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

        if (const Luau::SourceModule* sm = frontend.getSourceModule(kUiModuleName); sm && sm->root) {
            out.analysis = analyze_ui_piece_ast(sm->root);
            out.lint = out.analysis.lint;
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

    caliper_load::Span compile{"luau.compile", piece};
    Luau::BytecodeBuilder bytecode_builder;
    Luau::CompileOptions compile_opts;
    compile_opts.optimizationLevel = 1;
    compile_opts.debugLevel = 1;
    Luau::ParseOptions parse_opts;

    try {
        Luau::compileOrThrow(bytecode_builder, std::string(source), compile_opts, parse_opts);
    } catch (const Luau::ParseErrors& e) {
        out.lint.clear();
        out.analysis = {};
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
        out.lint.clear();
        out.analysis = {};
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        out.diagnostic.message = e.what();
        out.diagnostic.line = static_cast<int>(e.getLocation().begin.line) + 1;
        out.diagnostic.column = static_cast<int>(e.getLocation().begin.column) + 1;
        return out;
    } catch (const std::exception& e) {
        out.lint.clear();
        out.analysis = {};
        out.diagnostic.code = caliper_codes::kPieceUiParseError;
        out.diagnostic.message = e.what();
        return out;
    }

    out.bytecode = bytecode_builder.getBytecode();
    return out;
}

UiVm::Impl::~Impl() {
    close();
}

void UiVm::Impl::close() {
#ifdef __EMSCRIPTEN__
    audio = {};
#endif
    if (L) {
        lua_callbacks(L)->interrupt = nullptr;
        lua_callbacks(L)->userdata = nullptr;
        lua_close(L);
        L = nullptr;
    }
    memory.last_collected_live_bytes = 0;
    T = nullptr;
    thread_ref = LUA_NOREF;
    draw_ref = LUA_NOREF;
    ready = false;
    active_input = nullptr;
    active_backend = nullptr;
    plot_open = false;
    scene_open = false;
    canvas_reserved = false;
    canvas_explicit_scope = false;
    active_canvas_id.clear();
    active_plot_hit_key.clear();
    active_scene_hit_key.clear();
    active_canvas_cached_hit.clear();
    active_canvas_cached_hit_x = 0.0f;
    active_canvas_cached_hit_y = 0.0f;
    active_canvas_cached_hit_has_pos = false;
    active_coord_space = UiCoordSpace::Pixels;
    canvas_transform_depth = 0;
    reset_path_recording();
    last_canvas_hits.clear();
    staged_canvas_hits.clear();
    anim.clear();
    gestures.reset();
    pen_epoch = 0;
    table_depth = 0;
    tab_bar_depth = 0;
    tab_item_depth = 0;
    disabled_depth = 0;
    commands_count = 0;
    cmd_array_values_max_used = 0;
    cmd_buffer_bytes_used = 0;
    tensor_values_max_used = 0;
    table_rows_max_used = 0;
    resource_elements_max_used = 0;
    heatmap_cells_drawn = 0;
    image_pixels_drawn = 0;
    scene_views_drawn = 0;
    scene_points_drawn = 0;
    state_writes.clear();
    state_reads.clear();
    param_reads.clear();
    key_space_reads.clear();
    pending_pick_write.reset();
    pending_pick_writes.clear();
    pending_hover_pick.reset();
    pending_hover_writes.clear();
    working_panel_selections = nlohmann::json::object();
    working_legacy_hovered = nullptr;
    working_key_spaces.clear();
    working_prior_implicit_hovers.clear();
    active_implicit_hover_runs.clear();
    cleared_selection_spaces.clear();
    cleared_hover_spaces.clear();
    cleared_all_selections = false;
    cleared_all_hovers = false;
    working_picks_global_version = 0;
    working_picks_next_seq = 0;
    pending_commands.clear();
    missing_sources.clear();
    empty_sources.clear();
    nan_sources.clear();
}

namespace {

void append_unique_bounded(std::vector<std::string>& dst, std::string value) {
    if (value.empty() || dst.size() >= 128)
        return;
    if (std::find(dst.begin(), dst.end(), value) == dst.end())
        dst.push_back(std::move(value));
}

}  // namespace

void UiVm::Impl::record_missing_source(std::string slot, std::string label) {
    for (const auto& source : active_input->bound_sources) {
        if (source.slot == slot && source.on_demand && source.state != caliper::SourceState::ready) {
            record_empty_source(std::move(slot));
            return;
        }
    }
    append_unique_bounded(missing_sources, label.empty() ? std::move(slot) : std::move(label));
}

void UiVm::Impl::record_empty_source(std::string label) {
    append_unique_bounded(empty_sources, std::move(label));
}

void UiVm::Impl::record_nan_source(std::string label) {
    append_unique_bounded(nan_sources, std::move(label));
}

std::string UiVm::Impl::resolve_key_space(std::string_view raw, std::string_view fallback) const {
    if (raw.empty())
        return std::string(fallback);
    if (active_input) {
        const std::string key(raw);
        if (const auto it = active_input->slot_to_source.find(key);
            it != active_input->slot_to_source.end() && !it->second.empty()) {
            return it->second;
        }
        UiRawSource tmp;
        if (resolve_ui_raw_source(*active_input, raw, &tmp) && !tmp.source_id.empty())
            return tmp.source_id;
    }
    return std::string(raw);
}

void UiVm::Impl::apply_local_pick_write(UiPickWrite w) {
    const auto before_version = working_picks_global_version;
    const auto record_changed_area = [&] {
        if (active_backend && before_version != working_picks_global_version) active_backend->area_link_write();
    };
    const std::string resolved_space = w.space.empty() ? std::string() : resolve_key_space(w.space, w.space);
    w.space = resolved_space;
    if (w.clear) {
        if (resolved_space.empty()) {
            bool any_cleared = false;
            for (auto& [sp, snap] : working_key_spaces) {
                (void)sp;
                if (snap.selection.has_value() || snap.mask) {
                    snap.selection.reset();
                    snap.selection_gpu = false;
                    snap.selection_seq = ++working_picks_next_seq;
                    ++snap.version;
                    any_cleared = true;
                }
            }
            if (working_panel_selections.is_object() && !working_panel_selections.empty()) {
                working_panel_selections = nlohmann::json::object();
                any_cleared = true;
            }
            cleared_all_selections = true;
            if (any_cleared)
                ++working_picks_global_version;
        } else {
            cleared_selection_spaces.insert(resolved_space);
            bool cleared = false;
            if (const auto it = working_key_spaces.find(resolved_space); it != working_key_spaces.end()) {
                if (it->second.selection.has_value() || it->second.mask) {
                    if (it->second.selection && it->second.selection->panel.has_value() && working_panel_selections.is_object())
                        working_panel_selections.erase(*it->second.selection->panel);
                    it->second.selection.reset();
                    it->second.selection_gpu = false;
                    it->second.selection_seq = ++working_picks_next_seq;
                    ++it->second.version;
                    ++working_picks_global_version;
                    cleared = true;
                }
            }
            if (working_panel_selections.is_object()) {
                std::vector<std::string> to_erase;
                for (const auto& [pid, val] : working_panel_selections.items()) {
                    if (!val.is_object())
                        continue;
                    const UiPickData lpk = ui_pick_data_from_json(val);
                    const std::string lsp = (lpk.space.has_value() && !lpk.space->empty())
                        ? resolve_key_space(*lpk.space, *lpk.space)
                        : std::string("default");
                    if (lsp == resolved_space || lpk.space == resolved_space)
                        to_erase.push_back(pid);
                }
                for (const std::string& pid : to_erase) {
                    working_panel_selections.erase(pid);
                    if (!cleared) {
                        ++working_picks_global_version;
                        cleared = true;
                    }
                }
            }
        }
    } else {
        const std::string eff_space = resolved_space.empty() ? std::string("default") : resolved_space;
        w.space = eff_space;
        cleared_selection_spaces.erase(eff_space);
        UiPickData pk = ui_pick_data_from_json(w.fields);
        pk.space = eff_space;
        if (active_input && !pk.panel.has_value())
            pk.panel = active_input->panel_id;
        normalize_ui_pick_data(pk, eff_space);
        if (pk.key.has_value() && pk.keys.empty())
            pk.keys.push_back(*pk.key);
        UiKeySpaceSnapshot& snap = working_key_spaces[eff_space];
        const bool changed = !snap.selection.has_value() || !same_pick_key_set(*snap.selection, pk) || snap.mask_selection_differs(pk);
        if (changed) {
            ++snap.version;
            ++working_picks_global_version;
            snap.selection_seq = ++working_picks_next_seq;
        }
        pk.version = snap.version;
        snap.selection = pk;
        snap.selection_gpu = w.gpu_origin;
        w.fields = ui_pick_data_to_json(pk);
        if (active_input && working_panel_selections.is_object())
            working_panel_selections[active_input->panel_id] = w.fields;
    }
    pending_pick_write = w;
    pending_pick_writes.push_back(std::move(w));
    record_changed_area();
}

void UiVm::Impl::apply_local_hover_write(UiHoverWrite w) {
    const auto before_version = working_picks_global_version;
    const auto record_changed_area = [&] {
        if (active_backend && before_version != working_picks_global_version) active_backend->area_link_write();
    };
    const std::string resolved_space = w.space.empty() ? std::string() : resolve_key_space(w.space, w.space);
    w.space = resolved_space;
    if (w.clear || !w.pick.has_value()) {
        w.clear = true;
        w.pick.reset();
        active_implicit_hover_runs.clear();
        if (resolved_space.empty()) {
            bool any_cleared = false;
            for (auto& [sp, snap] : working_key_spaces) {
                const bool had_prior = working_prior_implicit_hovers.erase(sp) > 0;
                if (snap.hovered.has_value() || had_prior ||
                    (w.explicit_write && snap.mask)) {
                    snap.hovered.reset();
                    snap.hover_seq = ++working_picks_next_seq;
                    if (w.explicit_write) snap.hover_gpu = false;
                    ++snap.version;
                    any_cleared = true;
                }
            }
            for (const auto& [sp, prior_pk] : working_prior_implicit_hovers) {
                (void)prior_pk;
                ++working_key_spaces[sp].version;
                any_cleared = true;
            }
            working_prior_implicit_hovers.clear();
            if (working_legacy_hovered.is_object()) {
                working_legacy_hovered = nullptr;
                any_cleared = true;
            }
            cleared_all_hovers = true;
            if (any_cleared)
                ++working_picks_global_version;
            pending_hover_pick.reset();
        } else {
            cleared_hover_spaces.insert(resolved_space);
            const bool had_prior = working_prior_implicit_hovers.erase(resolved_space) > 0;
            bool cleared = false;
            if (const auto it = working_key_spaces.find(resolved_space); it != working_key_spaces.end()) {
                if (it->second.hovered.has_value() || had_prior ||
                    (w.explicit_write && it->second.mask)) {
                    it->second.hovered.reset();
                    it->second.hover_seq = ++working_picks_next_seq;
                    if (w.explicit_write) it->second.hover_gpu = false;
                    ++it->second.version;
                    ++working_picks_global_version;
                    cleared = true;
                }
            } else if (had_prior) {
                ++working_key_spaces[resolved_space].version;
                ++working_picks_global_version;
                cleared = true;
            }
            if (working_legacy_hovered.is_object()) {
                const UiPickData lpk = ui_pick_data_from_json(working_legacy_hovered);
                const std::string lsp = (lpk.space.has_value() && !lpk.space->empty())
                    ? resolve_key_space(*lpk.space, *lpk.space)
                    : std::string("default");
                if (lsp == resolved_space || lpk.space == resolved_space) {
                    working_legacy_hovered = nullptr;
                    if (!cleared)
                        ++working_picks_global_version;
                }
            }
            if (pending_hover_pick.has_value()) {
                const std::string psp = pending_hover_pick->space.value_or("default");
                if (psp == resolved_space)
                    pending_hover_pick.reset();
            }
        }
        pending_hover_writes.push_back(std::move(w));
        record_changed_area();
        return;
    }

    const std::string eff_space = resolved_space.empty() ? std::string("default") : resolved_space;
    w.space = eff_space;
    UiPickData pk = *w.pick;
    pk.space = eff_space;
    if (active_input && !pk.panel.has_value())
        pk.panel = active_input->panel_id;
    normalize_ui_pick_data(pk, eff_space);
    cleared_hover_spaces.erase(eff_space);

    UiKeySpaceSnapshot& snap = working_key_spaces[eff_space];
    snap.hover_gpu = pk.gpu_origin;

    if (!w.explicit_write) {
        auto run_it = active_implicit_hover_runs.find(eff_space);
        if (run_it != active_implicit_hover_runs.end() && run_it->second.write_index < pending_hover_writes.size()) {
            ImplicitHoverRun& run = run_it->second;
            const bool differs_from_base =
                !run.base_hovered.has_value() || !same_pick_key_set(*run.base_hovered, pk);
            if (differs_from_base && !run.bumped) {
                snap.version = run.base_version + 1;
                ++working_picks_global_version;
                snap.hover_seq = ++working_picks_next_seq;
                run.bumped = true;
            } else if (!differs_from_base && run.bumped) {
                snap.version = run.base_version;
                if (working_picks_global_version > 0)
                    --working_picks_global_version;
                snap.hover_seq = run.base_hover_seq;
                run.bumped = false;
            }
            pk.version = snap.version;
            snap.hovered = pk;
            w.pick = pk;
            pending_hover_pick = pk;
            pending_hover_writes[run.write_index] = std::move(w);
            record_changed_area();
            return;
        }

        ImplicitHoverRun run;
        run.write_index = pending_hover_writes.size();
        run.base_version = snap.version;
        run.base_hover_seq = snap.hover_seq;
        if (snap.hovered.has_value()) {
            run.base_hovered = snap.hovered;
        } else if (const auto pit = working_prior_implicit_hovers.find(eff_space);
                   pit != working_prior_implicit_hovers.end()) {
            run.base_hovered = pit->second;
            working_prior_implicit_hovers.erase(pit);
        }
        const bool differs = !run.base_hovered.has_value() || !same_pick_key_set(*run.base_hovered, pk);
        if (differs) {
            ++snap.version;
            ++working_picks_global_version;
            snap.hover_seq = ++working_picks_next_seq;
            run.bumped = true;
        }
        pk.version = snap.version;
        snap.hovered = pk;
        w.pick = pk;
        pending_hover_pick = pk;
        pending_hover_writes.push_back(std::move(w));
        active_implicit_hover_runs[eff_space] = std::move(run);
        record_changed_area();
        return;
    }

    active_implicit_hover_runs.clear();
    std::optional<UiPickData> base_hovered = snap.hovered;
    if (!base_hovered.has_value()) {
        if (const auto pit = working_prior_implicit_hovers.find(eff_space);
            pit != working_prior_implicit_hovers.end()) {
            base_hovered = pit->second;
            working_prior_implicit_hovers.erase(pit);
        }
    }
    const bool changed = !base_hovered.has_value() || !same_pick_key_set(*base_hovered, pk) || snap.mask_hover_differs(pk);
    if (changed) {
        ++snap.version;
        ++working_picks_global_version;
        snap.hover_seq = ++working_picks_next_seq;
    }
    pk.version = snap.version;
    snap.hovered = pk;
    w.pick = pk;
    pending_hover_pick = pk;
    pending_hover_writes.push_back(std::move(w));
    record_changed_area();
}

void UiVm::Impl::ingest_mark_pick(const UiSourceMarkPick& mp, bool selectable) {
    if (mp.hover_pick.has_value()) {
        UiPickData hp = *mp.hover_pick;
        const std::string sp = resolve_key_space(hp.space.value_or(""), "default");
        hp.space = sp;
        if (active_input && !hp.panel.has_value())
            hp.panel = active_input->panel_id;
        normalize_ui_pick_data(hp, sp);
        apply_local_hover_write(UiHoverWrite{false, sp, std::move(hp), /*explicit_write=*/false});
    }
    if (mp.click_pick.has_value() && selectable) {
        UiPickData cp = *mp.click_pick;
        const std::string sp = resolve_key_space(cp.space.value_or(""), "default");
        cp.space = sp;
        if (active_input && !cp.panel.has_value())
            cp.panel = active_input->panel_id;
        normalize_ui_pick_data(cp, sp);
        if (cp.key.has_value() && cp.keys.empty())
            cp.keys.push_back(*cp.key);
        apply_local_pick_write(UiPickWrite{false, ui_pick_data_to_json(cp), sp, cp.gpu_origin});
    }
}

void UiVm::Impl::ingest_backend_mark_pick(bool selectable) {
    if (!active_backend)
        return;
    const UiSourceMarkPick mp = active_backend->consume_last_mark_pick();
    if (mp.hover_pick.has_value() || mp.click_pick.has_value())
        ingest_mark_pick(mp, selectable);
}

namespace {

// a * b, or the largest size_t when the product does not fit (a 32-bit size_t in wasm32).
std::size_t saturating_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        return std::numeric_limits<std::size_t>::max();
    return a * b;
}

std::size_t saturating_add(std::size_t a, std::size_t b) {
    return b > std::numeric_limits<std::size_t>::max() - a ? std::numeric_limits<std::size_t>::max() : a + b;
}

}  // namespace

void UiVm::Impl::require_frame(lua_State* state, bool reserve_text) {
    if (!active_backend || !active_input)
        luaL_error(state, "UI piece host API may only be called inside draw(ctx)");
    if (host_memory_exceeded)
        luaL_error(state, "UI piece frame exceeded its native memory limit");
    // Count what the previous host call allocated. C library functions such as table.sort can call
    // host functions with no Luau interrupt between them, thus the check runs here and not only there.
    if (host_check_pending) {
        host_check_pending = false;
        check_host_memory(state);
    }
    // Dear ImGui reserves one quad for each byte of a text before it draws, so a text argument
    // reserves its bytes before the call allocates them. ui.text reserves what it draws itself.
    if (const std::size_t quad = active_backend->quad_bytes(); reserve_text && quad > 0) {
        std::size_t text_bytes = 0;
        for (int i = 1, top = lua_gettop(state); i <= top; ++i)
            if (lua_type(state, i) == LUA_TSTRING)
                text_bytes += lua_objlen(state, i);
        if (text_bytes > 0)
            reserve_host_bytes(state, saturating_mul(text_bytes, quad));
    }
    // Luau runs the interrupt before the next call or loop step, which then counts what this call allocated.
    host_check_pending = true;
}

std::size_t UiVm::Impl::frame_native_bytes(bool exact) const {
    std::size_t bytes = state_bytes_used + recorded_path.size() * sizeof(RecordedPathCmd);
    if (active_backend)
        bytes += active_backend->frame_host_bytes(exact);
    return bytes;
}

void UiVm::Impl::check_host_memory(lua_State* state) {
    if (frame_native_bytes(false) <= limits.max_frame_host_bytes)
        return;
    host_memory_exceeded = true;
    luaL_error(state, "UI piece frame exceeded its native memory limit (%zu bytes)", limits.max_frame_host_bytes);
}

void UiVm::Impl::reserve_plot_markers(lua_State* state, UiPlotSpec& style, std::size_t count, bool scatter) {
    if (!active_backend || count == 0)
        return;
    // The copied coordinates, the line segments of a line plot, and the markers.
    std::size_t base = saturating_mul(count, 2 * sizeof(double));
    if (!scatter)
        base = saturating_add(base, saturating_mul(count, active_backend->quad_bytes()));
    const std::size_t full = saturating_add(base, saturating_mul(count, active_backend->marker_bytes(style, scatter)));
    // Plotting tools switch to a cheaper point for large scatters (Plotly's WebGL scatter, Matplotlib's
    // pixel marker): when the plot alone would pass the frame budget with its markers, each point draws
    // as one filled quad. The choice depends only on the plot's own point count and style, never on what
    // the frame drew before it, thus the same data always draws the same marks. With the default circle
    // (1,184 bytes for each scatter point) and the 128 MiB budget, the switch comes above 113,359 points.
    if (full > limits.max_frame_host_bytes) {
        style.compact_markers = true;
        reserve_host_bytes(state, saturating_add(base, saturating_mul(count, active_backend->marker_bytes(style, scatter))));
        return;
    }
    reserve_host_bytes(state, full);
}

void UiVm::Impl::reserve_heatmap_labels(lua_State* state, UiHeatmapOptions& opts, std::size_t cells) {
    if (!active_backend || opts.label_format.empty() || cells == 0)
        return;
    // ImPlot formats each cell label into a 32-byte buffer and draws one quad for each glyph
    // (RenderHeatmap in third_party/implot/implot_items.cpp), thus at most 31 quads for each cell.
    const std::size_t labels = saturating_mul(cells, saturating_mul(31, active_backend->quad_bytes()));
    const std::size_t total = saturating_add(saturating_mul(cells, active_backend->quad_bytes() + 2 * sizeof(double)), labels);
    // When the heatmap alone would pass the frame budget with its labels, it draws without them; cells
    // this small could not show a readable label. As for plot markers, the choice depends only on the
    // heatmap's own cell count, never on what the frame drew before it. consume_plot_points checked
    // the bytes of the cells before this call.
    if (total > limits.max_frame_host_bytes) {
        opts.label_format.clear();
        return;
    }
    reserve_host_bytes(state, total);
}

void UiVm::Impl::reserve_host_bytes(lua_State* state, std::size_t bytes) {
    const std::size_t used = frame_native_bytes(false);
    if (used <= limits.max_frame_host_bytes && bytes <= limits.max_frame_host_bytes - used)
        return;
    host_memory_exceeded = true;
    luaL_error(state, "UI piece frame would exceed its native memory limit (%zu bytes)", limits.max_frame_host_bytes);
}

void UiVm::Impl::require_outside_explicit_canvas(lua_State* state) {
    if (canvas_reserved && canvas_explicit_scope)
        luaL_error(state, "call canvas.finish() before calling ui.* or plot.*");
}

void UiVm::Impl::before_ui_or_plot_call(lua_State* state) {
    if (!canvas_reserved)
        return;
    if (canvas_explicit_scope)
        luaL_error(state, "call canvas.finish() before calling ui.* or plot.*");
    const UiGesturePointer ptr = active_backend->gesture_pointer();
    const std::string scope_key = active_surface_scope_key();
    const std::string prev_hit = active_backend->canvas_finish();
    if (!active_canvas_id.empty()) {
        staged_canvas_hits[active_canvas_id] = CachedCanvasHit{
            prev_hit, ptr.local_x, ptr.local_y, ptr.valid};
    }
    if (!scope_key.empty())
        gestures.end_scope(scope_key);
    canvas_reserved = false;
    canvas_explicit_scope = false;
    active_canvas_id.clear();
    active_canvas_cached_hit.clear();
    active_canvas_cached_hit_x = 0.0f;
    active_canvas_cached_hit_y = 0.0f;
    active_canvas_cached_hit_has_pos = false;
    active_coord_space = UiCoordSpace::Pixels;
    canvas_transform_depth = 0;
    reset_path_recording();
}

void UiVm::Impl::fail_guard(lua_State* state, const std::string& message) {
    limits_exceeded = true;
    limits_error_msg = message;
    luaL_error(state, "%s", limits_error_msg.c_str());
}

void UiVm::Impl::consume_guard(lua_State* state, std::size_t count, std::size_t limit,
                              std::size_t& used, const char* label) {
    if (limits_exceeded) luaL_error(state, "%s", limits_error_msg.c_str());
    used = count > std::numeric_limits<std::size_t>::max() - used
        ? std::numeric_limits<std::size_t>::max() : used + count;
    if (used > limit)
        fail_guard(state, std::string(label) + " exceeded maximum " + std::to_string(limit));
}

void UiVm::Impl::check_guard(
    lua_State* state, std::uint64_t used, std::uint64_t limit,
    std::uint64_t& peak, const char* label) {
    peak = std::max(peak, used);
    if (used <= limit)
        return;
    limits_exceeded = true;
    limits_error_msg = std::string(label) + " exceeded maximum " + std::to_string(limit);
    luaL_error(state, "%s", limits_error_msg.c_str());
}

void UiVm::Impl::source_image_dims(
    lua_State* state, const UiRawSource& raw, bool scalar_only,
    int* w, int* h, int* channels, bool* chw, const char* fn_name) {
    std::uint64_t side = 0;
    std::uint64_t texels = 0;
    std::string error;
    const bool valid = parse_ui_source_image_dims(
        raw, scalar_only, w, h, channels, chw, &error, &side, &texels);
    check_guard(state, side, limits.max_source_texture_side, source_texture_side_max_used, "source texture side");
    check_guard(state, source_texture_texels_max_used + texels, limits.max_source_texture_texels, source_texture_texels_max_used, "source texture texels");
    if (!valid)
        luaL_error(state, "%s: %s", fn_name, error.c_str());
}

void UiVm::Impl::consume_widget(lua_State* state) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    ++widgets_drawn;
}

void UiVm::Impl::consume_plot_points(lua_State* state, std::size_t count) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    // One quad for each segment or cell, and the x and y copies of a source plot.
    if (active_backend && count > 0)
        reserve_host_bytes(state, saturating_mul(count, active_backend->quad_bytes() + 2 * sizeof(double)));
    plot_points_drawn += count;
}

void UiVm::Impl::consume_canvas_primitives(lua_State* state, std::size_t count) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    canvas_primitives_drawn += count;
}

void UiVm::Impl::consume_heatmap_cells(lua_State* state, std::size_t count) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    heatmap_cells_drawn += count;
}

void UiVm::Impl::consume_image_pixels(lua_State* state, std::size_t count) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    // An RGBA8 texture for each pixel.
    if (count > 0)
        reserve_host_bytes(state, saturating_mul(count, sizeof(std::uint32_t)));
    image_pixels_drawn += count;
}

void UiVm::Impl::consume_scene_view(lua_State* state) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    if (scene_views_drawn >= limits.max_scene_views) {
        limits_exceeded = true;
        limits_error_msg =
            "UI piece exceeded per-frame scene view limit (" +
            std::to_string(limits.max_scene_views) + ").";
        luaL_error(state, "%s", limits_error_msg.c_str());
    }
    ++scene_views_drawn;
}

void UiVm::Impl::consume_scene_points(lua_State* state, std::size_t count) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    // Three float coordinates for each staged point or vertex.
    if (count > 0)
        reserve_host_bytes(state, saturating_mul(count, 3 * sizeof(float)));
    scene_points_drawn += count;
}

void UiVm::Impl::notify_scene_pre_render() {
    if (!active_backend)
        return;
    std::vector<UiCursorWrite> cws;
    if (t_active_cursor_frame && t_active_cursor_frame->owner == this &&
        t_active_cursor_frame->folded_write.has_value()) {
        cws.push_back(*t_active_cursor_frame->folded_write);
    }
    active_backend->scene_pre_render_ex(state_writes, pending_pick_writes, pending_hover_writes, cws);
    active_implicit_hover_runs.clear();
}

void UiVm::Impl::consume_command(lua_State* state) {
    if (limits_exceeded)
        luaL_error(state, "%s", limits_error_msg.c_str());
    if (commands_count >= limits.max_commands) {
        limits_exceeded = true;
        limits_error_msg =
            "UI piece exceeded maximum outbound commands per frame (" +
            std::to_string(limits.max_commands) + ")";
        luaL_error(state, "%s", limits_error_msg.c_str());
    }
    ++commands_count;
}

void UiVm::Impl::reclaim_if_pressured(lua_State* state, std::size_t upcoming_bytes) {
    if (!state || limits.max_memory_bytes == 0)
        return;

    const std::size_t max_b = limits.max_memory_bytes;
    const std::size_t cur_b = memory.current_bytes;
    const std::size_t last_live = memory.last_collected_live_bytes;

    const bool would_exceed =
        upcoming_bytes > 0 &&
        (upcoming_bytes > max_b || cur_b > max_b - upcoming_bytes) &&
        cur_b > last_live;
    const bool half_full_with_growth =
        cur_b >= max_b / 2 &&
        cur_b >= last_live &&
        (cur_b - last_live) >= max_b / 8;
    const bool large_upcoming =
        upcoming_bytes >= max_b / 16 &&
        cur_b > last_live &&
        (cur_b - last_live) > upcoming_bytes / 2;

    if (would_exceed || half_full_with_growth || large_upcoming) {
        const bool prev_exceeded = memory.exceeded;
        lua_gc(state, LUA_GCCOLLECT, 0);
        memory.exceeded = prev_exceeded;
        memory.last_collected_live_bytes = memory.current_bytes;
    }
}

void UiVm::Impl::guard_interrupt(lua_State* state, int gc) {
    if (gc >= 0)
        return;

    Impl* self = from_state(state);
    if (!self)
        return;

    // A protected Lua call can catch the error, even inside a comparator.
    // Keep raising it at subsequent safe points and check again at each exit.
    if (self->interrupted())
        luaL_error(state, "UI piece stopped.");
    if (self->active_backend && self->pick_mask_bytes_used +
        self->active_backend->key_mask_readback_bytes() - self->pick_mask_readback_start >
            self->limits.max_pick_mask_bytes)
        self->fail_guard(state, "Pick mask bytes exceeded the per-frame limit.");

    if (self->limits_exceeded)
        luaL_error(state, "%s", self->limits_error_msg.c_str());
    if (self->host_memory_exceeded)
        luaL_error(state, "UI piece frame exceeded its native memory limit");
    // Synchronous tools and controls have no opportunity to service Stop.
    constexpr std::uint64_t synchronous_limit = 16000000;
    bool synchronous = !self->stop;
#ifdef __EMSCRIPTEN__
    if (self->deadline_ms > 0) {
        synchronous = false;
        if (self->memory.exceeded) luaL_error(state, "UI piece exceeded its memory limit.");
    }
#endif
    if (synchronous && ++self->synchronous_steps > synchronous_limit)
        self->fail_guard(state, "Synchronous UI piece exceeded its step limit.");
    if (self->host_check_pending) {
        self->host_check_pending = false;
        self->check_host_memory(state);
    }
#ifdef __EMSCRIPTEN__
    if (self->deadline_ms > 0 && state == self->T && lua_isyieldable(state)) {
        // Luau retries the interrupted instruction. Let it execute even if
        // the page entered this animation frame after the deadline.
        if (self->resume_instruction)
            self->resume_instruction = false;
        else if (emscripten_get_now() >= self->deadline_ms)
            lua_break(state);
    }
#endif
}

UiDiagnostic UiVm::Impl::classify_runtime_error(int rc, lua_State* err_state) {
    UiDiagnostic d;
    std::string raw_msg;
    if (rc != LUA_OK && err_state && lua_gettop(err_state) > 0 && lua_isstring(err_state, -1)) {
        std::size_t slen = 0;
        const char* s = lua_tolstring(err_state, -1, &slen);
        raw_msg.assign(s, slen);
    }
    d.line = parse_luau_error_line(raw_msg);

    if (interrupted()) {
        d.code = caliper_codes::kProgramUiError;
        d.message = "UI piece stopped.";
    } else if (rc == LUA_ERRMEM || memory.exceeded || host_memory_exceeded) {
        d.code = caliper_codes::kProgramUiOverMemory;
        d.message = raw_msg.empty()
            ? ("UI piece exceeded memory limit (" + std::to_string(limits.max_memory_bytes) + " bytes).")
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

UiVm::UiVm() : impl_(std::make_unique<Impl>()) {}
UiVm::UiVm(std::atomic_bool& stop) : UiVm() { impl_->stop = &stop; }
UiVm::~UiVm() = default;

bool UiVm::load(std::string_view source, const UiFrameLimits& lim, std::string_view piece) {
    impl_->close();
    impl_->diagnostic = UiDiagnostic{};
    impl_->limits = lim;
    impl_->anim.set_max_channels(lim.max_anim_channels);
    impl_->loaded_source_bytes = source.size();
    impl_->memory.peak_bytes = impl_->memory.current_bytes;
    impl_->memory.max_bytes = lim.max_memory_bytes;
    impl_->memory.last_collected_live_bytes = 0;
    impl_->memory.exceeded = false;

#ifdef __EMSCRIPTEN__
    const UiCheckResult checked = check_and_compile_ui_piece(source, lim.max_source_bytes, piece);
    if (!checked.ok()) {
        impl_->diagnostic = checked.diagnostic;
        return false;
    }
#else
    const auto bytecode = ui_bytecode_cache.load(source, lim.max_source_bytes, piece, impl_->diagnostic);
    if (!bytecode) return false;
#endif

    if (impl_->interrupted()) {
        impl_->diagnostic = impl_->classify_runtime_error(LUA_OK, nullptr);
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

    const auto setup = [&](lua_CFunction fn, const char* name) {
#ifdef __EMSCRIPTEN__
        if (impl_->deadline_ms > 0) return lua_cpcall(impl_->L, fn, nullptr);
#endif
        lua_pushcfunction(impl_->L, fn, name);
        return lua_pcall(impl_->L, 0, 0, 0);
    };
    int rc = setup(&setup_vm_protected, "caliper_vm_setup");
    if (rc != LUA_OK || impl_->memory.exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->L);
        impl_->close();
        return false;
    }

    rc = setup(&create_sandboxed_thread_protected, "caliper_thread_setup");
    if (rc != LUA_OK || !impl_->T || impl_->memory.exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->L);
        impl_->close();
        return false;
    }

#ifdef __EMSCRIPTEN__
    if (impl_->deadline_ms > 0) {
        rc = lua_cpcall(impl_->T, &setup_slice_thread, nullptr);
        if (rc != LUA_OK || impl_->memory.exceeded) {
            impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->T);
            impl_->close();
            return false;
        }
    }
#endif
    const int load_rc = luau_load(
        impl_->T,
        kUiChunkName,
#ifdef __EMSCRIPTEN__
        checked.bytecode.data(),
        checked.bytecode.size(),
#else
        bytecode->data(),
        bytecode->size(),
#endif
        0);
    if (load_rc != 0) {
        impl_->diagnostic = impl_->classify_runtime_error(LUA_ERRRUN, impl_->T);
        impl_->close();
        return false;
    }

    impl_->limits_exceeded = false;
    impl_->limits_error_msg.clear();
    impl_->host_check_pending = false;
    impl_->host_memory_exceeded = false;
    impl_->state_bytes_used = 0;
    impl_->frame_start = caliper_ui::UiClock::now();
    impl_->synchronous_steps = 0;
#ifdef __EMSCRIPTEN__
    if (impl_->deadline_ms > 0) return resume_module();
#endif
    lua_callbacks(impl_->L)->interrupt = &Impl::guard_interrupt;

    rc = lua_pcall(impl_->T, 0, 1, 0);
    lua_callbacks(impl_->L)->interrupt = nullptr;

    if (impl_->interrupted() || rc != LUA_OK || impl_->memory.exceeded || impl_->limits_exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, impl_->T);
        impl_->close();
        return false;
    }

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

#ifdef __EMSCRIPTEN__
void UiVm::slice_until(double deadline_ms, double late_slice_ms) {
    impl_->deadline_ms = deadline_ms;
    impl_->late_slice_ms = late_slice_ms;
}

void UiVm::begin_browser_slice() {
    if (impl_->late_slice_ms <= 0) return;
    // Module load and draw share the same deadline, even if both start on this tick.
    const double now = emscripten_get_now();
    if (now >= impl_->deadline_ms) impl_->deadline_ms = now + impl_->late_slice_ms;
    impl_->late_slice_ms = 0;
}

bool UiVm::suspended() const {
    return impl_->T && lua_status(impl_->T) == LUA_BREAK;
}

bool UiVm::resume_module() {
    auto* thread = impl_->T; // The registry reference covers the module and every draw.
    impl_->resume_instruction = suspended();
    lua_callbacks(impl_->L)->interrupt = &Impl::guard_interrupt;
    begin_browser_slice();
    int rc = lua_resume(thread, nullptr, 0);
    lua_callbacks(impl_->L)->interrupt = nullptr;
    if (rc == LUA_BREAK) return false;
    if (rc == LUA_OK && !impl_->memory.exceeded && !impl_->limits_exceeded) {
        // Match the single result of the synchronous call, including no return.
        lua_settop(thread, 1);
        lua_getref(thread, impl_->export_ref);
        lua_insert(thread, 1);
        rc = lua_pcall(thread, 1, 0, 0);
    }
    if (rc != LUA_OK || impl_->memory.exceeded || impl_->limits_exceeded) {
        impl_->diagnostic = impl_->classify_runtime_error(rc, thread);
    } else if (impl_->draw_ref == LUA_NOREF) {
        impl_->diagnostic.code = caliper_codes::kProgramUiError;
        impl_->diagnostic.message =
            "UI piece must return a table with a draw(ctx) function or define a draw(ctx) function.";
    } else {
        impl_->ready = true;
        return true;
    }
    impl_->close();
    return false;
}
#endif

void UiVm::begin_frame(const UiFrameInput& input, UiBackend& backend) {
    impl_->pick_mask_readback_start = backend.key_mask_readback_bytes();
    impl_->limits_exceeded = false;
    impl_->limits_error_msg.clear();
    impl_->host_check_pending = false;
    impl_->host_memory_exceeded = false;
    impl_->state_bytes_used = 0;
    impl_->widgets_drawn = 0;
    impl_->plot_points_drawn = 0;
    impl_->canvas_primitives_drawn = 0;
    impl_->heatmap_cells_drawn = 0;
    impl_->image_pixels_drawn = 0;
    impl_->scene_views_drawn = 0;
    impl_->scene_points_drawn = 0;
    impl_->commands_count = 0;
    impl_->cmd_array_values_max_used = 0;
    impl_->cmd_buffer_bytes_used = 0;
    impl_->tensor_values_max_used = 0;
    impl_->table_rows_max_used = 0;
    impl_->resource_elements_max_used = 0;
    impl_->pick_mask_bytes_used = 0;
    impl_->area_depth_max_used = 0;
    impl_->source_texture_side_max_used = 0;
    impl_->source_texture_texels_max_used = 0;
    impl_->source_scene_points_max_used = 0;
    impl_->plot_open = false;
    impl_->scene_open = false;
    impl_->canvas_reserved = false;
    impl_->canvas_explicit_scope = false;
    impl_->active_canvas_id.clear();
    impl_->active_plot_hit_key.clear();
    impl_->active_scene_hit_key.clear();
    impl_->active_canvas_cached_hit.clear();
    impl_->active_canvas_cached_hit_x = 0.0f;
    impl_->active_canvas_cached_hit_y = 0.0f;
    impl_->active_canvas_cached_hit_has_pos = false;
    impl_->active_coord_space = UiCoordSpace::Pixels;
    impl_->canvas_transform_depth = 0;
    impl_->reset_path_recording();
    impl_->staged_canvas_hits.clear();
    // A cursor move or a failed pen draw retires the private drag. The
    // first input in the new scope can itself be another press.
    if (input.props.contains("stroke")) {
        const auto& pen = input.props.at("stroke");
        if (pen.contains("gesture") && pen.contains("square") &&
            pen.contains("epoch") && pen.at("epoch").is_number_integer()) {
            const auto epoch = pen.at("epoch").get<std::uint64_t>();
            if (impl_->pen_epoch != epoch) impl_->gestures.cancel_active_capture();
            impl_->pen_epoch = epoch;
        }
    }
    impl_->gestures.begin_frame();
    impl_->table_depth = 0;
    impl_->tab_bar_depth = 0;
    impl_->tab_item_depth = 0;
    impl_->disabled_depth = 0;
    impl_->area_depth = 0;
    impl_->state_writes.clear();
    impl_->state_reads.clear();
    impl_->param_reads.clear();
    impl_->key_space_reads.clear();
    impl_->pending_pick_write.reset();
    impl_->pending_pick_writes.clear();
    impl_->pending_hover_pick.reset();
    impl_->pending_hover_writes.clear();
    impl_->pending_commands.clear();
    impl_->pending_scan.reset();
    impl_->missing_sources.clear();
    impl_->empty_sources.clear();
    impl_->nan_sources.clear();
    impl_->working_states = input.states.is_object() ? input.states : nlohmann::json::object();
    impl_->working_panel_selections =
        input.selections.is_object() ? input.selections : nlohmann::json::object();
    impl_->working_legacy_hovered = input.hovered;
    impl_->working_key_spaces = input.key_spaces;
    impl_->working_prior_implicit_hovers = input.prior_implicit_hovers;
    impl_->active_implicit_hover_runs.clear();
    impl_->cleared_selection_spaces.clear();
    impl_->cleared_hover_spaces.clear();
    impl_->cleared_all_selections = false;
    impl_->cleared_all_hovers = false;
    impl_->working_picks_global_version = input.picks_global_version;
    impl_->working_picks_next_seq = input.picks_next_seq;
    impl_->active_input = &input;
    impl_->active_backend = &backend;
    impl_->anim.begin_frame(static_cast<double>(input.dt));
    backend.set_key_space_view(&impl_->working_key_spaces);
    impl_->frame_start = caliper_ui::UiClock::now();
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

#ifdef __EMSCRIPTEN__
    const bool resume = suspended();
    auto& cursor_frame = impl_->cursor;
    auto& audio_state = impl_->audio;
#else
    constexpr bool resume = false;
    CursorFrameState cursor_frame;
    ScopedUiAudioFrame::State audio_state;
#endif
    if (!resume && !backend.begin_key_mask_frame()) {
        out.error.code = caliper_codes::kProgramUiError;
        out.error.message = "Cannot preserve GPU masks for this frame.";
        return out;
    }
    struct MaskFrame {
        UiBackend& backend;
        bool commit = false;
        bool suspended = false;
        ~MaskFrame() { if (!suspended) backend.finish_key_mask_frame(commit); }
    } mask_frame{backend};

    const auto mask_bytes = [&] {
        return impl_->pick_mask_bytes_used + backend.key_mask_readback_bytes() - impl_->pick_mask_readback_start;
    };
    const auto check_mask_bytes = [&] {
        if (mask_bytes() <= impl_->limits.max_pick_mask_bytes) return;
        impl_->limits_exceeded = true;
        impl_->limits_error_msg = "Pick mask bytes exceeded the per-frame limit.";
    };

    if (!resume) {
        begin_frame(input, backend);
        audio_state = {impl_.get(), input.audio, {}};
        cursor_frame = {};
        cursor_frame.owner = impl_.get();
        cursor_frame.working_cursor = input.cursor;
        cursor_frame.area_cursor = fold_working_cursor(input.cursor);
        if (cursor_frame.working_cursor.steps.size() > impl_->limits.max_resource_elements) {
            const std::size_t drop = cursor_frame.working_cursor.steps.size() - impl_->limits.max_resource_elements;
            cursor_frame.working_cursor.steps.erase(
                cursor_frame.working_cursor.steps.begin(),
                cursor_frame.working_cursor.steps.begin() + static_cast<std::ptrdiff_t>(drop));
        }
    }
    CursorFrameState* const prev_cursor_frame = t_active_cursor_frame;
    t_active_cursor_frame = &cursor_frame;

    const int base_top = resume ? 0 : lua_gettop(impl_->T);

    struct FrameCleanup {
        Impl* impl;
        int top;
        CursorFrameState* prev_cursor;
        ~FrameCleanup() {
            t_active_cursor_frame = prev_cursor;
            if (impl->L)
                lua_callbacks(impl->L)->interrupt = nullptr;
            if (impl->T) {
#ifdef __EMSCRIPTEN__
                if (lua_status(impl->T) == LUA_BREAK) return;
                if (lua_status(impl->T) != LUA_OK) lua_resetthread(impl->T);
#endif
                lua_settop(impl->T, top);
            }
            if (impl->active_backend)
                impl->active_backend->set_key_space_view(nullptr);
            impl->active_input = nullptr;
            impl->active_backend = nullptr;
        }
    } cleanup{impl_.get(), base_top, prev_cursor_frame};

    ScopedUiAudioFrame audio_frame(audio_state);

    int rc = LUA_OK;
#ifdef __EMSCRIPTEN__
    if (impl_->deadline_ms > 0) {
        if (resume) {
            impl_->frame_start += UiClock::now() - impl_->paused_at;
        } else {
            lua_getref(impl_->T, impl_->prepare_ref);
            rc = lua_pcall(impl_->T, 0, 2, 0);
        }
        if (rc == LUA_OK && !impl_->memory.exceeded) {
            impl_->resume_instruction = resume;
            lua_callbacks(impl_->L)->interrupt = &Impl::guard_interrupt;
            begin_browser_slice();
            rc = lua_resume(impl_->T, nullptr, resume ? 0 : 1);
            lua_callbacks(impl_->L)->interrupt = nullptr;
            if (rc == LUA_BREAK) {
                impl_->paused_at = UiClock::now();
                mask_frame.suspended = true;
                return out;
            }
        }
    } else
#endif
    {
        impl_->synchronous_steps = 0;
        lua_callbacks(impl_->L)->interrupt = &Impl::guard_interrupt;
        lua_pushcfunction(impl_->T, &call_draw_protected, "caliper_draw_trampoline");
        rc = lua_pcall(impl_->T, 0, 0, 0);
        lua_callbacks(impl_->L)->interrupt = nullptr;
    }

    auto fill_guard_usage = [&](UiFrameResult& dst) {
        auto rec = [&](const char* key, std::uint64_t used, std::uint64_t limit) {
            const double ratio = limit > 0 ? static_cast<double>(used) / static_cast<double>(limit) : 0.0;
            dst.guard_usage[key] = UiGuardEntry{used, limit, ratio};
        };
        rec("memory_bytes", dst.peak_memory_bytes, impl_->limits.max_memory_bytes);
        rec("frame_host_bytes", dst.frame_host_bytes, impl_->limits.max_frame_host_bytes);
        rec("source_bytes", impl_->loaded_source_bytes, impl_->limits.max_source_bytes);
        rec("scene_views", dst.scene_views_drawn, impl_->limits.max_scene_views);
        rec("tensor_values", dst.tensor_values_max_used, impl_->limits.max_tensor_values);
        rec("table_rows", dst.table_rows_max_used, impl_->limits.max_table_rows);
        rec("resource_elements", dst.resource_elements_max_used, impl_->limits.max_resource_elements);
        rec("pick_mask_bytes", mask_bytes(), impl_->limits.max_pick_mask_bytes);
        rec("commands", impl_->commands_count, impl_->limits.max_commands);
        rec("cmd_array_values", dst.cmd_array_values_max_used, impl_->limits.max_cmd_array_values);
        rec("cmd_buffer_bytes", dst.cmd_buffer_bytes_used, impl_->limits.max_cmd_buffer_bytes);
        rec("anim_channels", impl_->anim.size(), impl_->limits.max_anim_channels);
        rec("area_depth", impl_->area_depth_max_used, impl_->limits.max_area_depth);
        rec("source_texture_side", impl_->source_texture_side_max_used, impl_->limits.max_source_texture_side);
        rec("source_texture_texels", impl_->source_texture_texels_max_used, impl_->limits.max_source_texture_texels);
        rec("source_scene_points", impl_->source_scene_points_max_used, impl_->limits.max_source_scene_points);
    };

    out.memory_bytes = impl_->memory.current_bytes;
    out.peak_memory_bytes = impl_->memory.peak_bytes;
    out.widgets_drawn = impl_->widgets_drawn;
    out.plot_points_drawn = impl_->plot_points_drawn;
    out.canvas_primitives_drawn = impl_->canvas_primitives_drawn;
    out.heatmap_cells_drawn = impl_->heatmap_cells_drawn;
    out.image_pixels_drawn = impl_->image_pixels_drawn;
    out.scene_views_drawn = impl_->scene_views_drawn;
    out.scene_points_drawn = impl_->scene_points_drawn;
    out.tensor_values_max_used = impl_->tensor_values_max_used;
    out.table_rows_max_used = impl_->table_rows_max_used;
    out.resource_elements_max_used = impl_->resource_elements_max_used;
    out.cmd_array_values_max_used = impl_->cmd_array_values_max_used;
    out.cmd_buffer_bytes_used = impl_->cmd_buffer_bytes_used;

    check_mask_bytes();
    out.frame_host_bytes = impl_->frame_native_bytes(/*exact=*/true);
    if (rc == LUA_OK && out.frame_host_bytes > impl_->limits.max_frame_host_bytes)
        impl_->host_memory_exceeded = true;
    if (impl_->interrupted() || rc != LUA_OK || impl_->memory.exceeded || impl_->limits_exceeded || impl_->host_memory_exceeded) {
        if (impl_->scene_open) {
            backend.scene_abort();
            impl_->scene_open = false;
        }
        if (impl_->plot_open) {
            backend.canvas_unwind();
            backend.plot_finish();
            impl_->plot_open = false;
        }
        if (impl_->canvas_reserved) {
            backend.canvas_unwind();
            impl_->canvas_reserved = false;
        }
        while (impl_->disabled_depth > 0) {
            backend.disabled_end();
            --impl_->disabled_depth;
        }
        impl_->plot_open = false;
        impl_->area_depth = 0;
        impl_->table_depth = 0;
        impl_->tab_bar_depth = 0;
        impl_->tab_item_depth = 0;
        impl_->canvas_explicit_scope = false;
        impl_->active_canvas_id.clear();
        impl_->active_plot_hit_key.clear();
        impl_->active_scene_hit_key.clear();
        impl_->active_canvas_cached_hit.clear();
        impl_->active_canvas_cached_hit_x = 0.0f;
        impl_->active_canvas_cached_hit_y = 0.0f;
        impl_->active_canvas_cached_hit_has_pos = false;
        impl_->active_coord_space = UiCoordSpace::Pixels;
        impl_->canvas_transform_depth = 0;
        impl_->reset_path_recording();
        impl_->staged_canvas_hits.clear();
        impl_->gestures.cancel_active_capture();
        impl_->gestures.end_frame();
        out.error = impl_->classify_runtime_error(rc, impl_->T);
        impl_->diagnostic = out.error;
        out.frame_ms = std::chrono::duration<double, std::milli>(
                           caliper_ui::UiClock::now() - impl_->frame_start)
                           .count();
        fill_guard_usage(out);
        out.missing_sources = std::move(impl_->missing_sources);
        out.empty_sources = std::move(impl_->empty_sources);
        out.nan_sources = std::move(impl_->nan_sources);
        return out;
    }

    lua_settop(impl_->T, base_top);
    {
        const bool prev_exceeded = impl_->memory.exceeded;
        lua_gc(impl_->T, LUA_GCSTEP, 8);
        impl_->memory.exceeded = prev_exceeded;
    }
    impl_->reclaim_if_pressured(impl_->T, 0);
    out.memory_bytes = impl_->memory.current_bytes;
    out.peak_memory_bytes = impl_->memory.peak_bytes;

    // Safely close any open immediate-mode scopes if the script returned cleanly without closing them.
    if (impl_->scene_open) {
        const UiGesturePointer ptr = backend.gesture_pointer();
        const std::string hit = backend.canvas_hit();
        if (!impl_->active_scene_hit_key.empty()) {
            impl_->staged_canvas_hits[impl_->active_scene_hit_key] = Impl::CachedCanvasHit{
                hit, ptr.local_x, ptr.local_y, ptr.valid};
            impl_->gestures.end_scope(impl_->active_scene_hit_key);
        }
        impl_->notify_scene_pre_render();
        const UiSceneInput sinp = backend.scene_finish();
        if (sinp.hover_pick.has_value() || sinp.pick.has_value())
            impl_->ingest_mark_pick(UiSourceMarkPick{sinp.hover_pick, sinp.pick}, true);
        impl_->scene_open = false;
        impl_->active_scene_hit_key.clear();
        impl_->active_canvas_cached_hit.clear();
        impl_->active_canvas_cached_hit_x = 0.0f;
        impl_->active_canvas_cached_hit_y = 0.0f;
        impl_->active_canvas_cached_hit_has_pos = false;
        impl_->active_coord_space = UiCoordSpace::Pixels;
        impl_->canvas_transform_depth = 0;
        impl_->reset_path_recording();
    }
    if (impl_->plot_open) {
        const UiGesturePointer ptr = backend.gesture_pointer();
        const std::string hit = backend.canvas_hit();
        if (!impl_->active_plot_hit_key.empty()) {
            impl_->staged_canvas_hits[impl_->active_plot_hit_key] = Impl::CachedCanvasHit{
                hit, ptr.local_x, ptr.local_y, ptr.valid};
            impl_->gestures.end_scope(impl_->active_plot_hit_key);
        }
        backend.plot_finish();
        impl_->plot_open = false;
        impl_->active_plot_hit_key.clear();
        impl_->active_canvas_cached_hit.clear();
        impl_->active_canvas_cached_hit_x = 0.0f;
        impl_->active_canvas_cached_hit_y = 0.0f;
        impl_->active_canvas_cached_hit_has_pos = false;
        impl_->active_coord_space = UiCoordSpace::Pixels;
        impl_->canvas_transform_depth = 0;
        impl_->reset_path_recording();
    }
    if (impl_->canvas_reserved) {
        const UiGesturePointer ptr = backend.gesture_pointer();
        const std::string scope_key = impl_->active_surface_scope_key();
        const std::string hit = backend.canvas_finish();
        if (!impl_->active_canvas_id.empty()) {
            impl_->staged_canvas_hits[impl_->active_canvas_id] = Impl::CachedCanvasHit{
                hit, ptr.local_x, ptr.local_y, ptr.valid};
        }
        if (!scope_key.empty())
            impl_->gestures.end_scope(scope_key);
        impl_->canvas_reserved = false;
        impl_->canvas_explicit_scope = false;
        impl_->active_canvas_id.clear();
        impl_->active_canvas_cached_hit.clear();
        impl_->active_canvas_cached_hit_x = 0.0f;
        impl_->active_canvas_cached_hit_y = 0.0f;
        impl_->active_canvas_cached_hit_has_pos = false;
        impl_->active_coord_space = UiCoordSpace::Pixels;
        impl_->canvas_transform_depth = 0;
        impl_->reset_path_recording();
    }
    impl_->last_canvas_hits.clear();
    for (auto& kv : impl_->staged_canvas_hits) {
        if (!kv.second.id.empty())
            impl_->last_canvas_hits.emplace(kv.first, std::move(kv.second));
    }
    impl_->staged_canvas_hits.clear();
    impl_->gestures.end_frame();
    while (impl_->tab_item_depth > 0) {
        backend.end_tab_item();
        --impl_->tab_item_depth;
    }
    while (impl_->tab_bar_depth > 0) {
        backend.end_tab_bar();
        --impl_->tab_bar_depth;
    }
    while (impl_->table_depth > 0) {
        backend.end_table();
        --impl_->table_depth;
    }
    while (impl_->disabled_depth > 0) {
        backend.disabled_end();
        --impl_->disabled_depth;
    }

    // Implicit scope closure can also read GPU masks.
    backend.set_key_space_view(nullptr);
    check_mask_bytes();
    if (impl_->limits_exceeded) {
        out.error = impl_->classify_runtime_error(LUA_OK, impl_->T);
        impl_->diagnostic = out.error;
        fill_guard_usage(out);
        return out;
    }
    out.state_writes = std::move(impl_->state_writes);
    out.state_reads = std::move(impl_->state_reads);
    out.param_reads = std::move(impl_->param_reads);
    out.key_space_reads = std::move(impl_->key_space_reads);
    out.pick_write = std::move(impl_->pending_pick_write);
    out.pick_writes = std::move(impl_->pending_pick_writes);
    out.hover_pick = std::move(impl_->pending_hover_pick);
    out.hover_writes = std::move(impl_->pending_hover_writes);
    out.cursor_writes.clear();
    if (cursor_frame.folded_write.has_value())
        out.cursor_writes.push_back(std::move(*cursor_frame.folded_write));
    out.audio_actions = audio_frame.take_actions();
    out.scan = std::move(impl_->pending_scan);
    out.commands = std::move(impl_->pending_commands);
    out.commands_queued = out.commands.size();
    out.cmd_array_values_max_used = impl_->cmd_array_values_max_used;
    out.cmd_buffer_bytes_used = impl_->cmd_buffer_bytes_used;
    out.frame_ms = std::chrono::duration<double, std::milli>(
                       caliper_ui::UiClock::now() - impl_->frame_start)
                       .count();
    out.anim_settled = impl_->anim.all_settled_current_frame();
    mask_frame.commit = true;
    out.slow_frame = (impl_->limits.quality_frame_ms > 0.0 && out.frame_ms > impl_->limits.quality_frame_ms);
    fill_guard_usage(out);
    out.missing_sources = std::move(impl_->missing_sources);
    out.empty_sources = std::move(impl_->empty_sources);
    out.nan_sources = std::move(impl_->nan_sources);
    return out;
}

UiPickKey UiPickKey::from_double(double v) {
    if (!std::isfinite(v))
        return UiPickKey{};
    if (std::floor(v) == v && std::fabs(v) <= kMaxSafeInt)
        return from_int(static_cast<std::int64_t>(v));
    UiPickKey k;
    k.kind = Kind::Number;
    k.num_value = v;
    return k;
}

UiPickKey UiPickKey::from_json(const nlohmann::json& j) {
    if (j.is_number_integer())
        return from_int(j.get<std::int64_t>());
    if (j.is_number_unsigned()) {
        const std::uint64_t u = j.get<std::uint64_t>();
        if (u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            return from_int(static_cast<std::int64_t>(u));
        return from_double(static_cast<double>(u));
    }
    if (j.is_number_float())
        return from_double(j.get<double>());
    if (j.is_string()) {
        const std::string& s = j.get_ref<const std::string&>();
        if (!s.empty())
            return from_string(s);
    }
    return UiPickKey{};
}

nlohmann::json UiPickKey::to_json() const {
    switch (kind) {
        case Kind::Int: return int_value;
        case Kind::Number: return num_value;
        case Kind::String: return str_value;
        case Kind::None:
        default:
            return nullptr;
    }
}

bool UiPickKey::operator==(const UiPickKey& o) const {
    if (kind != o.kind)
        return false;
    switch (kind) {
        case Kind::None: return true;
        case Kind::Int: return int_value == o.int_value;
        case Kind::Number: return num_value == o.num_value;
        case Kind::String: return str_value == o.str_value;
    }
    return false;
}

bool UiPickKey::operator<(const UiPickKey& o) const {
    if (kind != o.kind)
        return static_cast<int>(kind) < static_cast<int>(o.kind);
    switch (kind) {
        case Kind::None: return false;
        case Kind::Int: return int_value < o.int_value;
        case Kind::Number: return num_value < o.num_value;
        case Kind::String: return str_value < o.str_value;
    }
    return false;
}

bool UiKeySpaceSnapshot::is_key_hovered(const UiPickKey& k) const {
    if (mask && mask->version)
        if (auto value = k.as_int(); value && *value >= 0 && *value < caliper_pick::kMaskKeysMax)
            return mask->hovered == std::uint32_t(*value);
    if (k.empty() || !hovered.has_value())
        return false;
    if (hovered->key.has_value() && *hovered->key == k)
        return true;
    for (const UiPickKey& hk : hovered->keys) {
        if (hk == k)
            return true;
    }
    if (hovered->index.has_value() && k.is_int() && *hovered->index == k.int_value)
        return true;
    return false;
}

bool UiKeySpaceSnapshot::is_key_selected(const UiPickKey& k) const {
    if (mask && mask->version)
        if (auto value = k.as_int(); value && *value >= 0 && *value < caliper_pick::kMaskKeysMax)
            return mask->selected(std::uint32_t(*value));
    if (k.empty() || !selection.has_value())
        return false;
    if (selection->key.has_value() && *selection->key == k)
        return true;
    for (const UiPickKey& sk : selection->keys) {
        if (sk == k)
            return true;
    }
    if (selection->index.has_value() && k.is_int() && *selection->index == k.int_value)
        return true;
    return false;
}

bool UiKeySpaceSnapshot::mask_hover_differs(const UiPickData& pick) const {
    const auto value = pick.key ? pick.key->as_int() : pick.index;
    return mask && mask->version && value && *value >= 0 && *value < caliper_pick::kMaskKeysMax &&
           mask->hovered != std::uint32_t(*value);
}

bool UiKeySpaceSnapshot::mask_selection_differs(const UiPickData& pick) const {
    if (!mask || !mask->version) return false;
    std::vector<UiPickKey> keys = pick.keys;
    if (pick.key && std::find(keys.begin(), keys.end(), *pick.key) == keys.end()) keys.push_back(*pick.key);
    for (const auto& key : keys) {
        const auto value = key.as_int();
        if (!value || *value < 0 || *value >= caliper_pick::kMaskKeysMax) return false;
    }
    if (mask->count != keys.size()) return true;
    for (const auto& key : keys)
        if (!mask->selected(std::uint32_t(*key.as_int()))) return true;
    return false;
}

void normalize_ui_pick_data(UiPickData& pick, std::string_view fallback_space) {
    // Deduplicate keys preserving order.
    if (!pick.keys.empty()) {
        std::vector<UiPickKey> unique;
        unique.reserve(pick.keys.size());
        for (const UiPickKey& k : pick.keys) {
            if (k.empty())
                continue;
            if (std::find(unique.begin(), unique.end(), k) == unique.end())
                unique.push_back(k);
        }
        pick.keys = std::move(unique);
    }
    if (!pick.key.has_value() || pick.key->empty()) {
        if (!pick.keys.empty())
            pick.key = pick.keys.front();
        else if (pick.index.has_value())
            pick.key = UiPickKey::from_int(*pick.index);
        else if (pick.row.has_value())
            pick.key = UiPickKey::from_int(*pick.row);
        else if (pick.item.has_value())
            pick.key = UiPickKey::from_int(*pick.item);
    }
    if (pick.key.has_value() && pick.key->is_int() && !pick.index.has_value())
        pick.index = pick.key->int_value;
    if ((!pick.space.has_value() || pick.space->empty()) && !fallback_space.empty())
        pick.space = std::string(fallback_space);
}

nlohmann::json ui_pick_data_to_json(const UiPickData& pick) {
    nlohmann::json obj = nlohmann::json::object();
    if (pick.key.has_value() && !pick.key->empty())
        obj["key"] = pick.key->to_json();
    else if (pick.index.has_value())
        obj["key"] = *pick.index;
    if (!pick.keys.empty()) {
        nlohmann::json arr = nlohmann::json::array();
        for (const UiPickKey& k : pick.keys) {
            if (!k.empty())
                arr.push_back(k.to_json());
        }
        if (!arr.empty())
            obj["keys"] = std::move(arr);
    }
    if (pick.panel.has_value() && !pick.panel->empty())
        obj["panel"] = *pick.panel;
    obj["version"] = pick.version;
    if (pick.entity.has_value())
        obj["entity"] = *pick.entity;
    if (pick.space.has_value() && !pick.space->empty())
        obj["space"] = *pick.space;
    if (pick.index.has_value())
        obj["index"] = *pick.index;
    if (pick.row_id.has_value())
        obj["row_id"] = *pick.row_id;
    if (pick.row.has_value())
        obj["row"] = *pick.row;
    if (pick.column.has_value())
        obj["column"] = *pick.column;
    if (pick.x.has_value() && std::isfinite(*pick.x))
        obj["x"] = *pick.x;
    if (pick.y.has_value() && std::isfinite(*pick.y))
        obj["y"] = *pick.y;
    if (pick.z.has_value() && std::isfinite(*pick.z))
        obj["z"] = *pick.z;
    if (pick.value.has_value() && std::isfinite(*pick.value))
        obj["value"] = *pick.value;
    if (pick.step.has_value())
        obj["step"] = *pick.step;
    if (pick.annotation.has_value())
        obj["annotation"] = *pick.annotation;
    if (pick.program.has_value())
        obj["program"] = *pick.program;
    if (pick.item.has_value())
        obj["item"] = *pick.item;
    if (!pick.fields.empty()) {
        nlohmann::json f = nlohmann::json::object();
        for (const auto& kv : pick.fields) {
            if (std::isfinite(kv.second))
                f[kv.first] = kv.second;
        }
        if (!f.empty())
            obj["fields"] = std::move(f);
    }
    return obj;
}

bool is_ui_runaway_guard_code(std::string_view code) {
    return code == caliper_codes::kProgramUiOverMemory ||
           code == caliper_codes::kProgramUiOverLimits;
}

std::size_t UiVm::collect_garbage() {
    if (!impl_->L || !impl_->T)
        return impl_->memory.current_bytes;
    const bool prev_exceeded = impl_->memory.exceeded;
    impl_->memory.exceeded = false;
    lua_gc(impl_->T, LUA_GCCOLLECT, 0);
    impl_->memory.exceeded = prev_exceeded;
    impl_->memory.last_collected_live_bytes = impl_->memory.current_bytes;
    // Luau counts live allocations separately from reserved pages in budgeted_alloc.
    return static_cast<std::size_t>(lua_gc(impl_->T, LUA_GCCOUNT, 0)) * 1024u +
           static_cast<std::size_t>(lua_gc(impl_->T, LUA_GCCOUNTB, 0));
}

bool UiVm::collect_garbage_and_recover() {
    if (!impl_->ready || !impl_->L || !impl_->T || impl_->draw_ref == LUA_NOREF)
        return false;
    if (!impl_->diagnostic.ok() && !is_ui_runaway_guard_code(impl_->diagnostic.code))
        return false;
    impl_->memory.exceeded = false;
    lua_gc(impl_->T, LUA_GCCOLLECT, 0);
    impl_->memory.exceeded = false;
    impl_->memory.last_collected_live_bytes = impl_->memory.current_bytes;
    impl_->limits_exceeded = false;
    impl_->limits_error_msg.clear();
    impl_->host_check_pending = false;
    impl_->host_memory_exceeded = false;
    impl_->diagnostic = UiDiagnostic{};
    return true;
}

UiPickData ui_pick_data_from_json(const nlohmann::json& obj) {
    UiPickData out;
    if (!obj.is_object())
        return out;
    auto read_str = [&](const char* k, std::optional<std::string>& dst) {
        if (const auto it = obj.find(k); it != obj.end() && it->is_string())
            dst = it->get<std::string>();
    };
    auto read_i64 = [&](const char* k, std::optional<std::int64_t>& dst) {
        if (const auto it = obj.find(k); it != obj.end() && it->is_number()) {
            if (it->is_number_integer()) {
                dst = it->get<std::int64_t>();
            } else if (it->is_number_unsigned()) {
                const std::uint64_t u = it->get<std::uint64_t>();
                if (u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                    dst = static_cast<std::int64_t>(u);
            } else {
                const double d = it->get<double>();
                if (std::isfinite(d) && std::floor(d) == d && std::fabs(d) <= kMaxSafeInt)
                    dst = static_cast<std::int64_t>(d);
            }
        }
    };
    auto read_f64 = [&](const char* k, std::optional<double>& dst) {
        if (const auto it = obj.find(k); it != obj.end() && it->is_number()) {
            const double d = it->get<double>();
            if (std::isfinite(d))
                dst = d;
        }
    };

    if (const auto it = obj.find("key"); it != obj.end() && !it->is_null()) {
        UiPickKey pk = UiPickKey::from_json(*it);
        if (!pk.empty())
            out.key = std::move(pk);
    }
    if (const auto it = obj.find("keys"); it != obj.end() && it->is_array()) {
        for (const auto& el : *it) {
            UiPickKey pk = UiPickKey::from_json(el);
            if (!pk.empty())
                out.keys.push_back(std::move(pk));
        }
    }
    read_str("panel", out.panel);
    if (const auto it = obj.find("version"); it != obj.end() && it->is_number()) {
        if (it->is_number_unsigned()) {
            out.version = it->get<std::uint64_t>();
        } else if (it->is_number_integer()) {
            const std::int64_t v = it->get<std::int64_t>();
            if (v >= 0)
                out.version = static_cast<std::uint64_t>(v);
        } else {
            const double d = it->get<double>();
            if (std::isfinite(d) && d >= 0.0)
                out.version = static_cast<std::uint64_t>(d);
        }
    }
    read_str("entity", out.entity);
    read_str("space", out.space);
    read_i64("index", out.index);
    read_i64("row_id", out.row_id);
    read_i64("row", out.row);
    read_i64("column", out.column);
    read_f64("x", out.x);
    read_f64("y", out.y);
    read_f64("z", out.z);
    read_f64("value", out.value);
    read_i64("step", out.step);
    read_str("annotation", out.annotation);
    read_str("program", out.program);
    read_i64("item", out.item);
    if (const auto it = obj.find("fields"); it != obj.end() && it->is_object()) {
        for (const auto& [fk, fv] : it->items()) {
            if (fv.is_number()) {
                const double d = fv.get<double>();
                if (std::isfinite(d))
                    out.fields[fk] = d;
            }
        }
    }
    return out;
}

const UiDiagnostic& UiVm::diagnostic() const { return impl_->diagnostic; }
const UiFrameLimits& UiVm::limits() const { return impl_->limits; }
bool UiVm::ready() const { return impl_->ready && impl_->diagnostic.ok(); }
std::size_t UiVm::loaded_source_bytes() const { return impl_->loaded_source_bytes; }
std::size_t UiVm::current_memory_bytes() const { return impl_->memory.current_bytes; }
std::size_t UiVm::peak_memory_bytes() const { return impl_->memory.peak_bytes; }

std::string UiVm::last_canvas_hit(std::string_view canvas_id) const {
    const auto it = impl_->last_canvas_hits.find(std::string(canvas_id));
    if (it == impl_->last_canvas_hits.end())
        return {};
    return it->second.id;
}

bool UiVm::has_active_gesture_capture() const {
    return impl_->gestures.has_active_capture();
}

}  // namespace caliper_ui
