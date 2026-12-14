// The Luau global `wasm` and the module ABI of docs/development/ui-pieces.md "Compiled Modules".
// This file is shared by Caliper App and caliper-views.wasm; only compile_module() and the
// Instance behind it differ between the two hosts.

#include "ui_piece/ui_vm_wasm.h"

#include "caliper_codes.gen.h"
#include "ui_piece/ui_clock.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm_internal.h"

#include "lua.h"
#include "lualib.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace caliper_ui {

struct UiWasmModules::Entry {
    std::string name;
    std::shared_ptr<wasm::Module> module;
    wasm::ModuleInfo info;
    std::uint32_t min_pages = 0;
    std::uint32_t max_pages = 0;
    std::unique_ptr<wasm::Instance> instance;
    bool failed = false;
    std::string failure;
    int handle_ref = LUA_NOREF;
};

UiWasmModules::UiWasmModules() : entries_(std::make_unique<std::vector<Entry>>()) {}
UiWasmModules::~UiWasmModules() = default;

void UiWasmModules::set_files(std::vector<UiModuleFile> files) { files_ = std::move(files); }

std::uint64_t UiWasmModules::memory_budget() { return limits::kMemoryBytesMax; }

std::uint64_t UiWasmModules::memory_bytes() const {
    std::uint64_t sum = 0;
    for (const Entry& e : *entries_) {
        if (e.instance) sum += e.instance->memory_size();
    }
    return sum;
}

void UiWasmModules::cancel() {
    cancel_.store(true);
#if CALIPER_HAVE_WASM_MODULES
    wasm::notify_cancel();
#endif
}

bool UiWasmModules::prepare(UiDiagnostic& diagnostic) {
    entries_->clear();
    cancel_.store(false);
    if (files_.empty()) return true;
    const auto refuse = [&](std::string code, std::string message) {
        entries_->clear();
        diagnostic.code = std::move(code);
        diagnostic.message = std::move(message);
        return false;
    };
#if !CALIPER_HAVE_WASM_MODULES
    return refuse(caliper_codes::kProgramUiModulesUnavailable,
                  "This piece uses compiled modules, and this build of Caliper has no module support.");
#else
    const std::uint64_t share_pages = memory_budget() / files_.size() / wasm::kPageBytes;
    for (const UiModuleFile& file : files_) {
        std::string error;
        std::shared_ptr<wasm::Module> module = wasm::compile_module(file.bytes, error);
        if (!module) {
            return refuse(caliper_codes::kProgramUiModuleRefused,
                          "The module " + file.name + " is not valid WebAssembly: " + error);
        }
        wasm::ReadResult read = wasm::read_module(file.bytes);
        if (!read.ok) {
            return refuse(caliper_codes::kProgramUiModuleRefused, "The module " + file.name + " cannot run. " + read.error);
        }
        std::uint64_t max_pages = share_pages;
        if (read.info.memory_max_pages) max_pages = std::min<std::uint64_t>(max_pages, *read.info.memory_max_pages);
        if (read.info.memory_min_pages > max_pages) {
            return refuse(caliper_codes::kProgramUiModuleRefused,
                          "The module " + file.name + " needs " +
                              std::to_string(std::uint64_t{read.info.memory_min_pages} * wasm::kPageBytes) +
                              " bytes of memory at the start, more than its share of " +
                              std::to_string(max_pages * wasm::kPageBytes) +
                              " bytes. All modules of a piece share " + std::to_string(memory_budget()) +
                              " bytes.");
        }
        Entry entry;
        entry.name = file.name;
        entry.module = std::move(module);
        entry.min_pages = read.info.memory_min_pages;
        entry.max_pages = static_cast<std::uint32_t>(max_pages);
        entry.info = std::move(read.info);
        entries_->push_back(std::move(entry));
    }
    return true;
#endif
}

#if CALIPER_HAVE_WASM_MODULES
namespace {

constexpr const char* kHandleMeta = "caliper.wasm.module";
using Entry = UiWasmModules::Entry;

// The guard of a guest call: the rest of the frame's runaway budget, and the VM's cancel flag.
wasm::CallGuard guard_for(UiVm::Impl* impl) {
    wasm::CallGuard guard;
    guard.cancel = &impl->wasm.cancelled();
    const double budget_ms = impl->limits.max_frame_ms;
    if (budget_ms > 0.0 && std::isfinite(budget_ms)) {
        const auto elapsed = UiClock::now() - impl->frame_start;
        const auto script = elapsed > impl->host_gpu_duration ? elapsed - impl->host_gpu_duration
                                                              : std::chrono::steady_clock::duration::zero();
        const auto budget = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double, std::milli>(budget_ms));
        const auto left = budget > script ? budget - script : std::chrono::steady_clock::duration::zero();
        guard.deadline = std::chrono::steady_clock::now() + left;
    }
    return guard;
}

bool past(const wasm::CallGuard& guard) {
    return guard.deadline && std::chrono::steady_clock::now() >= *guard.deadline;
}

// Marks the instance as failed and raises the error that the frame reports. A call past the
// frame deadline reports the existing runaway error, so the loop protection of the frame applies.
[[noreturn]] void fail(lua_State* L, UiVm::Impl* impl, Entry& e, std::string_view what, const std::string& error,
                       const wasm::CallGuard& guard) {
    e.failed = true;
    if (impl->wasm.cancelled().load()) {
        e.failure = "The piece was stopped during " + std::string(what) + " of the module " + e.name + ".";
    } else if (past(guard)) {
        impl->time_exceeded = true;
        char budget[32];
        std::snprintf(budget, sizeof budget, "%.2f", impl->limits.max_frame_ms);
        e.failure = "UI piece exceeded per-frame time budget (" + std::string(budget) + " ms) in " +
                    std::string(what) + " of the module " + e.name + ".";
    } else {
        e.failure = "The module " + e.name + " trapped in " + std::string(what) + ": " + error + ".";
    }
    lua_pushlstring(L, e.failure.data(), e.failure.size());
    lua_error(L);
    std::abort();  // lua_error does not return
}

Entry& entry_of(lua_State* L, UiVm::Impl* impl, int idx) {
    const auto* index = static_cast<const std::uint32_t*>(luaL_checkudata(L, idx, kHandleMeta));
    return impl->wasm.entries().at(*index);
}

bool is_scalar(wasm::ValType t) {
    return t == wasm::ValType::I32 || t == wasm::ValType::F32 || t == wasm::ValType::F64;
}

bool to_i32(double v, std::int32_t& out) {
    if (!(v >= -2147483648.0 && v <= 4294967295.0) || v != std::floor(v)) return false;
    out = static_cast<std::int32_t>(static_cast<std::uint32_t>(static_cast<std::int64_t>(v)));
    return true;
}

// A guest call with the frame's guard. A late success counts as a breach too, because Caliper Web
// cannot interrupt a call, and both hosts must report the same result.
void guest_call(lua_State* L, UiVm::Impl* impl, Entry& e, std::string_view fn, const std::vector<wasm::Value>& args,
                std::vector<wasm::Value>& results, const wasm::CallGuard& guard) {
    std::string error;
    if (impl->wasm.cancelled().load()) fail(L, impl, e, "the call to " + std::string(fn), error, guard);
    if (!e.instance->call(fn, args, results, guard, error) || past(guard) || impl->wasm.cancelled().load()) {
        fail(L, impl, e, "the call to " + std::string(fn), error, guard);
    }
}

int l_wasm_open(lua_State* L) {
    UiVm::Impl* impl = UiVm::Impl::from_state(L);
    const char* name = luaL_checkstring(L, 1);
    auto& entries = impl->wasm.entries();
    std::uint32_t index = 0;
    while (index < entries.size() && entries[index].name != name) ++index;
    if (index == entries.size()) luaL_error(L, "wasm.open: this piece declares no module named %s", name);
    Entry& e = entries[index];
    if (e.failed) luaL_error(L, "%s", e.failure.c_str());
    if (e.handle_ref != LUA_NOREF) {
        lua_getref(L, e.handle_ref);
        return 1;
    }
    const wasm::CallGuard guard = guard_for(impl);
    std::string error;
    if (impl->wasm.cancelled().load()) fail(L, impl, e, "the start", error, guard);
    e.instance = e.module->instantiate(e.min_pages, e.max_pages, guard, error);
    if (!e.instance || past(guard) || impl->wasm.cancelled().load()) fail(L, impl, e, "the start", error, guard);
    auto* handle = static_cast<std::uint32_t*>(lua_newuserdata(L, sizeof(std::uint32_t)));
    *handle = index;
    luaL_getmetatable(L, kHandleMeta);
    lua_setmetatable(L, -2);
    e.handle_ref = lua_ref(L, -1);
    return 1;
}

struct BufferArg {
    void* data = nullptr;
    std::size_t len = 0;
    std::uint32_t ptr = 0;
    std::size_t param = 0;  // index of the pointer parameter
};

int l_wasm_call(lua_State* L) {
    UiVm::Impl* impl = UiVm::Impl::from_state(L);
    Entry& e = entry_of(L, impl, 1);
    const char* fn = luaL_checkstring(L, 2);
    if (e.failed) luaL_error(L, "%s", e.failure.c_str());
    const auto sig_it = e.info.functions.find(std::string_view(fn));
    if (sig_it == e.info.functions.end()) {
        luaL_error(L, "the module %s has no function export named %s", e.name.c_str(), fn);
    }
    const wasm::FuncSig& sig = sig_it->second;
    for (const auto* list : {&sig.params, &sig.results}) {
        for (wasm::ValType t : *list) {
            if (!is_scalar(t)) {
                luaL_error(L, "%s.%s uses a type that Luau cannot pass; exports take and return i32, f32 and f64",
                           e.name.c_str(), fn);
            }
        }
    }

    // Luau arguments to parameters: a number fills one, a buffer fills two (pointer, length).
    const int top = lua_gettop(L);
    std::vector<wasm::Value> args;
    std::vector<BufferArg> buffers;
    for (int i = 3; i <= top; ++i) {
        const std::size_t p = args.size();
        if (lua_isbuffer(L, i)) {
            if (p + 1 >= sig.params.size() || sig.params[p] != wasm::ValType::I32 ||
                sig.params[p + 1] != wasm::ValType::I32) {
                luaL_error(L, "%s.%s: argument %d is a buffer, which needs two i32 parameters (pointer, length)",
                           e.name.c_str(), fn, i - 2);
            }
            BufferArg b;
            b.data = lua_tobuffer(L, i, &b.len);
            b.param = p;
            if (b.len > 0x7FFFFFFFu) luaL_error(L, "%s.%s: argument %d is larger than 2 GiB", e.name.c_str(), fn, i - 2);
            buffers.push_back(b);
            args.resize(p + 2);
            args[p].type = args[p + 1].type = wasm::ValType::I32;
            args[p + 1].i32 = static_cast<std::int32_t>(b.len);
        } else if (lua_type(L, i) == LUA_TNUMBER) {
            const double v = lua_tonumber(L, i);
            wasm::Value value;
            value.type = p < sig.params.size() ? sig.params[p] : wasm::ValType::F64;  // extra: reported below
            if (value.type == wasm::ValType::I32 && !to_i32(v, value.i32)) {
                luaL_error(L, "%s.%s: argument %d must be a whole number in the 32-bit range", e.name.c_str(), fn, i - 2);
            }
            value.f32 = static_cast<float>(v);
            value.f64 = v;
            args.push_back(value);
        } else {
            luaL_error(L, "%s.%s: argument %d must be a number or a buffer", e.name.c_str(), fn, i - 2);
        }
    }
    if (args.size() != sig.params.size()) {
        luaL_error(L, "%s.%s takes %d values and the call gives %d; a buffer gives two, its pointer and its length",
                   e.name.c_str(), fn, static_cast<int>(sig.params.size()), static_cast<int>(args.size()));
    }

    const wasm::CallGuard guard = guard_for(impl);
    std::vector<wasm::Value> one(1);
    std::vector<wasm::Value> none;

    // All allocations first, then all copies in. Guest pointers are untrusted: check each range
    // against the current memory size with 64-bit arithmetic.
    for (BufferArg& b : buffers) {
        if (b.len == 0) continue;
        wasm::Value size;
        size.i32 = static_cast<std::int32_t>(b.len);
        one[0].type = wasm::ValType::I32;
        guest_call(L, impl, e, wasm::kAllocExport, {size}, one, guard);
        b.ptr = static_cast<std::uint32_t>(one[0].i32);
    }
    const auto in_range = [&](const BufferArg& b) {
        return b.len == 0 || (b.ptr != 0 && std::uint64_t{b.ptr} + b.len <= e.instance->memory_size());
    };
    for (BufferArg& b : buffers) {
        if (!in_range(b)) {
            fail(L, impl, e, "caliper_alloc", "it returned no block of " + std::to_string(b.len) + " bytes", guard);
        }
    }
    for (BufferArg& b : buffers) {
        e.instance->write(b.ptr, b.data, b.len);
        args[b.param].i32 = static_cast<std::int32_t>(b.ptr);
    }

    std::vector<wasm::Value> results(sig.results.size());
    for (std::size_t i = 0; i < results.size(); ++i) results[i].type = sig.results[i];
    guest_call(L, impl, e, fn, args, results, guard);

    // Copy back after the call, then free. The guest can have grown its memory, so the size is
    // read again; the browser's ArrayBuffer is re-read inside read() for the same reason.
    for (BufferArg& b : buffers) {
        if (!in_range(b)) fail(L, impl, e, std::string("the call to ") + fn, "a buffer left the guest memory", guard);
        e.instance->read(b.ptr, b.data, b.len);
    }
    for (BufferArg& b : buffers) {
        if (b.len == 0) continue;
        wasm::Value ptr;
        wasm::Value size;
        ptr.i32 = static_cast<std::int32_t>(b.ptr);
        size.i32 = static_cast<std::int32_t>(b.len);
        guest_call(L, impl, e, wasm::kFreeExport, {ptr, size}, none, guard);
    }

    luaL_checkstack(L, static_cast<int>(results.size()), "too many results of a module call");
    for (const wasm::Value& r : results) {
        switch (r.type) {
            case wasm::ValType::F32: lua_pushnumber(L, r.f32); break;
            case wasm::ValType::F64: lua_pushnumber(L, r.f64); break;
            default: lua_pushnumber(L, r.i32); break;
        }
    }
    return static_cast<int>(results.size());
}

}  // namespace

void register_wasm_module(lua_State* L) {
    luaL_newmetatable(L, kHandleMeta);
    lua_newtable(L);
    lua_pushcfunction(L, &l_wasm_call, "call");
    lua_setfield(L, -2, "call");
    lua_setreadonly(L, -1, 1);
    lua_setfield(L, -2, "__index");
    lua_pushstring(L, "WasmModule");
    lua_setfield(L, -2, "__type");
    lua_pushstring(L, "locked");
    lua_setfield(L, -2, "__metatable");
    lua_setreadonly(L, -1, 1);
    lua_pop(L, 1);

    lua_newtable(L);
    lua_pushcfunction(L, &l_wasm_open, "open");
    lua_setfield(L, -2, "open");
    lua_setreadonly(L, -1, 1);
    lua_setglobal(L, "wasm");
}
#else
void register_wasm_module(lua_State*) {}
#endif

}  // namespace caliper_ui
