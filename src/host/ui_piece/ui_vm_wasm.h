#pragma once

// The compiled modules of one UI piece VM and the Luau global `wasm` that reaches them
// (docs/development/ui-pieces.md "Compiled Modules"). The VM owns one UiWasmModules. Builds
// without module support (CALIPER_HAVE_WASM_MODULES unset) keep the type, refuse a piece that
// declares modules, and register no `wasm` global.

#include "ui_piece/ui_wasm_module.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct lua_State;

namespace caliper_ui {

struct UiDiagnostic;

class UiWasmModules {
public:
    UiWasmModules();
    ~UiWasmModules();
    UiWasmModules(const UiWasmModules&) = delete;
    UiWasmModules& operator=(const UiWasmModules&) = delete;

    // The module files of the next load.
    void set_files(std::vector<UiModuleFile> files);
    bool has_files() const { return !files_.empty(); }

    // Compiles and checks the module files and drops the instances of an earlier load. Returns
    // false with a refusal diagnostic when a module cannot run.
    bool prepare(UiDiagnostic& diagnostic);

    // Stops a guest call in flight and every later call of this load. Thread-safe.
    void cancel();

    // Sum of the current guest memory sizes, and the budget all modules of a piece share.
    std::uint64_t memory_bytes() const;
    static std::uint64_t memory_budget();

    struct Entry;
    std::vector<Entry>& entries() { return *entries_; }
    const std::atomic<bool>& cancelled() const { return cancel_; }

private:
    std::vector<UiModuleFile> files_;
    std::unique_ptr<std::vector<Entry>> entries_;
    std::atomic<bool> cancel_{false};
};

// Registers the global `wasm` in a new VM state, before luaL_sandbox. Does nothing in builds
// without module support.
void register_wasm_module(lua_State* state);

// Luau type definitions of `wasm`, loaded beside kUiPieceDefinitions in every build; the global
// itself exists only in builds with module support.
inline constexpr std::string_view kUiWasmDefinitions = R"luau(
export type WasmArg = number | buffer

export type WasmModule = {
    call: (self: WasmModule, export: string, ...WasmArg) -> ...number,
}

declare wasm: {
    open: (name: string) -> WasmModule,
}
)luau";

}  // namespace caliper_ui
