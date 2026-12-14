#pragma once

// Compiled WebAssembly modules of a UI piece (M20, docs/development/ui-pieces.md "Compiled
// Modules"). This header is shared by Caliper App (wasmtime, ui_wasm_wasmtime.cpp) and
// caliper-views.wasm (the page's own WebAssembly, web/wasm/src/web_wasm_modules.cpp). The Luau
// binding (ui_vm_wasm.cpp) talks only to the interfaces below, so both hosts apply one ABI.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_ui {

// One module file of a piece, as declared by [[modules]] in piece.toml.
struct UiModuleFile {
    std::string name;   // Luau name
    std::string bytes;  // raw .wasm bytes
};

namespace wasm {

inline constexpr std::uint32_t kPageBytes = 65536;
inline constexpr std::string_view kAllocExport = "caliper_alloc";
inline constexpr std::string_view kFreeExport = "caliper_free";

enum class ValType : std::uint8_t { I32, I64, F32, F64, V128, FuncRef, ExternRef };

struct FuncSig {
    std::vector<ValType> params;
    std::vector<ValType> results;
};

// What the ABI needs to know about a module that its engine already validated.
struct ModuleInfo {
    std::uint32_t memory_min_pages = 0;
    std::optional<std::uint32_t> memory_max_pages;
    std::map<std::string, FuncSig, std::less<>> functions;  // function exports only
};

struct ReadResult {
    bool ok = false;
    std::string error;  // refusal text when !ok
    ModuleInfo info;
};

// Reads the type, import, function, memory, export and start sections of a valid module and
// applies ABI version 1: the only import is a 32-bit, unshared memory `env.memory`, the module
// defines no memory, and it exports caliper_alloc (i32) -> i32 and caliper_free (i32, i32). A start
// function is allowed; it runs at instantiation under the call guard. Every read is bounds-checked, so malformed input is refused, never
// read past its end.
ReadResult read_module(std::string_view bytes);

// A value passed to or returned from a guest function.
struct Value {
    ValType type = ValType::I32;
    std::int32_t i32 = 0;
    float f32 = 0.0f;
    double f64 = 0.0;
};

// How long a guest call may run, and how another thread stops it.
struct CallGuard {
    std::optional<std::chrono::steady_clock::time_point> deadline;
    const std::atomic<bool>* cancel = nullptr;
};

// One instance of a module, owned by one Luau VM. Not thread-safe: the VM's thread calls it.
class Instance {
public:
    virtual ~Instance() = default;
    // Calls a function export. On a trap, deadline or cancellation it returns false and sets
    // `error`; the caller then treats the instance as failed.
    virtual bool call(std::string_view name, const std::vector<Value>& args,
                      std::vector<Value>& results, const CallGuard& guard, std::string& error) = 0;
    // Current size of the guest memory in bytes. Read again after every call.
    virtual std::uint64_t memory_size() = 0;
    // Copies between host and guest memory. The caller checks the range against memory_size().
    virtual void write(std::uint32_t ptr, const void* src, std::size_t len) = 0;
    virtual void read(std::uint32_t ptr, void* dst, std::size_t len) = 0;
};

// One compiled module. Shared by every VM that loads the same bytes.
class Module {
public:
    virtual ~Module() = default;
    // Instantiates with a host-created memory of `min_pages` to `max_pages` pages.
    // Instantiation runs under `guard`, because data and element segments run then.
    virtual std::unique_ptr<Instance> instantiate(std::uint32_t min_pages, std::uint32_t max_pages,
                                                  const CallGuard& guard, std::string& error) = 0;
};

// Validates and compiles module bytes with the host's engine. Returns nullptr and sets `error`
// when the engine refuses the bytes. Implemented once per host.
std::shared_ptr<Module> compile_module(std::string_view bytes, std::string& error);

// Wakes the host's watchdog after a CallGuard::cancel flag was set, so a call in flight stops.
// Thread-safe. Caliper Web cannot interrupt a call on the page's main thread, so there it does
// nothing.
void notify_cancel();

}  // namespace wasm
}  // namespace caliper_ui
