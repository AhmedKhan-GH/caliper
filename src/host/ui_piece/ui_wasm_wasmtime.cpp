// Caliper App's engine for compiled modules: wasmtime through its C API (DESIGN in
// docs/development/ui-pieces.md "Compiled Modules"). One engine serves the process. Each instance
// has its own store, with a store limiter and an epoch deadline of one tick. One watchdog thread
// increments the engine epoch only when a call in flight passes its deadline or is cancelled, as
// the wasmtime CLI does for `-W timeout`; each store's deadline callback then decides for its own
// call, so the cancellation of one piece never stops another.

#include "ui_piece/ui_wasm_module.h"

#include <wasmtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

namespace caliper_ui::wasm {
namespace {

using Clock = std::chrono::steady_clock;

// What the watchdog and a store's deadline callback share for one call in flight.
struct CallState {
    CallGuard guard;
    bool fired = false;  // the watchdog has incremented the epoch for this call; under Engine::mu_
    bool due() const {
        if (guard.cancel && guard.cancel->load(std::memory_order_relaxed)) return true;
        return guard.deadline && Clock::now() >= *guard.deadline;
    }
};

std::string error_text(wasmtime_error_t* err) {
    wasm_name_t msg;
    wasmtime_error_message(err, &msg);
    std::string out(msg.data, msg.size);
    wasm_byte_vec_delete(&msg);
    wasmtime_error_delete(err);
    return out;
}

std::string trap_text(wasm_trap_t* trap) {
    wasmtime_trap_code_t code = 0;
    std::string out;
    if (wasmtime_trap_code(trap, &code)) {
        switch (code) {
            case WASMTIME_TRAP_CODE_STACK_OVERFLOW: out = "call stack exhausted"; break;
            case WASMTIME_TRAP_CODE_MEMORY_OUT_OF_BOUNDS: out = "out-of-bounds memory access"; break;
            case WASMTIME_TRAP_CODE_TABLE_OUT_OF_BOUNDS: out = "out-of-bounds table access"; break;
            case WASMTIME_TRAP_CODE_INDIRECT_CALL_TO_NULL: out = "indirect call to a null entry"; break;
            case WASMTIME_TRAP_CODE_BAD_SIGNATURE: out = "indirect call signature mismatch"; break;
            case WASMTIME_TRAP_CODE_INTEGER_OVERFLOW: out = "integer overflow"; break;
            case WASMTIME_TRAP_CODE_INTEGER_DIVISION_BY_ZERO: out = "integer divide by zero"; break;
            case WASMTIME_TRAP_CODE_BAD_CONVERSION_TO_INTEGER: out = "invalid conversion to integer"; break;
            case WASMTIME_TRAP_CODE_UNREACHABLE_CODE_REACHED: out = "unreachable instruction"; break;
            default: break;
        }
    }
    if (out.empty()) {
        wasm_message_t msg;
        wasm_trap_message(trap, &msg);
        out.assign(msg.data, msg.size > 0 && msg.data[msg.size - 1] == '\0' ? msg.size - 1 : msg.size);
        wasm_byte_vec_delete(&msg);
    }
    wasm_trap_delete(trap);
    return out;
}

class Engine {
public:
    static Engine& get() {
        // Lives for the whole process, like the watchdog thread that refers to it.
        static Engine* engine = new Engine();
        return *engine;
    }

    wasm_engine_t* raw() const { return engine_; }

    void begin(CallState* call) {
        std::lock_guard<std::mutex> lock(mu_);
        call->fired = false;
        calls_.insert(call);
        // A deadline sets the watchdog's next wake; a cancel that came before the call is due at once.
        if (call->guard.deadline || call->due()) cv_.notify_one();
    }

    void end(CallState* call) {
        std::lock_guard<std::mutex> lock(mu_);
        calls_.erase(call);
    }

    void poke() {
        std::lock_guard<std::mutex> lock(mu_);
        cv_.notify_one();
    }

    std::shared_ptr<Module> cached(std::string_view bytes) {
        std::lock_guard<std::mutex> lock(cache_mu_);
        const auto it = cache_.find(std::string(bytes));
        return it == cache_.end() ? nullptr : it->second.lock();
    }

    void remember(std::string_view bytes, const std::shared_ptr<Module>& module) {
        std::lock_guard<std::mutex> lock(cache_mu_);
        for (auto it = cache_.begin(); it != cache_.end();) {
            it = it->second.expired() ? cache_.erase(it) : std::next(it);
        }
        cache_[std::string(bytes)] = module;
    }

private:
    Engine() {
        wasm_config_t* config = wasm_config_new();
        wasmtime_config_epoch_interruption_set(config, true);
        wasmtime_config_cranelift_opt_level_set(config, WASMTIME_OPT_LEVEL_SPEED);
        // The features that browsers ship by default, and no more, so that a module that runs in
        // Caliper App also runs in Caliper Web.
        wasmtime_config_wasm_bulk_memory_set(config, true);
        wasmtime_config_wasm_multi_value_set(config, true);
        wasmtime_config_wasm_reference_types_set(config, true);
        wasmtime_config_wasm_simd_set(config, true);
        wasmtime_config_wasm_relaxed_simd_set(config, false);
        wasmtime_config_wasm_threads_set(config, false);
        wasmtime_config_shared_memory_set(config, false);
        wasmtime_config_wasm_multi_memory_set(config, false);
        wasmtime_config_wasm_memory64_set(config, false);
        wasmtime_config_wasm_tail_call_set(config, false);
        wasmtime_config_wasm_function_references_set(config, false);
        wasmtime_config_wasm_gc_set(config, false);
        wasmtime_config_wasm_exceptions_set(config, false);
        wasmtime_config_wasm_wide_arithmetic_set(config, false);
        wasmtime_config_wasm_custom_page_sizes_set(config, false);
        wasmtime_config_wasm_stack_switching_set(config, false);
        wasmtime_config_wasm_component_model_set(config, false);
#if defined(__linux__)
        // On Linux wasmtime turns guest faults into traps with signal handlers, and a handler that
        // another component installs later (the crash guard, a test framework, a sanitizer) sees a
        // guest fault first and does not pass it on. The Spark gate showed this. Thus Linux uses
        // explicit bounds checks and trap calls. macOS keeps Mach exception ports, which see a
        // fault before any signal handler (tests/ui_piece/test_ui_wasm_faults.cpp).
        wasmtime_config_signals_based_traps_set(config, false);
#endif
        engine_ = wasm_engine_new_with_config(config);
        watchdog_ = std::thread([this] { watch(); });
        watchdog_.detach();
    }

    // Sleeps until the earliest deadline of a call in flight, or until a cancel request, then
    // increments the epoch once for every call that is due.
    void watch() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            // A fired call needs no second increment: its store traps at its next epoch check.
            std::optional<Clock::time_point> next;
            bool due = false;
            for (CallState* call : calls_) {
                if (call->fired) continue;
                if (call->due()) {
                    call->fired = true;
                    due = true;
                } else if (call->guard.deadline && (!next || *call->guard.deadline < *next)) {
                    next = call->guard.deadline;
                }
            }
            if (due) {
                wasmtime_engine_increment_epoch(engine_);
                continue;
            }
            if (next) {
                cv_.wait_until(lock, *next);
            } else {
                cv_.wait(lock);
            }
        }
    }

    wasm_engine_t* engine_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::set<CallState*> calls_;
    std::thread watchdog_;
    std::mutex cache_mu_;
    std::unordered_map<std::string, std::weak_ptr<Module>> cache_;
};

wasmtime_error_t* on_deadline(wasmtime_context_t*, void* env, std::uint64_t* delta,
                              wasmtime_update_deadline_kind_t* kind) {
    const auto* call = static_cast<const CallState*>(env);
    if (call->due()) return wasmtime_error_new("interrupted");
    *delta = 1;
    *kind = WASMTIME_UPDATE_DEADLINE_CONTINUE;
    return nullptr;
}

class WtInstance final : public Instance {
public:
    explicit WtInstance(wasmtime_store_t* store) : store_(store), ctx_(wasmtime_store_context(store)) {
        wasmtime_store_epoch_deadline_callback(store_, &on_deadline, &state_, nullptr);
    }
    ~WtInstance() override { wasmtime_store_delete(store_); }

    bool start(wasmtime_module_t* module, std::uint32_t min_pages, std::uint32_t max_pages,
               const CallGuard& guard, std::string& error) {
        const wasm_limits_t limits{min_pages, max_pages};
        wasm_memorytype_t* type = wasm_memorytype_new(&limits);
        wasmtime_error_t* err = wasmtime_memory_new(ctx_, type, &memory_);
        wasm_memorytype_delete(type);
        if (err) {
            error = error_text(err);
            return false;
        }
        wasmtime_extern_t import;
        import.kind = WASMTIME_EXTERN_MEMORY;
        import.of.memory = memory_;
        wasm_trap_t* trap = nullptr;
        enter(guard);
        err = wasmtime_instance_new(ctx_, module, &import, 1, &instance_, &trap);
        leave();
        return finish(err, trap, error);
    }

    bool call(std::string_view name, const std::vector<Value>& args, std::vector<Value>& results,
              const CallGuard& guard, std::string& error) override {
        wasmtime_func_t func;
        if (!lookup(name, func)) {
            error = "no function export named " + std::string(name);
            return false;
        }
        std::vector<wasmtime_val_t> in(args.size());
        for (std::size_t i = 0; i < args.size(); ++i) in[i] = to_val(args[i]);
        std::vector<wasmtime_val_t> out(results.size());
        wasm_trap_t* trap = nullptr;
        enter(guard);
        wasmtime_error_t* err =
            wasmtime_func_call(ctx_, &func, in.data(), in.size(), out.data(), out.size(), &trap);
        leave();
        if (!finish(err, trap, error)) return false;
        for (std::size_t i = 0; i < results.size(); ++i) results[i] = from_val(out[i]);
        return true;
    }

    std::uint64_t memory_size() override { return wasmtime_memory_data_size(ctx_, &memory_); }

    void write(std::uint32_t ptr, const void* src, std::size_t len) override {
        if (len > 0) std::memcpy(wasmtime_memory_data(ctx_, &memory_) + ptr, src, len);
    }

    void read(std::uint32_t ptr, void* dst, std::size_t len) override {
        if (len > 0) std::memcpy(dst, wasmtime_memory_data(ctx_, &memory_) + ptr, len);
    }

private:
    void enter(const CallGuard& guard) {
        state_.guard = guard;
        wasmtime_context_set_epoch_deadline(ctx_, 1);
        Engine::get().begin(&state_);
    }

    void leave() { Engine::get().end(&state_); }

    static bool finish(wasmtime_error_t* err, wasm_trap_t* trap, std::string& error) {
        if (err) {
            error = error_text(err);
            if (trap) wasm_trap_delete(trap);
            return false;
        }
        if (trap) {
            error = trap_text(trap);
            return false;
        }
        return true;
    }

    bool lookup(std::string_view name, wasmtime_func_t& func) {
        const std::string key(name);
        if (const auto it = funcs_.find(key); it != funcs_.end()) {
            func = it->second;
            return true;
        }
        wasmtime_extern_t item;
        if (!wasmtime_instance_export_get(ctx_, &instance_, key.data(), key.size(), &item)) return false;
        if (item.kind != WASMTIME_EXTERN_FUNC) {
            wasmtime_extern_delete(&item);
            return false;
        }
        func = item.of.func;
        funcs_.emplace(key, func);
        return true;
    }

    static wasmtime_val_t to_val(const Value& v) {
        wasmtime_val_t out;
        switch (v.type) {
            case ValType::F32: out.kind = WASMTIME_F32; out.of.f32 = v.f32; break;
            case ValType::F64: out.kind = WASMTIME_F64; out.of.f64 = v.f64; break;
            default: out.kind = WASMTIME_I32; out.of.i32 = v.i32; break;
        }
        return out;
    }

    static Value from_val(const wasmtime_val_t& v) {
        Value out;
        switch (v.kind) {
            case WASMTIME_F32: out.type = ValType::F32; out.f32 = v.of.f32; break;
            case WASMTIME_F64: out.type = ValType::F64; out.f64 = v.of.f64; break;
            default: out.type = ValType::I32; out.i32 = v.of.i32; break;
        }
        return out;
    }

    wasmtime_store_t* store_;
    wasmtime_context_t* ctx_;
    wasmtime_memory_t memory_{};
    wasmtime_instance_t instance_{};
    CallState state_;
    std::unordered_map<std::string, wasmtime_func_t> funcs_;
};

class WtModule final : public Module {
public:
    explicit WtModule(wasmtime_module_t* module) : module_(module) {}
    ~WtModule() override { wasmtime_module_delete(module_); }

    std::unique_ptr<Instance> instantiate(std::uint32_t min_pages, std::uint32_t max_pages,
                                          const CallGuard& guard, std::string& error) override {
        wasmtime_store_t* store = wasmtime_store_new(Engine::get().raw(), nullptr, nullptr);
        // One memory of at most max_pages and one instance. Tables get the WebAssembly JS API's
        // implementation limits, which browsers enforce, so both hosts refuse the same growth:
        // 10,000,000 elements per table and 100,000 tables.
        wasmtime_store_limiter(store, static_cast<std::int64_t>(max_pages) * kPageBytes, 10'000'000, 1, 100'000, 1);
        auto instance = std::make_unique<WtInstance>(store);
        if (!instance->start(module_, min_pages, max_pages, guard, error)) return nullptr;
        return instance;
    }

private:
    wasmtime_module_t* module_;
};

}  // namespace

std::shared_ptr<Module> compile_module(std::string_view bytes, std::string& error) {
    Engine& engine = Engine::get();
    if (auto hit = engine.cached(bytes)) return hit;
    const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
    if (wasmtime_error_t* err = wasmtime_module_validate(engine.raw(), data, bytes.size())) {
        error = error_text(err);
        return nullptr;
    }
    wasmtime_module_t* raw = nullptr;
    if (wasmtime_error_t* err = wasmtime_module_new(engine.raw(), data, bytes.size(), &raw)) {
        error = error_text(err);
        return nullptr;
    }
    auto module = std::make_shared<WtModule>(raw);
    engine.remember(bytes, module);
    return module;
}

void notify_cancel() { Engine::get().poke(); }

}  // namespace caliper_ui::wasm
