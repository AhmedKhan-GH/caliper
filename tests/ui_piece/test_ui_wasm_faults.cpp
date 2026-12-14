// Coexistence of wasmtime's trap handling with the crash guard (src/host/crash_guard.cpp).
// Wasmtime uses Mach exception ports on macOS and signal handlers elsewhere; the crash guard
// installs process-wide signal handlers on its first use. Each order of installation runs in its
// own process through CTest (tests/CMakeLists.txt sets CALIPER_TEST_WASM_FAULT_ORDER); inside the
// combined caliper_ui_tests run the order is unknown, and only the checks that hold in both orders
// run.

#include "caliper_codes.gen.h"
#include "crash_guard.h"
#include "ui_piece/ui_vm.h"

#include <doctest/doctest.h>

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

#if CALIPER_HAVE_WASM_MODULES

namespace {

std::string fixture(const std::string& name) {
    std::ifstream in(std::string(CALIPER_TEST_SOURCE_ROOT) + "/tests/ui_piece/wasm/" + name, std::ios::binary);
    REQUIRE(in.good());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

class NullBackend : public caliper_ui::UiBackend {
public:
    void text(std::string_view, bool, bool) override {}
    bool button(std::string_view, float, float) override { return false; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
    void plot_finish() override {}
};

// Runs a piece whose module reads far outside its memory and returns the frame result.
caliper_ui::UiFrameResult guest_fault() {
    caliper_ui::UiVm vm;
    vm.set_modules({caliper_ui::UiModuleFile{"basic", fixture("basic.wasm")}});
    REQUIRE(vm.load("local m = wasm.open(\"basic\")\nreturn { draw = function(ctx: UiContext): () m:call(\"oob\") end }\n"));
    NullBackend backend;
    caliper_ui::UiFrameInput input;
    return vm.frame(input, backend);
}

void check_guest_trap(const caliper_ui::UiFrameResult& res) {
    CHECK_FALSE(res.ok());
    CHECK_MESSAGE(res.error.message.find("out-of-bounds memory access") != std::string::npos, res.error.message);
}

bool host_fault_contained() {
    const caliper_host::GuardResult r = caliper_host::guarded_call([] {
        volatile int* p = nullptr;
        *p = 1;
    });
    return !r.ok && r.kind == caliper_host::FaultKind::Signal;
}

bool thread_sanitizer() {
#if defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    return true;
#endif
#endif
    return false;
}

std::string order() {
    const char* v = std::getenv("CALIPER_TEST_WASM_FAULT_ORDER");
    return v ? v : "";
}

}  // namespace

TEST_CASE("ui_wasm_faults: a guest trap and a guarded host fault coexist") {
    if (order() == "guard_first") {
        // Install the crash guard before the first engine exists.
        CHECK(caliper_host::guarded_call([] {}).ok);
    }
    check_guest_trap(guest_fault());
    // TSan changes how deliberate host faults arrive (tests/test_crash_guard.cpp).
    if (!thread_sanitizer()) CHECK(host_fault_contained());
    check_guest_trap(guest_fault());

    if (order() == "guard_first") {
        // Wasmtime's handler is first in the chain, so a guest trap inside a guarded region still
        // becomes a trap. UI pieces never run inside guarded_call; this checks that it would hold.
        caliper_ui::UiFrameResult res;
        const caliper_host::GuardResult r = caliper_host::guarded_call([&] { res = guest_fault(); });
        CHECK(r.ok);
        check_guest_trap(res);
    }
}

#endif
