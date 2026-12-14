// Compiled WebAssembly modules of UI pieces (docs/development/ui-pieces.md "Compiled Modules"):
// the module ABI, the Luau global `wasm`, the refusals, the memory cap, the frame deadline and
// cancellation. The fixtures in tests/ui_piece/wasm are committed .wasm files with their .wat
// source. web/wasm builds this same file into caliper-ui-wasm-tests, which runs it under Node with
// the page's engine backend (web/wasm/src/web_wasm_modules.cpp), so both hosts pass one test.

#include "caliper_codes.gen.h"
#include "ui_piece/ui_vm.h"
#include "ui_piece/ui_wasm_module.h"

#include <doctest/doctest.h>

#include <chrono>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <thread>

namespace {

std::string fixture(const std::string& name) {
    std::ifstream in(std::string(CALIPER_TEST_SOURCE_ROOT) + "/tests/ui_piece/wasm/" + name, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "missing fixture " << name);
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

// A piece whose draw runs `body` with `m` bound to the module "basic".
std::string piece(const std::string& body) {
    return "--!strict\nlocal m = wasm.open(\"basic\")\nreturn {\n    draw = function(ctx: UiContext): ()\n" + body +
           "\n    end,\n}\n";
}

caliper_ui::UiFrameResult run(caliper_ui::UiVm& vm, const std::string& body, caliper_ui::UiFrameLimits lim = {},
                              const std::string& module = "basic.wasm") {
    vm.set_modules({caliper_ui::UiModuleFile{"basic", fixture(module)}});
    REQUIRE_MESSAGE(vm.load(piece(body), lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
    NullBackend backend;
    caliper_ui::UiFrameInput input;
    return vm.frame(input, backend);
}

}  // namespace

#if CALIPER_HAVE_WASM_MODULES

TEST_CASE("ui_wasm: calls pass numbers and in-out buffers and keep state between frames") {
    caliper_ui::UiVm vm;
    const caliper_ui::UiFrameResult res = run(vm, R"luau(
        assert(m:call("add", 2, 40) == 42)
        assert(m:call("add", 4294967295, 1) == 0)
        assert(m:call("half", 3) == 1.5)
        local a, b = m:call("pair")
        assert(a == 7 and b == 2.5)
        assert(wasm.open("basic") == m)
        local buf = buffer.create(12)
        buffer.writef32(buf, 0, 1.5)
        buffer.writef32(buf, 4, -2)
        buffer.writef32(buf, 8, 4)
        m:call("scale", buf, 2)
        assert(buffer.readf32(buf, 0) == 3 and buffer.readf32(buf, 4) == -4 and buffer.readf32(buf, 8) == 8)
        m:call("count"))luau");
    CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    NullBackend backend;
    caliper_ui::UiFrameInput input;
    CHECK(vm.frame(input, backend).ok());  // count is now 2; the instance lives across frames
    CHECK(vm.frame(input, backend).ok());
    REQUIRE(vm.frame(input, backend).guard_usage.count("module_memory_bytes") == 1);
    CHECK(vm.frame(input, backend).guard_usage.at("module_memory_bytes").used == 65536);
}

TEST_CASE("ui_wasm: an argument error leaves the instance usable") {
    caliper_ui::UiVm vm;
    const caliper_ui::UiFrameResult res = run(vm, R"luau(
        local any: any = m
        assert(not pcall(function() any:call("add", 1) end))
        assert(not pcall(function() any:call("add", "x", 2) end))
        assert(m:call("add", 1, 2) == 3))luau");
    CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
}

TEST_CASE("ui_wasm: argument errors name the export") {
    const struct {
        const char* call;
        const char* expect;
    } cases[] = {
        {R"(m:call("add", 1))", "basic.add takes 2 values and the call gives 1"},
        {R"(m:call("add", 1.5, 2))", "must be a whole number in the 32-bit range"},
        {R"(m:call("add", 5000000000, 2))", "must be a whole number in the 32-bit range"},
        {R"(any:call("add", "x", 2))", "must be a number or a buffer"},
        {R"(m:call("nope"))", "has no function export named nope"},
        {R"(m:call("wide", 1))", "uses a type that Luau cannot pass"},
        {R"(m:call("add", buffer.create(4), 1))", "basic.add takes 2 values and the call gives 3"},
        {R"(m:call("half", buffer.create(4)))", "argument 1 is a buffer, which needs two i32 parameters"},
        {R"(wasm.open("other"))", "declares no module named other"},
    };
    for (const auto& c : cases) {
        CAPTURE(c.call);
        caliper_ui::UiVm vm;
        // `any` skips the static check, so the runtime check is reached.
        const caliper_ui::UiFrameResult res = run(vm, std::string("local any: any = m\n") + c.call);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiError);
        CHECK_MESSAGE(res.error.message.find(c.expect) != std::string::npos, res.error.message);
    }
}

TEST_CASE("ui_wasm: modules that break the ABI are refused at load") {
    const struct {
        const char* file;
        const char* expect;
    } cases[] = {
        {"import_func.wasm", "imports env.log"},
        {"own_memory.wasm", "defines its own memory"},
        {"no_alloc.wasm", "does not export caliper_alloc"},
        {"big_memory.wasm", "more than its share"},
    };
    for (const auto& c : cases) {
        CAPTURE(c.file);
        caliper_ui::UiVm vm;
        vm.set_modules({caliper_ui::UiModuleFile{"basic", fixture(c.file)}});
        CHECK_FALSE(vm.load(piece("")));
        CHECK(vm.diagnostic().code == caliper_codes::kProgramUiModuleRefused);
        CHECK_MESSAGE(vm.diagnostic().message.find(c.expect) != std::string::npos, vm.diagnostic().message);
    }
    caliper_ui::UiVm vm;
    vm.set_modules({caliper_ui::UiModuleFile{"basic", "not wasm"}});
    CHECK_FALSE(vm.load(piece("")));
    CHECK(vm.diagnostic().code == caliper_codes::kProgramUiModuleRefused);
    CHECK(vm.diagnostic().message.find("is not valid WebAssembly") != std::string::npos);
}

TEST_CASE("ui_wasm: the reader refuses truncated input and oversized LEB128 values") {
    const std::string good = fixture("basic.wasm");
    REQUIRE(caliper_ui::wasm::read_module(good).ok);
    // Section boundaries of the fixture: a prefix that ends on one is a shorter well-formed module,
    // which the engine validates before the reader runs. Every other prefix must be refused. Each
    // prefix sits in a buffer of its exact size, so a sanitizer build sees any read past the end.
    std::set<std::size_t> boundaries{8};
    for (std::size_t at = 8; at < good.size();) {
        std::size_t p = at + 1, size = 0;
        for (int shift = 0; p < good.size(); shift += 7) {
            const auto b = static_cast<unsigned char>(good[p++]);
            size |= std::size_t{b & 0x7Fu} << shift;
            if ((b & 0x80u) == 0) break;
        }
        at = p + size;
        boundaries.insert(at);
    }
    for (std::size_t n = 0; n < good.size(); ++n) {
        CAPTURE(n);
        const std::unique_ptr<char[]> exact(new char[n == 0 ? 1 : n]);
        std::copy(good.data(), good.data() + n, exact.get());
        const bool ok = caliper_ui::wasm::read_module(std::string_view(exact.get(), n)).ok;
        if (boundaries.count(n) == 0) CHECK_FALSE(ok);
    }
    // A type section whose size is a six-byte LEB128 value.
    const std::string header("\0asm\x01\0\0\0", 8);
    CHECK_FALSE(caliper_ui::wasm::read_module(header + std::string("\x01\x80\x80\x80\x80\x80\x00", 7)).ok);
    // A five-byte LEB128 value with bits above 32.
    CHECK_FALSE(caliper_ui::wasm::read_module(header + std::string("\x01\xFF\xFF\xFF\xFF\x7F", 6)).ok);
}

TEST_CASE("ui_wasm: a trap fails the instance until the next load") {
    const std::pair<std::string, std::string> cases[] = {{"trap", "unreachable instruction"},
                                                         {"oob", "out-of-bounds memory access"}};
    for (const auto& c : cases) {
        const std::string& call = c.first;
        const std::string& expect = c.second;
        CAPTURE(call);
        caliper_ui::UiVm vm;
        const caliper_ui::UiFrameResult res = run(vm, "m:call(\"" + call + "\")");
        CHECK_FALSE(res.ok());
        CHECK_MESSAGE(res.error.message.find(std::string("trapped in the call to ") + call + ": " + expect) !=
                          std::string::npos,
                      res.error.message);
        NullBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult again = vm.frame(input, backend);
        CHECK_FALSE(again.ok());
        CHECK(again.error.message.find("trapped") != std::string::npos);
        // A new load starts new instances, so the failure ends there.
        CHECK(run(vm, "assert(m:call(\"add\", 1, 2) == 3)").ok());
    }
}

TEST_CASE("ui_wasm: guest memory stays under its cap and guest pointers are checked") {
    caliper_ui::UiVm vm;
    // basic.wat declares a maximum of 16 pages, below its 64 MiB share.
    CHECK(run(vm, R"luau(
        assert(m:call("grow", 100) == -1)
        assert(m:call("grow", 15) == 1)
        assert(m:call("grow", 1) == -1))luau").ok());

    // Without a declared maximum, the host's share is the cap: 64 MiB for one module, and 32 MiB each
    // for two (in 64 KiB pages: 1024 and 512).
    {
        caliper_ui::UiVm v;
        v.set_modules({caliper_ui::UiModuleFile{"a", fixture("no_max.wasm")}});
        REQUIRE(v.load("local a = wasm.open(\"a\")\nassert(a:call(\"grow\", 1023) == 1)\n"
                       "assert(a:call(\"grow\", 1) == -1)\nreturn { draw = function(ctx: UiContext): () end }\n"));
        caliper_ui::UiVm w;
        w.set_modules({caliper_ui::UiModuleFile{"a", fixture("no_max.wasm")},
                       caliper_ui::UiModuleFile{"b", fixture("no_max.wasm")}});
        REQUIRE_MESSAGE(
            w.load("local a, b = wasm.open(\"a\"), wasm.open(\"b\")\n"
                   "assert(a:call(\"grow\", 511) == 1 and b:call(\"grow\", 511) == 1)\n"
                   "assert(a:call(\"grow\", 1) == -1 and b:call(\"grow\", 1) == -1)\n"
                   "return { draw = function(ctx: UiContext): () end }\n"),
            w.diagnostic().message);
    }

    for (int mode : {1, 2}) {
        CAPTURE(mode);
        caliper_ui::UiVm v;
        const caliper_ui::UiFrameResult res =
            run(v, "m:call(\"set_alloc_mode\", " + std::to_string(mode) + ")\nm:call(\"scale\", buffer.create(8), 2)");
        CHECK_FALSE(res.ok());
        CHECK_MESSAGE(res.error.message.find("caliper_alloc: it returned no block of 8 bytes") != std::string::npos,
                      res.error.message);
    }
}

// Caliper Web cannot interrupt a call on the page's main thread (docs: Module Limits), so the
// deadline and cancel cases run only natively.
#ifndef __EMSCRIPTEN__
TEST_CASE("ui_wasm: a call past the frame deadline reports the runaway error") {
    caliper_ui::UiVm vm;
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 30.0;
    const auto start = std::chrono::steady_clock::now();
    const caliper_ui::UiFrameResult res = run(vm, "m:call(\"spin\")", lim);
    const auto took = std::chrono::steady_clock::now() - start;
    CHECK_FALSE(res.ok());
    CHECK(res.error.code == caliper_codes::kProgramUiOverTime);
    CHECK(res.error.message.find("in the call to spin of the module basic") != std::string::npos);
    CHECK(took < std::chrono::seconds(5));
}

TEST_CASE("ui_wasm: a start function runs under the frame deadline") {
    caliper_ui::UiVm vm;
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 30.0;
    vm.set_modules({caliper_ui::UiModuleFile{"basic", fixture("start.wasm")}});
    CHECK_FALSE(vm.load(piece(""), lim));  // the piece opens the module at load
    CHECK(vm.diagnostic().code == caliper_codes::kProgramUiOverTime);
    CHECK_MESSAGE(vm.diagnostic().message.find("in the start of the module basic") != std::string::npos,
                  vm.diagnostic().message);
}

TEST_CASE("ui_wasm: cancel stops a call in flight from another thread") {
    // Alternate deadline and cancel over fresh VMs: a new call can reuse the memory of an earlier
    // one, and the watchdog must still stop it.
    for (int round = 0; round < 6; ++round) {
        CAPTURE(round);
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        const bool cancel = round % 2 == 1;
        lim.max_frame_ms = cancel ? 0.0 : 20.0;  // 0: no deadline, as for a piece on its own thread
        vm.set_modules({caliper_ui::UiModuleFile{"basic", fixture("basic.wasm")}});
        REQUIRE(vm.load(piece("m:call(\"spin\")"), lim));
        std::thread stopper([&vm, cancel] {
            if (!cancel) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            vm.cancel_modules();
        });
        NullBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        stopper.join();
        CHECK_FALSE(res.ok());
        const char* expect = cancel ? "The piece was stopped during the call to spin" : "exceeded per-frame time budget";
        CHECK_MESSAGE(res.error.message.find(expect) != std::string::npos, res.error.message);
    }
}

#endif

#ifndef __EMSCRIPTEN__  // the page compiles each load; only Caliper App keeps compiled modules
TEST_CASE("ui_wasm: a compiled module is shared while a VM uses it") {
    std::string error;
    const std::string bytes = fixture("basic.wasm");
    const std::shared_ptr<caliper_ui::wasm::Module> first = caliper_ui::wasm::compile_module(bytes, error);
    REQUIRE(first);
    CHECK(caliper_ui::wasm::compile_module(bytes, error) == first);
}
#endif

TEST_CASE("ui_wasm: the type checker knows the wasm global") {
    CHECK(caliper_ui::check_and_compile_ui_piece(piece("local x: number = m:call(\"add\", 1, 2)")).ok());
    const caliper_ui::UiCheckResult bad = caliper_ui::check_and_compile_ui_piece(piece("wasm.open(5)"));
    CHECK_FALSE(bad.ok());
    CHECK(bad.diagnostic.code == caliper_codes::kPieceUiTypeError);
}

#else

TEST_CASE("ui_wasm: a build without module support refuses a piece with modules") {
    caliper_ui::UiVm vm;
    vm.set_modules({caliper_ui::UiModuleFile{"basic", fixture("basic.wasm")}});
    CHECK_FALSE(vm.load(piece("m:call(\"add\", 1, 2)")));  // it type-checks, then the build refuses it
    CHECK(vm.diagnostic().code == caliper_codes::kProgramUiModulesUnavailable);
}

#endif
