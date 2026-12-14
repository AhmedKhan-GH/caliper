// The UMAP module of the live_umap demo piece (examples/mnist/modules/live_umap) through the Luau
// global `wasm`. web/wasm builds this file into caliper-ui-wasm-tests too, so the layout hash below
// checks that Caliper App and Caliper Web compute the same layout bit for bit.

#include "caliper_codes.gen.h"
#include "ui_piece/ui_vm.h"

#include <doctest/doctest.h>

#include <fstream>
#include <iterator>
#include <string>

#if CALIPER_HAVE_WASM_MODULES

namespace {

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

// Ten clusters of 512 points in 10 dimensions (a cluster's own axis at 4, uniform noise of +-1),
// a full 500-epoch schedule, then one epoch with point 0 pinned 5 units to the right.
constexpr const char* kScript = R"luau(--!strict
local umap = wasm.open("umap")
local N, D = 512, 10
local seed = 12345
local function rnd(): number
    seed = (seed * 1103515245 + 12345) % 2147483648
    return seed / 2147483648
end
local features = buffer.create(N * D * 4)
for i = 0, N - 1 do
    for k = 0, D - 1 do
        buffer.writef32(features, (i * D + k) * 4, (if k == i % 10 then 4 else 0) + rnd() * 2 - 1)
    end
end
assert(umap:call("umap_fit", features, N, D, 1) > 0, "umap_fit")
local pos = buffer.create(N * 8)
local epoch = 0
while epoch < 500 do
    epoch = umap:call("umap_step", pos, 50, -1, 0, 0)
end
assert(epoch == 500, "the schedule ends at 500 epochs")
assert(umap:call("umap_step", pos, 50, -1, 0, 0) == 500, "no epoch runs after the schedule")

local function xy(p: buffer, i: number): (number, number)
    return buffer.readf32(p, i * 8), buffer.readf32(p, i * 8 + 4)
end
-- Same-cluster pairs lie closer than other pairs.
local intra, inter, ni, no = 0, 0, 0, 0
for i = 0, N - 1, 7 do
    local ax, ay = xy(pos, i)
    for j = 0, N - 1, 5 do
        if j ~= i then
            local bx, by = xy(pos, j)
            local dist = math.sqrt((ax - bx) ^ 2 + (ay - by) ^ 2)
            if i % 10 == j % 10 then intra += dist; ni += 1 else inter += dist; no += 1 end
        end
    end
end
assert(intra / ni < 0.5 * (inter / no), string.format("clusters: intra %.3f inter %.3f", intra / ni, inter / no))

-- The layout bytes, as a polynomial hash that doubles compute exactly.
local h = 0
for o = 0, N * 8 - 4, 4 do
    h = (h * 31 + buffer.readu32(pos, o)) % 4294967296
end
LAYOUT_HASH = h

-- A pinned point is where the pin puts it in the same call, and its cluster follows it.
local before = buffer.create(N * 8)
buffer.copy(before, 0, pos, 0, N * 8)
local x0, y0 = xy(pos, 0)
umap:call("umap_step", pos, 1, 0, x0 + 5, y0)
local px, py = xy(pos, 0)
-- The module stores f32 values, so the pin is compared after f32 rounding.
local pin_back = buffer.create(8)
buffer.writef32(pin_back, 0, x0 + 5)
buffer.writef32(pin_back, 4, y0)
assert(px == buffer.readf32(pin_back, 0) and py == buffer.readf32(pin_back, 4), "the pinned point sits at the pin")
local mates, others, nm, nn = 0, 0, 0, 0
for i = 1, N - 1 do
    local ax, ay = xy(before, i)
    local bx, by = xy(pos, i)
    local moved = math.sqrt((ax - bx) ^ 2 + (ay - by) ^ 2)
    if i % 10 == 0 then mates += moved; nm += 1 else others += moved; nn += 1 end
end
assert(mates / nm > 2 * (others / nn), string.format("drag: mates %.4f others %.4f", mates / nm, others / nn))

return { draw = function(ctx: UiContext): () end }
)luau";

std::string module_bytes() {
    std::ifstream in(std::string(CALIPER_TEST_SOURCE_ROOT) +
                         "/examples/mnist/modules/live_umap/pieces/live_umap/1/modules/umap.wasm",
                     std::ios::binary);
    REQUIRE(in.good());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

TEST_CASE("ui_wasm_umap: the live_umap module separates clusters, follows a pin and hashes the same in both hosts") {
    caliper_ui::UiVm vm;
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 0.0;  // the whole schedule runs at load, outside any frame budget
    lim.max_steps = 100'000'000;
    vm.set_modules({caliper_ui::UiModuleFile{"umap", module_bytes()}});
    // LAYOUT_HASH is a script global; the script fails the load if any assertion fails.
    std::string script(kScript);
    const std::string expected = "1814218125";  // the same in Caliper App (wasmtime) and Caliper Web (V8)
    script.replace(script.find("LAYOUT_HASH = h"), 15, "assert(h == " + expected + ", string.format('layout hash %.0f', h))");
    const bool ok = vm.load(script, lim);
    CHECK_MESSAGE(ok, vm.diagnostic().code << ": " << vm.diagnostic().message);
}

#endif
