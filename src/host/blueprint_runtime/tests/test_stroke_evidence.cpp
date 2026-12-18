#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_runtime/stroke_evidence.h"
#include "blueprint_test_data.h"
#include "catalog_providers/live_catalog.h"
#include "live/live_source.h"
#include "exemplar_test_support.h"
#include "../../../../tests/ui_piece/test_clock.h"

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/queue.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/values.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string_view>
#include <thread>

namespace {
using namespace caliper_host::stroke;
using namespace caliper_ui;
namespace cb = caliper_builder;
using nlohmann::json;

std::string id(char c) { return std::string(32, c); }

std::string instrument_text() {
    return exemplar_test::read_text_file(
        CALIPER_EXAMPLES_DIR "/mnist/instruments/stroke_evidence/stroke_evidence.blueprint.toml");
}

cb::blueprint::Blueprint instrument(bool live = false) {
    auto bp = blueprint_test::parse(instrument_text());
    if (!live) {
        // Keep the published Part 3 programs and two-lane bindings in the
        // original fixtures even when the demo selects the new pieces.
        const std::map<std::string, std::pair<std::uint32_t, std::string>> pins{
            {"digit_draw_pad", {5, "sha256:9c2b24b220feba39acf6761d71fd44afe48fa52076b2ddf47d2f7e626afc5261"}},
            {"conv_layer_maps", {3, "sha256:520527993219fdfe2f8db824f7860acda8e012c37bcae48fa1cf759732d95e25"}},
            {"pool_and_channel_detail", {3, "sha256:0e1bd2297855f9c96f8976d4a6efa9ff316be29fcbed89a88e41ab8342f9abee"}},
            {"dense_layer_response", {3, "sha256:1c5d9dcbe6d55a45fa1c98000850963951e2fe41b0ad8092a193334d64a95f4c"}},
            {"stroke_evidence", {2, "sha256:062b79a098aaad40b090795ffb196d64407b48fbafc0469e7e3e5f665fbf2631"}}};
        for (auto& program : bp.programs) {
            auto& piece = *program.piece;
            const auto& pin = pins.at(piece.name);
            piece.version = pin.first;
            piece.hash = pin.second;
        }
        for (auto& panel : bp.panels) panel.bind.erase("eval_reply_legacy");
        bp.sources.erase(std::remove_if(bp.sources.begin(), bp.sources.end(), [](const auto& source) {
            return source.id == "eval_reply_legacy";
        }), bp.sources.end());
        for (auto& source : bp.sources)
            if (source.id == "eval_reply") source.catalog = "live:eval.reply.evidence";
    }
    cb::scope_evaluation_sources(bp, "workspace", "stroke_evidence", 1);
    return bp;
}

cb::TensorData packed(json header, const std::vector<float>& values) {
    header["format"] = "instrument_eval/1";
    const auto bytes = header.dump();
    std::vector<float> data{static_cast<float>(bytes.size())};
    data.insert(data.end(), bytes.begin(), bytes.end());
    data.insert(data.end(), values.begin(), values.end());
    return blueprint_test::f32("", "", {1, static_cast<std::int64_t>(data.size())}, data).tensor;
}

cb::TensorData full(const std::string& name, int step, float activation, const std::vector<float>& input,
                    bool bad_shape = false, int square = 0, bool bad_probability = false) {
    json views = json::array({
        {"input", {28, 28}}, {"classification", {1, 795}}, {"probs", {1, 10}},
        {"conv1.act", {32, 26, 26}}, {"conv2.act", {64, 24, 24}}, {"dropout1.act", {64, 12, 12}},
        {"fc1.act", {1, 128}}, {"dropout2.act", {1, 128}}, {"fc2.act", {1, 10}}});
    if (bad_shape) views[4][1] = {24, 24, 64};
    std::vector<float> values(784 + 795 + 10 + 32*26*26 + 64*24*24 + 64*12*12 + 256 + 10,
                              activation);
    if (!input.empty()) {
        REQUIRE(input.size() == 784);
        std::copy(input.begin(), input.end(), values.begin());
        std::copy(input.begin(), input.end(), values.begin() + 785);
    }
    values[784] = static_cast<float>(step);
    std::fill_n(values.begin() + 784 + 785, 20, 0.1f);
    if (square) {
        const int rows = 1 + (29 - square) * (29 - square);
        views.push_back({"occlusion", {rows, 12}});
        for (int r = 0; r < rows; ++r) {
            values.push_back(1);
            values.push_back(static_cast<float>(step));
            values.insert(values.end(), 10, -2.302585f);
        }
        if (bad_probability) values.back() = 0;
    }
    return packed({{"single", true}, {"id", name}, {"step", step}, {"views", views}}, values);
}

cb::TensorData full(char name, int step, bool bad_shape = false, const std::vector<float>& input = {}) {
    return full(id(name), step, static_cast<float>(name - 'a'), input, bad_shape);
}

cb::TensorData scores(const std::string& name, const std::string& parent, int step, int square, float first_occluded,
                      float tag = 1) {
    const int rows = 1 + (29 - square) * (29 - square);
    std::vector<float> values(rows * 12, -2.302585f);
    for (int r = 0; r < rows; ++r) {
        values[r * 12] = tag;
        values[r * 12 + 1] = static_cast<float>(step);
    }
    values[12 + 2] = first_occluded;
    return packed({{"id", name}, {"parent", parent}, {"step", step},
                   {"views", json::array({{"reply", {rows, 12}}})}}, values);
}

cb::TensorData scores(char name, char parent, int step, bool bad_row = false) {
    return scores(id(name), id(parent), step, 6, bad_row ? std::numeric_limits<float>::quiet_NaN() : -2.302585f);
}

TEST_CASE("Stroke Evidence requires the versioned group and all its activation bindings") {
    auto bp = instrument();
    REQUIRE(Bindings::from(bp));
    std::reverse(bp.programs.begin(), bp.programs.end());
    bp.instrument.title = "Copy";
    REQUIRE(Bindings::from(bp));
    auto duplicate = bp;
    duplicate.programs.push_back(bp.programs.front());
    CHECK_FALSE(Bindings::from(duplicate));
    auto prior = bp;
    --prior.programs.front().piece->version;
    CHECK_FALSE(Bindings::from(prior));
    for (auto& p : bp.panels) p.bind.erase("eval_conv1");
    CHECK_FALSE(Bindings::from(bp));
    CHECK_FALSE(read_full(full('a', 0, true)));
    CHECK_FALSE(match(read_full(full('a', 0)), scores('e', 'a', 1, true)));
}

TEST_CASE("Live Stroke Evidence selects one complete publication or an older legacy pair") {
    auto bp = instrument(true);
    const auto group = Bindings::from(bp).value();
    REQUIRE(group.combined);
    CHECK_FALSE(Bindings::from(instrument())->combined);
    auto mixed = bp;
    --mixed.programs.back().piece->version;
    CHECK_FALSE(Bindings::from(mixed));
    for (auto& panel : mixed.panels) panel.bind.erase("eval_reply_legacy");
    ++mixed.programs.back().piece->version;
    CHECK_FALSE(Bindings::from(mixed));
    cb::StepHistory raw;
    raw.configure(bp);
    History saved(group, raw);
    auto first = full(id('a'), 0, 0, {}, false, 1);
    auto middle = full(id('b'), 12, 1, {}, false, 3);
    auto last = full(id('c'), 14, 2, {}, false, 5);
    auto bad = full(id('d'), 14, 3, {}, false, 6, true);
    CHECK_FALSE(match(read_full(bad), bad));
    CHECK_FALSE(match(read_full(first), middle));
    raw.append_view(group.full.catalog, 0, first);
    raw.append_view(group.full.catalog, 10, full('e', 10));
    raw.append_view(group.full.catalog, 12, middle);
    raw.append_view(group.scores.catalog, 14, scores('f', 'e', 14));
    saved.refresh(group);
    REQUIRE(saved.at(0));
    CHECK(saved.at(0)->square == 1);
    REQUIRE(saved.at(13));
    CHECK(saved.at(13)->scores.id == id('b'));
    CHECK(saved.at(13)->scores.parent_id.empty());
    REQUIRE(saved.at(14));
    CHECK(saved.at(14)->scores.id == id('f'));
    REQUIRE(saved.claim(raw.run()));
    raw.append_view(group.full.catalog, 14, last);
    CHECK(saved.at(14)->scores.id == id('f'));
    auto valid = match(read_full(last), last);
    REQUIRE(valid);
    saved.publish(raw.run(), *valid);
    CHECK(saved.at(14)->scores.id == id('c'));
    auto bytes = raw.retained_bytes();
    raw.append_view(group.full.catalog, 14, bad);
    History reopened(group, raw);
    reopened.refresh(group);
    REQUIRE(reopened.at(14));
    CHECK(reopened.at(14)->square == 5);
    CHECK(raw.retained_bytes() == bytes + bad.nbytes());
    for (auto& source : bp.sources) {
        if (source.id == "eval_reply_legacy") source.history = 1;
        if (source.id == "eval_reply") source.history = 2;
    }
    raw.configure(bp);
    raw.append_view(group.scores.catalog, 15, scores('a', 'f', 15));
    CHECK_FALSE(reopened.at(11));
    REQUIRE(reopened.at(12));
    CHECK(reopened.at(12)->square == 3);
    CHECK(reopened.at(15)->square == 5);
}

TEST_CASE("Live Stroke Evidence applies the occlusion depth only to combined frames") {
    auto bp = instrument(true);
    for (auto& source : bp.sources)
        if (source.id == "eval_reply") source.history = 1;
    const auto group = Bindings::from(bp).value();
    cb::StepHistory raw;
    raw.configure(bp);
    raw.append_view(group.full.catalog, 2, full('a', 2));
    raw.append_view(group.scores.catalog, 3, scores('b', 'a', 3));
    raw.append_view(group.full.catalog, 4, full(id('c'), 4, 2, {}, false, 5));
    History saved(group, raw);
    saved.refresh(group);
    REQUIRE(saved.at(3));
    CHECK(saved.at(3)->full->id == id('a'));
    REQUIRE(saved.at(4));
    CHECK(saved.at(4)->full->id == id('c'));
    SUBCASE("Raw publications") {}
    SUBCASE("After the first claim") { REQUIRE(saved.claim(raw.run())); }
    raw.append_view(group.full.catalog, 5, full(id('d'), 5, 3, {}, false, 6));
    saved.refresh(group);
    REQUIRE(saved.at(4));
    CHECK(saved.at(4)->full->id == id('a'));
    CHECK(saved.at(4)->scores.id == id('b'));
}

TEST_CASE("Stroke Evidence uses both original steps and both retained depths") {
    auto bp = instrument();
    auto bindings = Bindings::from(bp);
    REQUIRE(bindings);
    cb::StepHistory raw;
    raw.configure(bp);
    raw.append_view(bindings->full.catalog, 700, full('a', 0));
    raw.append_view(bindings->scores.catalog, 700, scores('c', 'a', 4));
    raw.append_view(bindings->full.catalog, 700, full('b', 10));
    raw.append_view(bindings->scores.catalog, 700, scores('d', 'a', 11));
    raw.append_view(bindings->scores.catalog, 700, scores('e', 'b', 14));
    raw.append_view(bindings->scores.catalog, 700, scores('f', 'c', 18));
    History kept(*bindings, raw);
    kept.refresh(*bindings);
    CHECK_FALSE(kept.at(3));
    REQUIRE(kept.at(4));
    CHECK(kept.at(4)->full->step == 0);
    CHECK(kept.at(10)->scores.id == id('c'));
    CHECK(kept.at(13)->scores.id == id('d'));
    CHECK(kept.at(14)->full->id == id('b'));
    CHECK(kept.at(18)->position() == 14);
    bindings->full.depth = 1;
    kept.refresh(*bindings);
    CHECK_FALSE(kept.at(13));
    bindings->scores.depth = 1;
    kept.refresh(*bindings);
    CHECK_FALSE(kept.at(18));
}

TEST_CASE("Stroke Evidence pins A for delayed scores after B replaces the full frame") {
    auto bp = instrument();
    const auto bindings = Bindings::from(bp);
    REQUIRE(bindings);
    cb::StepHistory raw;
    raw.configure(bp);
    History kept(*bindings, raw);
    auto a = full('a', 10);
    auto b = full('b', 10);
    auto c = scores('c', 'a', 10);
    raw.append_view(bindings->full.catalog, 10, a);
    auto pinned = read_full(a);
    raw.append_view(bindings->full.catalog, 10, b);
    raw.append_view(bindings->scores.catalog, 10, c);
    kept.refresh(*bindings);
    CHECK_FALSE(kept.at(10));
    auto pair = match(pinned, c);
    REQUIRE(pair);
    kept.accept(pair);
    REQUIRE(kept.at(10));
    for (const auto& [name, tensor] : pinned->slots) {
        const auto selected = kept.at(10);
        const auto& actual = selected->full->slots.at(name);
        REQUIRE(actual.shape() == tensor.shape());
        REQUIRE(actual.nbytes() == tensor.nbytes());
        CHECK(std::memcmp(actual.data(), tensor.data(), tensor.nbytes()) == 0);
    }
    raw.append_view(bindings->scores.catalog, 10, scores('d', 'b', 10, true));
    kept.refresh(*bindings);
    CHECK(kept.at(10)->scores.id == id('c'));
    cb::DataSources sources;
    {
        cb::DataSources::Frame display(sources);
        kept.refresh(*bindings, &sources);
        raw.append_view(bindings->scores.catalog, 10, scores('e', 'b', 10));
        kept.refresh(*bindings, &sources);
        CHECK(kept.at(10)->scores.id == id('c'));
    }
    kept.refresh(*bindings, &sources);
    CHECK(kept.at(10)->scores.id == id('e'));
    CHECK(kept.at(10)->full->slots.at("eval_conv1").element(0) == 1);
}

TEST_CASE("Stroke Evidence resolves original and refreshed held pairs from accepted frames") {
    const auto bp = instrument();
    const auto group = Bindings::from(bp).value();
    auto opened = cb::Session::open(blueprint_test::fresh_dir("stroke-held-pairs"));
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& session = *opened.session;
    auto& raw = session.history();
    raw.configure(bp);
    auto live = std::make_shared<exemplar_test::SyntheticMnistLiveSource>();
    auto& sources = session.data_sources();
    REQUIRE(sources.set(cb::CatalogKind::live, live));
    auto publish = [&](const std::string& catalog, const cb::TensorData& frame) {
        raw.append_view(catalog, 100, frame);
        live->set_tensor(catalog, frame);
    };
    publish(group.full.catalog, full('a', 10));
    publish(group.scores.catalog, scores(id('c'), id('a'), 11, 6, -1));
    publish(group.scores.catalog, scores(id('d'), id('a'), 14, 6, -2));
    publish(group.full.catalog, full('b', 20));
    publish(group.scores.catalog, scores(id('e'), id('b'), 21, 6, -3));
    publish(group.scores.catalog, scores(id('f'), id('b'), 24, 6, -4));
    History saved(group, raw);
    saved.refresh(group);
    const auto bytes = raw.retained_bytes();
    REQUIRE(saved.claim(raw.run()));
    CHECK(raw.retained_bytes() == bytes);
    const auto other = full('c', 10);
    const auto duplicate = scores('a', 'b', 24);
    publish(group.full.catalog, other);
    publish(group.scores.catalog, duplicate);
    CHECK(raw.retained_bytes() == bytes + other.nbytes() + duplicate.nbytes());

    cb::ChainContext ctx{nullptr, &raw, 10, false};
    auto read = [&] {
        auto data = cb::resolve_panel(bp, group.evidence, session.store(), {}, &sources, &ctx);
        REQUIRE_MESSAGE(data.error.ok(), data.error.message);
        CHECK(data.generation == cb::panel_generation(bp, group.evidence, sources, &ctx));
        return data;
    };
    CHECK(read().slots.empty());
    auto check = [&](int step, char parent, int first, char child, int last, float cell) {
        ctx.cursor_step = step;
        const auto data = read();
        REQUIRE(data.slots.size() == 2);
        const auto& reply = data.slots.front();
        const auto& row = data.slots.back();
        CHECK(row.evaluation_id == id(parent));
        CHECK(row.snapshot_step == first);
        CHECK(row.tensor.element(1) == parent - 'a');
        CHECK(reply.evaluation_id == id(child));
        CHECK(reply.parent_evaluation == row.evaluation_id);
        CHECK(reply.snapshot_step == last);
        CHECK(reply.tensor.element(14) == cell);
        const auto pair = saved.at(step);
        REQUIRE(pair);
        CHECK(pair->full->id == row.evaluation_id);
        CHECK(pair->scores.id == reply.evaluation_id);
        CHECK(pair->full->slots.at("eval_conv1").element(0) == parent - 'a');
        CHECK(pair->scores.tensor.element(14) == cell);
    };
    check(11, 'a', 10, 'c', 11, -1);
    check(20, 'a', 10, 'd', 14, -2);
    check(21, 'b', 20, 'e', 21, -3);
    check(24, 'b', 20, 'f', 24, -4);
    ctx.cursor_live = true;
    const auto current = read();
    REQUIRE(current.slots.size() == 2);
    CHECK(current.slots.front().evaluation_id == id('a'));
    const auto snapshot = raw.clone();
    raw.shrink_for_pressure();
    CHECK_FALSE(saved.at(21));
    const auto copy = History(group, *snapshot).at(21);
    REQUIRE(copy);
    CHECK(copy->scores.id == id('e'));
    ctx.cursor_live = false;
    check(24, 'b', 20, 'f', 24, -4);
    raw.forget_view(group.scores.catalog);
    publish(group.scores.catalog, duplicate);
    CHECK(read().slots.empty());
}

TEST_CASE("Live Stroke Evidence resolves the accepted publication across every panel") {
    const auto bp = instrument(true);
    const auto group = Bindings::from(bp).value();
    auto opened = cb::Session::open(blueprint_test::fresh_dir("stroke-live-selection"));
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& session = *opened.session;
    auto& raw = session.history();
    raw.configure(bp);
    auto live = std::make_shared<exemplar_test::SyntheticMnistLiveSource>();
    auto& sources = session.data_sources();
    REQUIRE(sources.set(cb::CatalogKind::live, live));
    History saved(group, raw);
    REQUIRE(saved.claim(raw.run()));
    auto a = full(id('a'), 0, 0, {}, false, 6);
    auto b = full(id('b'), 0, 1, {}, false, 3);
    raw.append_view(group.full.catalog, 0, a);
    live->set_tensor(group.full.catalog, a);
    cb::ChainContext ctx{nullptr, &raw, 0, true};
    auto verify = [&](const Selection& expected) {
        for (const auto& panel : group.programs) {
            const auto data = cb::resolve_panel(bp, panel.first, session.store(), {}, &sources, &ctx);
            REQUIRE_MESSAGE(data.error.ok(), data.error.message);
            CHECK(data.generation == cb::panel_generation(bp, panel.first, sources, &ctx));
            std::set<std::string> seen;
            for (const auto& slot : data.slots) {
                if (slot.slot == "conv1_filters") continue;
                REQUIRE(expected);
                REQUIRE(slot.slot != "eval_reply_legacy");
                seen.insert(slot.slot);
                CHECK(slot.evaluation_id == expected->full->id);
                CHECK(slot.parent_evaluation.empty());
                if (expected->full->step < 0) CHECK_FALSE(slot.snapshot_step);
                else CHECK(slot.snapshot_step == expected->full->step);
                const auto& original = slot.slot == "eval_reply" ? expected->scores.tensor :
                                       expected->full->slots.at(slot.slot);
                REQUIRE(slot.tensor.shape() == original.shape());
                REQUIRE(slot.tensor.nbytes() == original.nbytes());
                CHECK(std::memcmp(slot.tensor.data(), original.data(), original.nbytes()) == 0);
            }
            if (expected) {
                CHECK(seen.count("eval_result"));
                if (panel.first == group.evidence) CHECK(seen.count("eval_reply"));
                for (const auto& binding : bp.find_panel(panel.first)->bind)
                    if (binding.first != "conv1_filters" && binding.first != "eval_reply_legacy")
                        CHECK(seen.count(binding.first));
            }
        }
    };
    verify({});
    auto first = match(read_full(a), a);
    REQUIRE(first);
    saved.publish(raw.run(), *first);
    raw.append_view(group.full.catalog, 0, b);
    live->set_tensor(group.full.catalog, b);
    verify(first);
    ctx.cursor_live = false;
    verify(first);
    auto unstamped = full(id('c'), -1, 2, {}, false, 5);
    auto current = match(read_full(unstamped, true), unstamped);
    REQUIRE(current);
    saved.publish(raw.run(), *current, false);
    verify(first);
    ctx.cursor_live = true;
    verify(current);
    REQUIRE(saved.claim(raw.run()));
    verify({});
    ctx.cursor_live = false;
    verify(first);
}

TEST_CASE("Stroke Evidence releases displaced bytes when the pair exceeds the history budget") {
    auto bp = instrument();
    for (auto& source : bp.sources)
        if (!source.evaluation_catalog.empty()) source.history = 1;
    const auto group = Bindings::from(bp).value();
    const auto a = full('a', 10);
    const auto c = scores('c', 'a', 14);
    cb::StepHistory raw(a.nbytes() + c.nbytes());
    raw.configure(bp);
    raw.append_view(group.full.catalog, 10, a);
    raw.append_view(group.scores.catalog, 14, c);
    History saved(group, raw);
    saved.refresh(group);
    REQUIRE(saved.claim(raw.run()));
    REQUIRE(saved.at(14));
    raw.append_view(group.full.catalog, 10, full('b', 10));
    CHECK(raw.retained_bytes() <= raw.budget_bytes());
    CHECK_FALSE(saved.at(14));
    raw.append_view(group.full.catalog, 10, a);
    REQUIRE(raw.evaluation_at(group.full.catalog, 10));
    CHECK(raw.retained_bytes() == raw.budget_bytes());
    saved.refresh(group);
    CHECK_FALSE(saved.at(14));
}

struct Pen {
    cb::blueprint::Blueprint bp;
    cb::StepHistory history;
    const Bindings group = Bindings::from(bp).value();
    std::optional<Controller> control{std::in_place, group, history};

    explicit Pen(bool live = false) : bp(instrument(live)) { history.configure(bp); }

    void begin(int square = 6) { control->begin(nullptr, square, true, false, false, 0); }

    UiFrameInput input(const std::string& panel, bool previous = false, bool viewer = false) {
        UiFrameInput frame;
        frame.panel_id = panel;
        frame.run = history.run();
        frame.cursor.live = history.cursor().live;
        frame.cursor.step = history.cursor().step;
        frame.viewer_only = viewer;
        frame.slot_to_source["eval_result"] = "eval_result";
        if (panel == group.evidence) frame.slot_to_source["eval_reply"] = "eval_reply";
        frame.states = {{"square_size", 6}, {"target_class", -1}};
        control->prepare(frame, previous);
        return frame;
    }

    void scrub(int step) {
        auto cursor = history.cursor();
        cursor.live = false;
        cursor.step = step;
        history.set_cursor(cursor);
        begin();
    }

    static auto buffer(float value) {
        std::vector<float> cells(784, value);
        auto data = std::make_shared<std::vector<std::uint8_t>>(784 * sizeof(float));
        std::memcpy(data->data(), cells.data(), data->size());
        return data;
    }

    static UiCommandCall request(char name, char parent = 0) {
        UiCommandCall cmd;
        cmd.name = "run.eval";
        cmd.args = {{"shape", {1, 1, 28, 28}}};
        cmd.evaluation_id = id(name);
        cmd.buffers["values"] = buffer(static_cast<float>((parent ? parent : name) - 'a'));
        if (parent) {
            cmd.parent_evaluation = id(parent);
            cmd.args["key"] = "evidence";
            cmd.args["tag"] = 1;
            cmd.args["reply"] = "scores";
            cmd.args["expand"] = {{"occlude", {{"size", 6}, {"stride", 1}, {"fill", 0}}}};
        }
        return cmd;
    }

    void edit(char name, float value, const char* action = "ink", int gesture = 1) {
        edit(*control, input(group.pad), name, value, action, gesture);
    }

    static void edit(Controller& pen, const UiFrameInput& frame, char name, float value,
                     const char* action = "ink", int gesture = 1) {
        const auto& stroke = frame.props.at("stroke");
        UiCommandCall local;
        local.name = "stroke.edit";
        local.args = {{"revision", stroke.at("revision").get<int>() + 1},
                      {"action", action}, {"gesture", gesture}};
        local.buffers["raw"] = buffer(value);
        if (pen.bindings.combined)
            local.buffers["backup"] = buffer(stroke.contains("backup") ?
                stroke.at("backup")[0].get<float>() : pen.pixels().front());
        UiPanelDrawOutput out;
        out.commands.push_back(local);
        if (frame.cursor.live) {
            out.commands.push_back(request(name));
            out.commands.back().evaluation_run = frame.run;
            if (pen.bindings.combined) {
                auto& args = out.commands.back().args;
                args["reply"] = "full";
                args["tag"] = 1;
                args["expand"] = {{"occlude", {{"size", stroke.at("square")}, {"stride", 1}, {"fill", 0}}}};
            }
        } else out.cursor_writes.emplace_back().live = true;
        pen.intake(frame, out, -1);
        CHECK(out.commands.empty());
        CHECK(out.cursor_writes.empty());
    }
};

struct Watch final : cb::EvaluationWatch {
    cb::EvaluationOutcome outcome;
    bool retired = false;
    cb::EvaluationOutcome read() const override { return outcome; }
    void retire() override { retired = true; }
};

struct RoutedPen : Pen {
    using Signal = caliper_live::EvaluationEvent;
    cb::DataSources sources;
    std::shared_ptr<caliper_host::LiveCatalog> catalog;
    caliper_live::Retention sink;
    const std::string lane = cb::evaluation_lane(bp.evaluation_owner, "", false);
    const std::string name = "eval.own1." + lane;
    cb::CommandInvocation inv;
    Receipt receipt;

    RoutedPen() : Pen(true) {
        history.select_run("run");
        caliper_host::LiveCatalog::Options options;
        options.history = &history;
        catalog = std::make_shared<caliper_host::LiveCatalog>(options);
        REQUIRE(sources.set(cb::CatalogKind::live, catalog));
        catalog->connect_evaluations(sink, history.run());
        sink.evaluation({Signal::Connection, 9, {}, 0, 0, true});
        inv.name = "run.eval";
        inv.source_panel = group.pad;
        inv.evaluation_owner = bp.evaluation_owner;
        inv.evaluation_attachment = "session/9";
        inv.evaluation_run = history.run();
        begin();
        edit('a', .25f);
        control->accept_input(false);
        auto first = control->submit(group.pad);
        REQUIRE(first);
        inv.evaluation_id = first->command.evaluation_id;
        inv.args = first->command.args;
        receipt = first->receipt;
    }

    void poll() { control->begin(&sources, 6, true, false, false, 0); }
    bool needs_input() { return input(group.pad).props.at("stroke").at("request_full") == true; }

    std::shared_ptr<caliper_live::EvaluationControl> issue() {
        auto watch = cb::watch_evaluation(&sources, inv);
        REQUIRE(watch);
        control->admitted(watch);
        auto wire = sink.evaluation_control(name, inv.evaluation_id);
        REQUIRE(wire);
        REQUIRE(wire->issue(9, 42, [] { return true; }));
        return wire;
    }
};

TEST_CASE("Live Stroke Evidence recovers only on a different open subscription") {
    using Signal = RoutedPen::Signal;
    RoutedPen p;
    auto wire = p.issue();
    p.sink.evaluation({Signal::Pending, 9, p.name, 1, 4});
    p.sink.evaluation({Signal::Open, 9, p.name, 1, 4});
    SUBCASE("A refusal on the first offer does not trigger another request") {
        wire->finish(false, "Refused");
        *p.receipt = false;
        p.poll();
        CHECK_FALSE(p.needs_input());
        p.poll();
        CHECK_FALSE(p.needs_input());
        CHECK(p.control->submitted() == 1);
        return;
    }
    wire->finish(true, {});
    p.sink.evaluation({Signal::Removed, 9, p.name, 1, 4});
    const Signal pending{Signal::Pending, 9, p.name, 2, 5};
    SUBCASE("The replacement opens before the first failure poll") {
        p.sink.evaluation(pending);
    }
    SUBCASE("Removal and a pending subscription alone cannot release the ink") {
        *p.receipt = true;
        p.poll();
        CHECK_FALSE(p.needs_input());
        p.sink.evaluation(pending);
        p.poll();
        CHECK_FALSE(p.needs_input());
    }
    p.sink.evaluation({Signal::Open, 9, p.name, 2, 5});
    *p.receipt = true;
    p.poll();
    CHECK(p.control->pixels().front() == .25f);
    CHECK(p.control->problem().empty());
    REQUIRE(p.needs_input());
    CHECK(p.control->submitted() == 1);
    UiPanelDrawOutput out;
    auto fresh = Pen::request('a');
    fresh.args = p.inv.args;
    fresh.evaluation_run = p.history.run();
    fresh.evaluation_id = id('b');
    out.commands.push_back(fresh);
    p.control->intake(p.input(p.group.pad), out, -1);
    auto next = p.control->submit(p.group.pad);
    REQUIRE(next);
    CHECK(next->command.evaluation_id == id('b'));
    CHECK_FALSE(p.control->submit(p.group.pad));
}

TEST_CASE("Live Stroke Evidence resumes the newest edit when a watch slot clears") {
    using Signal = RoutedPen::Signal;
    RoutedPen p;
    p.sink.evaluation({Signal::Pending, 9, p.name, 1, 4});
    p.sink.evaluation({Signal::Open, 9, p.name, 1, 4});
    const auto route = cb::evaluation_route(&p.sources, p.lane);
    REQUIRE(route.available);
    std::vector<std::shared_ptr<cb::EvaluationWatch>> occupied;
    for (std::size_t i = 0; i < caliper_live::kMaxInterpretations; ++i) {
        auto other = p.inv;
        other.evaluation_owner = "other" + std::to_string(i);
        occupied.push_back(cb::watch_evaluation(&p.sources, other));
        REQUIRE(occupied.back());
    }
    CHECK_FALSE(cb::watch_evaluation(&p.sources, p.inv));
    const auto blocked = cb::evaluation_route(&p.sources, p.lane);
    CHECK_FALSE(blocked.available);
    p.control->deferred(blocked);
    p.poll();
    CHECK_FALSE(p.control->submit(p.group.pad));
    p.edit('b', .5f);
    p.control->accept_input(false);
    REQUIRE(p.control->submit(p.group.pad));
    p.control->deferred(cb::evaluation_route(&p.sources, p.lane));
    CHECK(p.control->submitted() == 0);
    occupied.back()->retire();
    p.poll();
    CHECK(cb::evaluation_route(&p.sources, p.lane).revision == route.revision);
    auto next = p.control->submit(p.group.pad);
    REQUIRE(next);
    CHECK(next->command.evaluation_id == id('b'));
    p.inv.evaluation_id = next->command.evaluation_id;
    p.issue();
    CHECK(p.control->submitted() == 1);
    CHECK_FALSE(p.control->submit(p.group.pad));
}

TEST_CASE("Live Stroke Evidence advances a full history ring only on acceptance") {
    using Signal = RoutedPen::Signal;
    RoutedPen p;
    for (auto& source : p.bp.sources)
        if (!source.evaluation_catalog.empty()) source.history = 1;
    p.history.configure(p.bp);
    std::optional<History> saved(std::in_place, p.group, p.history);
    const auto first = full(id('b'), 0, 1, {}, false, 6);
    auto accepted = match(read_full(first), first);
    REQUIRE(accepted);
    saved->publish(p.history.run(), *accepted);
    REQUIRE(saved->at(0));
    REQUIRE(p.history.retained_bytes() == first.nbytes());

    auto wire = p.issue();
    p.sink.evaluation({Signal::Pending, 9, p.name, 1, 4});
    p.sink.evaluation({Signal::Open, 9, p.name, 1, 4});
    auto next = full(id('a'), 1, 0, {}, false, 6);
    bool accept = false;
    SUBCASE("Clear revokes the request before a new step arrives") {
        p.edit('c', 0, "clear", 0);
        p.control->accept_input(false);
        CHECK_FALSE(wire->active());
    }
    SUBCASE("A late result arrives after refusal while the live selection remains") {
        wire->finish(false, "Refused");
        *p.receipt = false;
        p.poll();
        wire.reset();
    }
    SUBCASE("A delayed reply arrives after the controller closes") {
        p.control.reset();
        saved.reset();
        wire.reset();
    }
    SUBCASE("A foreign publication arrives during a live request") {
        next = full(id('c'), 1, 0, {}, false, 6);
    }
    SUBCASE("The matching packet lacks the occlusion role") {
        next = full('a', 1);
    }
    SUBCASE("The matching table has invalid probabilities") {
        next = full(id('a'), 1, 0, {}, false, 6, true);
    }
    SUBCASE("A valid reply stays private through preparation and commits during scrub") {
        accept = true;
    }

    caliper_live::Snapshot snap;
    snap.host_base = next.mutable_data();
    snap.kind = CALIPER_LIVE_KIND_HEATMAP;
    snap.dtype = CALIPER_DT_F32;
    snap.ndim = 2;
    snap.shape[0] = 1;
    snap.shape[1] = static_cast<std::int64_t>(next.numel());
    snap.copied_bytes = next.nbytes();
    snap.step = 1;
    const auto data = caliper_net::wire::Section::make("data", CALIPER_NET_DTYPE_F32, next.shape(),
                                                       next.data(), next.nbytes());
    REQUIRE(p.sink.evaluation({Signal::Packet, 9, p.name, 1, 4, false, 1, &data, &snap}));
    History reopened(p.group, p.history);
    REQUIRE(reopened.at(0));
    CHECK(p.history.retained_bytes() == first.nbytes());

    // The full alias and the later catalog poll must not bypass the watch.
    const std::string alias = "eval.owned." + p.lane;
    p.catalog->retain_snapshot(alias, snap);
    caliper_host::LiveCatalog::ViewFrame frame;
    frame.name = p.name;
    frame.kind = snap.kind;
    frame.has_payload = true;
    frame.shape = next.shape();
    frame.data = next.data();
    frame.payload_bytes = next.nbytes();
    frame.step = snap.step;
    frame.updates = 1;
    p.catalog->apply(true, "session", {frame});
    if (wire) {
        wire->finish(true, {});
        *p.receipt = true;
    }
    if (p.control) p.poll();
    reopened.refresh(p.group);
    REQUIRE(reopened.at(1));
    CHECK(reopened.at(1)->full->id == id('b'));
    REQUIRE(p.history.evaluation_at(p.group.full.catalog, 1));
    CHECK(p.history.evaluation_at(p.group.full.catalog, 1)->step == 0);
    CHECK(p.history.retained_bytes() == first.nbytes());
    if (accept) {
        REQUIRE(p.control->current != p.control->wanted);
        p.scrub(0);
        CHECK_FALSE(reopened.at(0));
        REQUIRE(reopened.at(1));
        CHECK(reopened.at(1)->full->id == id('a'));
        CHECK(p.history.retained_bytes() == next.nbytes());
        CHECK(p.history.retained_bytes() <= p.history.budget_bytes());

        // An independent viewer has no local claim and rebuilds from raw data.
        cb::StepHistory raw;
        raw.configure(p.bp);
        caliper_host::LiveCatalog::Options options;
        options.history = &raw;
        caliper_host::LiveCatalog viewer(options);
        viewer.apply(true, "session", {frame});
        History baseline(p.group, raw);
        baseline.refresh(p.group);
        REQUIRE(baseline.at(1));
        CHECK(baseline.at(1)->full->id == id('a'));
    }
}

TEST_CASE("Live Stroke Evidence reserves one request and coalesces motion through the original receipt") {
    Pen p(true);
    auto& pen = *p.control;
    const auto& group = p.group;
    p.begin();
    p.edit('a', .25f);
    pen.accept_input(false);
    REQUIRE(pen.gesture() == 1);
    auto first = pen.submit(group.pad);
    REQUIRE(first);
    CHECK_FALSE(pen.submit(group.evidence));
    auto watch = std::make_shared<Watch>();
    pen.admitted(watch);
    p.edit('b', .5f);
    pen.accept_input(false);
    p.edit('c', .75f, "release");
    pen.accept_input(false);
    CHECK(pen.gesture() == 0);
    CHECK(pen.submitted() == 1);
    CHECK(pen.active_revision() == 1);
    CHECK(pen.waiting_revision() == 3);
    CHECK_FALSE(pen.submit(group.pad));
    auto a = full(id('a'), 0, 0, {}, false, 6);
    p.history.append_view(group.full.catalog, 0, a);
    auto saved = History(group, p.history);
    SUBCASE("Data before control") {
        watch->outcome.stamp = 0;
        watch->outcome.frame = a;
        p.begin();
        CHECK(pen.wanted == pen.current);
        CHECK_FALSE(saved.at(0));
    }
    SUBCASE("Control before data") {
        *first->receipt = true;
        p.begin();
        CHECK(pen.wanted == pen.current);
        CHECK_FALSE(pen.submit(group.pad));
    }
    SUBCASE("A refusal releases the lane only at the terminal poll") {
        watch->outcome.error = "Delivery failed";
        p.begin();
        CHECK_FALSE(pen.submit(group.pad));
        CHECK(watch->retired);
        *first->receipt = false;
        p.begin();
        auto next = pen.submit(group.pad);
        REQUIRE(next);
        CHECK(next->command.evaluation_id == id('c'));
        CHECK_FALSE(saved.at(0));
        return;
    }
    watch->outcome.stamp = 0;
    watch->outcome.frame = a;
    *first->receipt = true;
    p.begin();
    REQUIRE(pen.current != pen.wanted);
    Controller::Placements pending;
    pen.stage(pending);
    CHECK_FALSE(watch->retired);
    CHECK_FALSE(saved.at(0));
    CHECK_FALSE(pen.submit(group.pad));
    auto candidate = p.input(group.evidence);
    REQUIRE(candidate.raw_sources.count("eval_reply"));
    CHECK(candidate.raw_sources.at("eval_reply").step == 0);
    CHECK(candidate.bound_sources.front().parent_evaluation.empty());
    CHECK(candidate.bound_sources.front().evaluation_id == id('a'));
    CHECK(p.input(group.evidence, true).raw_sources.empty());
    SUBCASE("An independent filter can return during preparation") {
        auto pool = p.input("pool_inspector");
        CHECK(pool.props["stroke"]["filter"] == false);
        pool.tensors["conv1_filters"] = {{32, 1, 3, 3}, "f32", std::vector<double>(32 * 9)};
        pool.bound_sources.push_back({"conv1_filters", "conv1_filters", caliper::SourceState::ready, 7});
        pen.prepare(pool, false);
        REQUIRE(pool.bound_sources.size() == 2);
        CHECK(pool.props["stroke"]["filter"] == true);
        CHECK(pool.bound_sources.back().step == 7);
        CHECK(pool.raw_sources.at("eval_result").step == 0);
        pool.tensors["conv1_filters"].truncated = true;
        pen.prepare(pool, false);
        REQUIRE(pool.bound_sources.size() == 1);
        CHECK(pool.props["stroke"]["filter"] == false);
        CHECK(pool.bound_sources.front().evaluation_id == id('a'));
        CHECK_FALSE(watch->retired);
    }
    SUBCASE("Scrub retains a valid completion without a second request") {
        p.scrub(0);
        REQUIRE(saved.at(0));
        CHECK(saved.at(0)->full->id == id('a'));
        CHECK(watch->retired);
        CHECK_FALSE(pen.submit(group.pad));
        CHECK(pen.waiting_revision() == 3);
    }
    SUBCASE("The subscription changes between preparation and the group vote") {
        watch->outcome.error = "View replaced";
        watch->outcome.frame = {};
        pen.stage(pending);
        CHECK(watch->retired);
        CHECK(pen.current == pen.wanted);
        CHECK_FALSE(saved.at(0));
        CHECK(pen.displayed_id().empty());
        CHECK_FALSE(pen.submit(group.pad));
        p.begin();
        auto next = pen.submit(group.pad);
        REQUIRE(next);
        CHECK(next->command.evaluation_id == id('c'));
    }
    SUBCASE("A Square release wins before promotion") {
        UiPanelDrawOutput out;
        out.state_writes = {{"square_size", 3.0}};
        pen.intake(p.input(group.evidence, true), out, -1);
        pen.stage(pending);
        CHECK(watch->retired);
        p.begin(3);
        auto next = pen.submit(group.pad);
        REQUIRE(next);
        CHECK(next->command.evaluation_id == id('c'));
        CHECK(next->command.args.at("expand").at("occlude").at("size") == 3);
        CHECK_FALSE(saved.at(0));
    }
    SUBCASE("Clear suppresses even a ready reply") {
        p.edit('d', 0, "clear", 0);
        pen.accept_input(false);
        pen.stage(pending);
        p.begin();
        CHECK(watch->retired);
        CHECK_FALSE(saved.at(0));
        CHECK_FALSE(pen.waiting_revision());
        CHECK_FALSE(pen.submit(group.pad));
        CHECK(pen.pixels().front() == 0);
    }
}

TEST_CASE("Live Stroke Evidence keeps the accepted ink through release, cancel and worker loss") {
    Pen p(true);
    auto& pen = *p.control;
    p.begin();
    p.edit('a', .25f);
    pen.accept_input(false);
    auto request = pen.submit(p.group.pad);
    REQUIRE(request);
    auto watch = std::make_shared<Watch>();
    pen.admitted(watch);
    p.edit('a', .25f, "release");
    pen.accept_input(false);
    CHECK_FALSE(pen.waiting_revision());
    CHECK(pen.gesture() == 0);
    SUBCASE("Restart does not repeat an unchanged endpoint") {
        auto a = full(id('a'), 0, 0, {}, false, 6);
        p.history.append_view(p.group.full.catalog, 0, a);
        watch->outcome.stamp = 0;
        watch->outcome.frame = a;
        *request->receipt = true;
        p.scrub(0);
        REQUIRE(watch->retired);
        pen.begin(nullptr, 6, true, true, false, 0);
        auto cursor = p.history.cursor();
        cursor.live = true;
        p.history.set_cursor(cursor);
        p.begin();
        CHECK_FALSE(pen.waiting_revision());
        CHECK(p.input(p.group.pad).props["stroke"]["request_full"] == false);
        return;
    }
    p.edit('b', .5f, "ink", 2);
    pen.accept_input(false);
    SUBCASE("A guard failure drops tentative ink") {
        p.edit('c', .75f, "ink", 2);
        pen.fail(p.group.pad);
        pen.accept_input(false);
        CHECK(pen.pixels().front() == .5f);
        CHECK(pen.gesture() == 0);
        CHECK(pen.waiting_revision() == 3);
        CHECK_FALSE(p.input(p.group.pad).props["stroke"].contains("backup"));
    }
    SUBCASE("Cancel restores and requests the pre-gesture pixels") {
        p.edit('c', .25f, "cancel", 2);
        pen.accept_input(false);
        CHECK(watch->retired);
        CHECK(pen.pixels().front() == .25f);
        CHECK_FALSE(pen.submit(p.group.pad));
        *request->receipt = true;
        p.begin();
        auto next = pen.submit(p.group.pad);
        REQUIRE(next);
        CHECK(next->command.evaluation_id == id('c'));
        CHECK_FALSE(History(p.group, p.history).at(0));
    }
}

TEST_CASE("Live Stroke Evidence keeps ink when admission fails and revokes a stopped worker") {
    Pen p(true);
    auto& pen = *p.control;
    p.begin();
    p.edit('a', .25f);
    pen.accept_input(false);
    REQUIRE(pen.submit(p.group.pad));
    pen.deferred(std::nullopt);
    CHECK(pen.submitted() == 0);
    auto retry = pen.submit(p.group.pad);
    REQUIRE(retry);
    CHECK(retry->command.evaluation_id == id('a'));
    pen.deferred(cb::EvaluationRoute{});
    CHECK(pen.problem() == cb::kLiveEvaluationUnsupported);
    CHECK(pen.pixels().front() == .25f);
    CHECK_FALSE(pen.submit(p.group.pad));
    p.edit('b', .5f);
    pen.accept_input(false);
    auto next = pen.submit(p.group.pad);
    REQUIRE(next);
    CHECK(next->command.evaluation_id == id('b'));
    auto watch = std::make_shared<Watch>();
    pen.admitted(watch);
    pen.begin(nullptr, 6, true, true, false, 0);
    CHECK(watch->retired);
    CHECK_FALSE(pen.waiting_revision());
    CHECK(pen.gesture() == 0);
    *next->receipt = true;
    p.begin();
    CHECK(pen.pixels().front() == .5f);
    CHECK(p.input(p.group.pad).props["stroke"]["request_full"] == true);
}

TEST_CASE("Live Stroke Evidence separates an absent stamp from step zero and rejects a mismatched input") {
    Pen p(true);
    auto& pen = *p.control;
    p.begin();
    p.edit('a', .25f);
    pen.accept_input(false);
    auto request = pen.submit(p.group.pad);
    REQUIRE(request);
    auto watch = std::make_shared<Watch>();
    pen.admitted(watch);
    *request->receipt = true;
    SUBCASE("No stamp") {
        watch->outcome.frame = full(id('a'), -1, 0, {}, false, 6);
        p.begin();
        auto input = p.input(p.group.evidence);
        REQUIRE(input.raw_sources.count("eval_reply"));
        CHECK_FALSE(input.bound_sources.front().step);
        p.history.append_view(p.group.full.catalog, 0, full(id('b'), 0, 1, {}, false, 6));
        p.scrub(0);
        CHECK(watch->retired);
        CHECK_FALSE(History(p.group, p.history).at(0));
        return;
    }
    SUBCASE("Mismatched stamp") {
        watch->outcome.stamp = 0;
        watch->outcome.frame = full(id('a'), 1, 0, {}, false, 6);
    }
    SUBCASE("Mismatched image") {
        watch->outcome.stamp = 0;
        watch->outcome.frame = full(id('a'), 0, 1, {}, false, 6);
    }
    p.begin();
    CHECK(watch->retired);
    CHECK_FALSE(pen.problem().empty());
    CHECK_FALSE(pen.submit(p.group.pad));
    CHECK(p.input(p.group.pad).raw_sources.empty());
}

TEST_CASE("Stroke Evidence keeps the original poll and receipt through a full queue") {
    Pen p;
    p.begin();
    p.edit('a', 0.25f);
    p.control->accept_input(false);
    const auto flight = p.control->submit(p.group.pad);
    REQUIRE(flight);
    const auto& receipt = flight->receipt;
    cb::CommandRegistry registry;
    int starts = 0;
    const auto* eval = cb::find_command_descriptor("run.eval");
    REQUIRE(eval);
    REQUIRE(registry.add(*eval, [&](const cb::CommandContext& ctx) {
        const bool start = !ctx.invocation.args.contains("request_id");
        if (start) ++starts;
        return cb::CommandOutput::ok({{"pending", start}, {"request_id", 17}, {"result", nullptr}});
    }).ok());
    cb::CommandQueue::Options options;
    options.max_waiting = 1;
    cb::CommandQueue queue(registry, options);
    cb::CommandInvocation poll;
    poll.name = "run.eval";
    auto initial = poll;
    initial.args = flight->command.args;
    initial.buffers = flight->command.buffers;
    auto result = queue.submit(initial);
    REQUIRE(queue.drain() == 1);
    REQUIRE(advance_evaluation(poll, receipt, result.get()));
    cb::CommandInvocation other;
    other.name = "history.list";
    queue.submit(other);
    auto refused = queue.submit(poll);
    REQUIRE(queue.drain() == 1);
    const auto full_queue = refused.get();
    REQUIRE(full_queue.error.code == "command.queue_full");
    REQUIRE(advance_evaluation(poll, receipt, full_queue));
    CHECK_FALSE(receipt->has_value());
    CHECK(poll.args == json({{"request_id", 17}}));
    auto unissued = std::make_shared<std::optional<bool>>();
    CHECK_FALSE(advance_evaluation(initial, unissued, full_queue));
    CHECK(*unissued == false);
    CHECK_FALSE(advance_evaluation(poll, {}, full_queue));

    p.history.append_view(p.group.full.catalog, 10, full('a', 10));
    p.control->begin(nullptr, 6, true, false, false, 2);
    CHECK(p.control->work_id().empty());
    result = queue.submit(poll);
    SUBCASE("The original evaluation succeeds") {
        REQUIRE(queue.drain() == 1);
        CHECK_FALSE(advance_evaluation(poll, receipt, result.get()));
        CHECK(*receipt == true);
        p.begin();
        CHECK(p.control->work_id() == id('a'));
    }
    SUBCASE("A terminal result ends the watch") {
        SUBCASE("Shutdown") { queue.shutdown(); }
        SUBCASE("Refusal") { queue.reject_next(cb::Error("interpret.refused", "Refused.", "")); }
        CHECK_FALSE(advance_evaluation(poll, receipt, result.get()));
        CHECK(*receipt == false);
    }
    CHECK(starts == 1);
}

TEST_CASE("Stroke Evidence drains A while held and retains B as separate work") {
    Pen p;
    const auto& group = p.group;
    auto& pen = *p.control;
    p.begin();
    p.edit('a', 0.25f);
    pen.accept_input(false);
    auto a = pen.submit(group.pad);
    REQUIRE(a);
    p.history.append_view(group.full.catalog, 10, full('a', 10));
    *a->receipt = true;
    p.begin();
    auto evidence = p.input(group.evidence);
    CHECK(evidence.raw_sources.empty());
    CHECK(evidence.props["stroke"]["work"]["id"] == id('a'));
    UiPanelDrawOutput out;
    out.commands.push_back(Pen::request('c', 'a'));
    pen.intake(evidence, out, -1);
    auto child = pen.submit(group.evidence);
    REQUIRE(child);
    p.edit('b', 0.5f);
    pen.accept_input(false);
    auto b = pen.submit(group.pad);
    REQUIRE(b);
    p.history.append_view(group.full.catalog, 10, full('b', 10));
    *b->receipt = true;
    p.begin();
    CHECK(pen.work_id() == id('b'));
    p.scrub(10);
    REQUIRE_FALSE(p.history.cursor().live);
    p.history.append_view(group.scores.catalog, 14, scores('c', 'a', 14));
    cb::DataSources sources;
    REQUIRE(sources.set(cb::CatalogKind::live, std::make_shared<exemplar_test::SyntheticMnistLiveSource>()));
    cb::ChainContext held_at_reply{nullptr, &p.history, 14, false};
    const auto pending = cb::panel_generation(p.bp, group.evidence, sources, &held_at_reply);
    *child->receipt = true;
    p.begin();
    CHECK(cb::panel_generation(p.bp, group.evidence, sources, &held_at_reply) != pending);
    CHECK(p.input(group.evidence).props["stroke"]["missing"] == true);
    CHECK_FALSE(pen.submit(group.evidence));
    p.scrub(14);
    auto held = p.input(group.evidence);
    REQUIRE(held.raw_sources.count("eval_reply"));
    CHECK(held.raw_sources.at("eval_result").step == 10);
    CHECK(held.raw_sources.at("eval_reply").step == 14);
    CHECK(held.bound_sources.front().parent_evaluation == id('a'));
    CHECK_FALSE(held.props["stroke"].contains("work"));
    p.edit('d', 0.75f);
    REQUIRE(pen.follow.size() == 1);
    CHECK_FALSE(pen.submit(group.pad));
    CHECK_FALSE(pen.submit(group.evidence));
    auto cursor = p.history.cursor();
    cursor.live = true;
    p.history.set_cursor(cursor);
    pen.accept_input(true);
    CHECK_FALSE(pen.submit(group.pad));
    p.begin();
    auto restored = p.input(group.pad);
    CHECK(restored.props["stroke"]["pixels"][0] == 0.75);
    CHECK(restored.props["stroke"]["revision"] == 3);
    CHECK(restored.props["stroke"]["request_full"] == true);
    evidence = p.input(group.evidence);
    CHECK(evidence.props["stroke"]["work"]["id"] == id('b'));
    CHECK(evidence.props["stroke"]["work"]["values"][0] == 1);
    CHECK(evidence.raw_sources.at("eval_reply").step == 14);
    out.state_writes = {{"square_size", 3.0}};
    pen.intake(evidence, out, -1);
    REQUIRE(pen.writes.size() == 1);
    p.begin(3);
    CHECK(p.input(group.evidence).props["stroke"]["work"]["id"] == id('b'));
}

TEST_CASE("Stroke Evidence keeps same-gesture replies eligible and drops replies superseded by Center") {
    Pen p;
    auto& pen = *p.control;
    const auto& group = p.group;
    Controller::Placements places;
    auto request_scores = [&](char name, char parent) {
        UiPanelDrawOutput out;
        out.commands = {Pen::request(name, parent)};
        pen.intake(p.input(group.evidence), out, -1);
        auto request = pen.submit(group.evidence);
        REQUIRE(request);
        return request;
    };
    auto retained = [&](int step) {
        History reopened(group, p.history);
        reopened.refresh(group);
        return reopened.at(step);
    };

    p.begin();
    p.edit('a', 0.25f);
    pen.accept_input(false);
    auto a = pen.submit(group.pad);
    REQUIRE(a);
    p.history.append_view(group.full.catalog, 10, full('a', 10));
    *a->receipt = true;
    p.begin();
    auto c = request_scores('c', 'a');
    p.history.append_view(group.scores.catalog, 14, scores('c', 'a', 14));
    *c->receipt = true;
    p.begin();

    SUBCASE("Newer ink in the same gesture keeps the completed segment") {
        p.edit('b', 0.5f);
        pen.accept_input(false);
        pen.stage(places);
        const auto pair = retained(14);
        REQUIRE(pair);
        CHECK(pair->scores.id == id('c'));
    }
    SUBCASE("Center suppresses the completed segment before the display vote") {
        p.edit('b', 0.5f, "center", 0);
        pen.accept_input(false);
        pen.stage(places);
        CHECK(p.input(group.evidence).raw_sources.empty());
        CHECK_FALSE(retained(14));

        p.begin();
        auto b = pen.submit(group.pad);
        REQUIRE(b);
        p.history.append_view(group.full.catalog, 16, full('b', 16));
        *b->receipt = true;
        p.begin();
        auto d = request_scores('d', 'b');
        p.history.append_view(group.scores.catalog, 18, scores('d', 'b', 18));
        *d->receipt = true;
        p.begin();
        pen.stage(places);
        const auto pair = retained(18);
        REQUIRE(pair);
        CHECK(pair->scores.id == id('d'));
    }
}

TEST_CASE("Stroke Evidence keeps an empty accepted history across retirement and a run switch") {
    Pen p;
    const auto& group = p.group;
    auto& history = p.history;
    history.select_run("R");
    p.begin();
    p.edit('a', 0.25f);
    p.control->accept_input(false);
    auto parent = p.control->submit(group.pad);
    REQUIRE(parent);
    history.append_view(group.full.catalog, 10, full('a', 10));
    SUBCASE("Only the full request left the controller") {
        history.append_view(group.scores.catalog, 14, scores('c', 'a', 14));
    }
    SUBCASE("The scores arrived without a terminal receipt") {
        *parent->receipt = true;
        p.begin();
        UiPanelDrawOutput out;
        auto child = Pen::request('c', 'a');
        child.evaluation_run = "R";
        out.commands.push_back(child);
        p.control->intake(p.input(group.evidence), out, -1);
        REQUIRE(p.control->submit(group.evidence));
        history.append_view(group.scores.catalog, 14, scores('c', 'a', 14));
    }
    history.select_run("S");
    p.control.reset();
    history.append_view(group.full.catalog, 10, full('b', 10));
    history.append_view(group.scores.catalog, 14, scores('d', 'b', 14));
    p.control.emplace(group, history);
    p.begin();
    CHECK(p.input(group.evidence).bound_sources.front().evaluation_id == id('d'));
    history.select_run("R");
    p.control.emplace(group, history);
    REQUIRE(history.evaluation_at(group.scores.catalog, 14));
    p.begin();
    CHECK(p.input(group.evidence).raw_sources.empty());
    history.append_view(group.scores.catalog, 14, scores('c', 'a', 14));
    p.scrub(14);
    CHECK(p.input(group.evidence).raw_sources.empty());
    CHECK(p.input(group.evidence).props["stroke"]["missing"] == true);
}

TEST_CASE("Stroke Evidence accepts integral controls once and keeps viewer actions local") {
    Pen p;
    auto& pen = *p.control;
    p.begin();
    auto viewer = p.input(p.group.evidence, true, true);
    UiPanelDrawOutput out;
    out.state_writes = {{"target_class", 3.0}, {"square_size", 1.0}};
    out.commands = {Pen::request('c', 'a')};
    pen.intake(viewer, out, -1);
    CHECK(out.state_writes.empty());
    CHECK(out.commands.empty());
    CHECK(pen.writes.empty());
    CHECK_FALSE(pen.submit(p.group.evidence));
    p.begin();
    CHECK(p.input(p.group.evidence, true, true).states["target_class"] == 3);
    out.state_writes = {{"target_class", -1.0}, {"square_size", 5.0}, {"target_class", 1.5}};
    pen.intake(p.input(p.group.evidence), out, -1);
    REQUIRE(pen.writes.size() == 2);
    CHECK(pen.writes.front().value == -1);
    CHECK(pen.writes.back().value == 5);
    CHECK(pen.invalidated);
    p.begin(5);
    CHECK(pen.writes.empty());
}

TEST_CASE("Stroke Evidence stops the progress bar when only the stopped panel needs scores") {
    Pen p;
    auto& pen = *p.control;
    pen.begin(nullptr, 6, true, false, true, 0);
    p.edit('a', 0.25f);
    pen.accept_input(false);
    const auto parent = pen.submit(p.group.pad);
    REQUIRE(parent);
    CHECK(pen.updating());
    p.history.append_view(p.group.full.catalog, 10, full('a', 10));
    *parent->receipt = true;
    pen.begin(nullptr, 6, true, false, true, 0);
    CHECK_FALSE(p.input(p.group.pad).props["stroke"]["updating"].get<bool>());
    CHECK_FALSE(p.input(p.group.evidence).props["stroke"].contains("work"));
    p.begin();
    CHECK(pen.updating());
    CHECK(p.input(p.group.evidence).props["stroke"]["work"]["id"] == id('a'));
}

TEST_CASE("Stroke Evidence drops superseded scores and a held edit after a second scrub") {
    Pen p;
    auto& pen = *p.control;
    p.begin();
    p.edit('a', 0.25f);
    pen.accept_input(false);
    auto a = pen.submit(p.group.pad);
    REQUIRE(a);
    p.history.append_view(p.group.full.catalog, 10, full('a', 10));
    *a->receipt = true;
    p.begin();
    UiPanelDrawOutput out;
    out.commands = {Pen::request('c', 'a')};
    pen.intake(p.input(p.group.evidence), out, -1);
    auto c = pen.submit(p.group.evidence);
    REQUIRE(c);
    out.state_writes = {{"square_size", 3.0}};
    pen.intake(p.input(p.group.evidence), out, -1);
    p.history.append_view(p.group.scores.catalog, 14, scores('c', 'a', 14));
    *c->receipt = true;
    p.begin(3);
    const auto evidence = p.input(p.group.evidence);
    CHECK(evidence.raw_sources.empty());
    CHECK(evidence.props.at("stroke").at("work").at("size") == 3);
    p.scrub(10);
    p.edit('b', 0.5f);
    REQUIRE_FALSE(pen.follow.empty());
    p.scrub(14);
    CHECK(pen.follow.empty());
    pen.accept_input(false);
    CHECK(p.input(p.group.pad).props["stroke"]["pixels"][0] == 0.25);
    CHECK(p.input(p.group.evidence).raw_sources.empty());
    CHECK_FALSE(pen.submit(p.group.pad));
    CHECK_FALSE(pen.submit(p.group.evidence));
}

struct Surface {
    UiPieceContextScope restore;

    Surface() {
        ImGui::SetCurrentContext(ImGui::CreateContext());
        ImPlot::SetCurrentContext(ImPlot::CreateContext());
        ImPlot3D::SetCurrentContext(ImPlot3D::CreateContext());
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {520, 320};
        io.DeltaTime = 1.0f / 60.0f;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
    }
    ~Surface() {
        ImPlot3D::DestroyContext();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }

    template<class Draw>
    bool frame(Draw draw) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("Pen", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        const bool done = draw();
        ImGui::End();
        ImGui::Render();
        for (auto* t : ImGui::GetPlatformIO().Textures) {
            if (t->Status == ImTextureStatus_WantCreate || t->Status == ImTextureStatus_WantUpdates) {
                t->SetTexID(reinterpret_cast<ImTextureID>(t));
                t->SetStatus(ImTextureStatus_OK);
            } else if (t->Status == ImTextureStatus_WantDestroy) {
                t->SetTexID(ImTextureID_Invalid);
                t->SetStatus(ImTextureStatus_Destroyed);
            }
        }
        return done;
    }

    template<class Draw>
    void until(Draw draw) {
        // Same hang guard as the native private-context fixture. Readiness
        // comes from the uploads and worker output, independent of frame time.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            if (frame(draw)) return;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        FAIL("The live panels did not reach the requested state");
    }

    static bool drew(ImU32 color, float left = 0) {
        for (const auto* list : ImGui::GetDrawData()->CmdLists)
            for (const auto& vertex : list->VtxBuffer)
                if (vertex.col == color && vertex.pos.x >= left) return true;
        return false;
    }
};

TEST_CASE("Live Stroke Evidence shares the watch refusal and recovery with the viewer snapshot") {
    auto opened = exemplar_test::open_test_session(blueprint_test::fresh_dir("stroke-watch-notice"), true);
    auto& session = *opened;
    exemplar_test::invoke_ok(session, "blueprint.new");
    exemplar_test::invoke_ok(session, "blueprint.set_text", {{"text", instrument_text()}});
    auto document = session.displayed_open_blueprint();
    REQUIRE(document);
    auto& history = session.history();
    history.select_run("run");
    auto& sources = session.data_sources();
    caliper_host::LiveCatalog::Options catalog_options;
    catalog_options.history = &history;
    auto catalog = std::make_shared<caliper_host::LiveCatalog>(catalog_options);
    REQUIRE(sources.set(cb::CatalogKind::live, catalog));
    caliper_live::Retention sink;
    catalog->connect_evaluations(sink, history.run());
    using Signal = RoutedPen::Signal;
    sink.evaluation({Signal::Connection, 9, {}, 0, 0, true});

    Surface surface;
    ImGui::GetIO().DisplaySize = {2400, 1300};
    caliper_host::SessionPanelSource source(session);
    caliper_host::BlueprintTextures textures;
    caliper_host::BlueprintRuntime runtime(textures, true);
    runtime.set_isolated(CALIPER_EXAMPLES_DIR "/mnist", true);
    runtime.set_instrument_state(&session.values(), &history);
    runtime.set_source(&source);
    runtime.set_blueprint(document->blueprint);
    auto draw = [&] {
        surface.frame([&] {
            runtime.draw(ImRect({0, 0}, ImGui::GetIO().DisplaySize), {});
            return true;
        });
    };
    draw();
    auto* pen = runtime.stroke_controller();
    REQUIRE(pen);
    REQUIRE(pen->bindings.combined);
    const auto& pad = pen->bindings.pad;
    auto edit = [&](char evaluation, float ink) {
        UiFrameInput frame;
        frame.panel_id = pad;
        frame.run = history.run();
        frame.cursor.live = history.cursor().live;
        frame.can_evaluate = true;
        pen->prepare(frame, false);
        Pen::edit(*pen, frame, evaluation, ink);
        pen->accept_input(false);
    };
    edit('a', .25f);
    auto request = pen->submit(pad);
    REQUIRE(request);
    cb::CommandInvocation inv;
    inv.name = request->command.name;
    inv.args = request->command.args;
    inv.source_panel = pad;
    inv.evaluation_run = request->command.evaluation_run;
    inv.evaluation_owner = document->blueprint.evaluation_owner;
    inv.evaluation_id = request->command.evaluation_id;
    inv.evaluation_attachment = "session/9";
    const auto lane = "eval.own1." + cb::evaluation_lane(inv.evaluation_owner, "", false);
    auto watch = cb::watch_evaluation(&sources, inv);
    REQUIRE(watch);
    pen->admitted(watch);
    auto wire = sink.evaluation_control(lane, inv.evaluation_id);
    REQUIRE(wire);
    REQUIRE(wire->issue(9, 42, [] { return true; }));
    sink.evaluation({Signal::Pending, 9, lane, 1, 4});
    sink.evaluation({Signal::Open, 9, lane, 1, 4});
    wire->finish(true, {});
    CHECK_FALSE(advance_evaluation(inv, request->receipt, cb::CommandResult::success("", json::object())));
    sink.evaluation({Signal::Removed, 9, lane, 1, 4});

    const std::string sibling = "conv_layers";
    const std::string sibling_problem = "No script is attached.";
    runtime.note_command_result(sibling, "run.set_param", cb::CommandResult::failure(
        "", cb::Error("run.not_attached", sibling_problem, sibling)), runtime.blueprint_generation());
    session.set_page_notices([&runtime] {
        std::map<std::string, cb::SnapshotNotice> notices;
        for (const auto& [panel, refusal] : runtime.command_refusals()) notices[panel] = {refusal.first, refusal.second};
        return notices;
    });
    auto snapshot = [&] {
        cb::CommandInvocation get;
        get.name = "page.snapshot";
        get.origin = cb::CommandOrigin::viewer;
        const auto result = session.invoke(std::move(get));
        REQUIRE_MESSAGE(result.ok, result.error.message);
        auto decoded = cb::page_snapshot_from_json(cb::command_result_value(result));
        REQUIRE_MESSAGE(decoded.ok(), decoded.why);
        REQUIRE(decoded.snapshot.frame);
        return std::move(decoded.snapshot);
    };

    draw();
    const auto refused = snapshot();
    REQUIRE(refused.frame->notices.count(pad) == 1);
    CHECK(refused.frame->notices.at(pad).command == "run.eval");
    const std::string problem = "The evaluation subscription ended.";
    CHECK(refused.frame->notices.at(pad).error.message == problem);
    CHECK(runtime.panel_notice(pad) == "run.eval was refused  " + problem);

    SUBCASE("A snapshot precedes the first draw of another run") {
        history.select_run("replacement");
        CHECK(snapshot().frame->notices.empty());
        session.set_page_notices(nullptr);
        return;
    }
    SUBCASE("A new edit clears the refusal") {
        edit('b', .5f);
    }
    SUBCASE("A replacement subscription clears the refusal") {
        sink.evaluation({Signal::Pending, 9, lane, 2, 5});
        sink.evaluation({Signal::Open, 9, lane, 2, 5});
    }
    draw();
    const auto cleared = snapshot();
    CHECK(cleared.frame_version != refused.frame_version);
    CHECK(cleared.frame->notices.count(pad) == 0);
    CHECK(runtime.panel_notice(pad).empty());
    REQUIRE(cleared.frame->notices.count(sibling) == 1);
    CHECK(cleared.frame->notices.at(sibling).error.message == sibling_problem);
    session.set_page_notices(nullptr);
}

TEST_CASE("Stroke Evidence drains a pending scores refresh across Stamp and a catalog revision") {
    using Runtime = caliper_host::BlueprintRuntime;
    struct Source final : caliper_host::BlueprintPanelSource {
        std::uint64_t rev = 1;
        std::uint64_t revision() const override { return rev; }
        cb::PanelData resolve(const cb::blueprint::Blueprint&, std::string_view panel) override {
            // Independent panel data disagrees with every accepted pair.
            auto raw = blueprint_test::f32("eval_result", "eval_result", {1, 795}, std::vector<float>(795));
            raw.snapshot_step = 1;
            return blueprint_test::data({raw}, cb::blueprint::Primitive::ui, std::string(panel));
        }
    } source;
    ScopedLiveWaitClock wait;
    Surface surface;
    ImGui::GetIO().DisplaySize = {2400, 1300};
    const auto bp = instrument();
    const auto group = Bindings::from(bp).value();
    cb::StepHistory history;
    history.select_run("mnist");
    history.configure(bp);
    cb::ValueStore values;
    values.reset(bp);
    caliper_host::BlueprintTextures textures;
    Runtime runtime(textures, true);
    runtime.set_isolated(CALIPER_EXAMPLES_DIR "/mnist", true);
    runtime.set_instrument_state(&values, &history);
    runtime.set_source(&source);
    runtime.set_blueprint(bp);
    std::vector<std::string> order;
    runtime.set_reserve([&](const auto& panel) {
        order.push_back(panel.id);
        return 0.0f;
    });
    auto state = [&](const char* key) {
        cb::blueprint::Reference ref;
        ref.kind = cb::blueprint::Reference::Kind::state;
        ref.target = key;
        return values.value(ref);
    };
    auto draw = [&] {
        order.clear();
        runtime.draw(ImRect({0, 0}, ImGui::GetIO().DisplaySize), {});
        return runtime.take_ui_commands();
    };
    auto until = [&](const std::string& phase, auto ready) {
        INFO("Stamp phase ", phase, ", target=", state("target_class").dump(),
             ", square=", state("square_size").dump(), ", updating=", state("draw_updating").dump(),
             ", left down=", ImGui::GetIO().MouseDown[ImGuiMouseButton_Left]);
        surface.until(ready);
    };
    auto request = [&](const std::string& panel) {
        std::vector<Runtime::UiPanelCommand> commands;
        until("request from " + panel, [&] {
            commands = draw();
            return !commands.empty();
        });
        REQUIRE(commands.size() == 1);
        REQUIRE(commands.front().panel_id == panel);
        REQUIRE(commands.front().receipt);
        REQUIRE(commands.front().command.name == "run.eval");
        return std::move(commands.front());
    };
    auto stamp = [&](int digit, int step) {
        INFO("Stamp digit=", digit, ", reply step=", step);
        REQUIRE(values.set_state("stamp_digit", digit, "test", cb::CommandOrigin::ui, nullptr).ok());
        auto pad = request(group.pad);
        const auto& bytes = *pad.command.buffers.at("values");
        std::vector<float> input(784);
        REQUIRE(bytes.size() == input.size() * sizeof(float));
        std::memcpy(input.data(), bytes.data(), bytes.size());
        history.append_view(group.full.catalog, step, full(pad.command.evaluation_id, step, 0.5f, input));
        *pad.receipt = true;
        return pad.command.evaluation_id;
    };
    auto reply = [&](const Runtime::UiPanelCommand& child, int step) {
        const auto& cmd = child.command;
        history.append_view(group.scores.catalog, step,
            scores(cmd.evaluation_id, cmd.parent_evaluation, step,
                   cmd.args.at("expand").at("occlude").at("size").get<int>(), -3.0f, cmd.args.at("tag").get<float>()));
        *child.receipt = true;
    };
    auto shown = [&](int step) {
        for (const auto& panel : bp.panels) {
            const auto out = runtime.ui_panel_output(panel.id);
            REQUIRE(out);
            REQUIRE_MESSAGE(out->error.ok(), out->error.message);
            CHECK(out->shown_step == step);
        }
    };
    auto visible = [&](const Runtime::UiPanelCommand& child) {
        for (const auto& panel : bp.panels) {
            const auto* host = runtime.ui_panel_host(panel.id);
            REQUIRE(host);
            const auto* frame = UiLivePanel::linked_frame(*host, ImGui::GetFrameCount());
            REQUIRE(frame);
            CHECK(frame->props.contains("stroke"));
            CHECK_FALSE(frame->tensors.count("eval_result"));
            for (const auto& slot : panel.bind) {
                if (slot.first == "conv1_filters") continue;
                const auto& sources = frame->bound_sources;
                const auto binding = std::find_if(sources.begin(), sources.end(),
                    [&](const auto& item) { return item.slot == slot.first; });
                REQUIRE(binding != sources.end());
                CHECK(frame->raw_sources.at(slot.first).step == binding->step);
                if (slot.first == "eval_reply") {
                    CHECK(binding->evaluation_id == child.command.evaluation_id);
                    CHECK(binding->parent_evaluation == child.command.parent_evaluation);
                } else CHECK(binding->evaluation_id == child.command.parent_evaluation);
            }
        }
    };
    auto press_segment = [&](const std::string& panel, const char* label, float position) {
        const auto out = runtime.ui_panel_output(panel);
        REQUIRE(out);
        const auto widget = std::find_if(out->widgets.begin(), out->widgets.end(),
            [&](const auto& item) { return item.label == label; });
        REQUIRE(widget != out->widgets.end());
        const auto& r = widget->rect;
        ImGui::GetIO().AddMousePosEvent(r[0] + position * r[2], r[1] + r[3] / 2);
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    };
    auto settle = [&](int step) {
        until("settle step " + std::to_string(step), [&] {
            REQUIRE(draw().empty());
            return state("draw_updating") == false;
        });
        shown(step);
    };

    const auto a = stamp(7, 13);
    auto first = request(group.evidence);
    REQUIRE(first.command.parent_evaluation == a);
    reply(first, 13);
    settle(13);
    visible(first);

    // A panel without a replay can queue a popup dismissal while the first
    // vote waits for uploads. Service priority work before measuring overlap.
    auto idle = [&] {
        if (UiPieceInput::has_pending_input(*ImGui::GetCurrentContext(), /*include_queued_batches=*/true)) return false;
        for (const auto& panel : bp.panels) {
            const auto* host = runtime.ui_panel_host(panel.id);
            REQUIRE(host);
            if (host->busy() || host->has_ready_live_frame()) return false;
        }
        return true;
    };
    int waits = 0;
    auto check_wait = [&](auto remaining) {
        ++waits;
        const auto ms = std::chrono::duration<double, std::milli>(remaining).count();
        CHECK(ms == doctest::Approx(limits::kQualityFrameMs));
        // The four kicks reserve their bands before the pad enters the first draw.
        REQUIRE(order.size() == bp.panels.size());
        CHECK(order.back() == group.pad);
        CHECK(runtime.last_draw_links().panel_rects.empty());
        for (const auto& panel : bp.panels) {
            CAPTURE(panel.id);
            const auto* host = runtime.ui_panel_host(panel.id);
            REQUIRE(host);
            CHECK((host->busy() || host->has_ready_live_frame()));
        }
        wait.advance(remaining);
        return false;
    };
    // This surface draws the runtime once per frame. Check each measured
    // job when it publishes, even if its first display pass replays old pixels.
    std::uint64_t warm_frame = 0;
    std::set<std::string> published;
    until("warm publication", [&] {
        if (!warm_frame && idle()) {
            warm_frame = static_cast<std::uint64_t>(ImGui::GetFrameCount());
            wait.clock.on_await = check_wait;
        }
        REQUIRE(draw().empty());
        wait.clock.on_await = nullptr;
        visible(first);
        if (!warm_frame) return false;
        for (const auto& panel : bp.panels) {
            if (published.count(panel.id)) continue;
            CAPTURE(panel.id);
            const auto out = runtime.ui_panel_output(panel.id);
            REQUIRE(out);
            if (!out->published) continue;
            const auto* host = runtime.ui_panel_host(panel.id);
            CHECK(UiLivePanel::linked_frame(*host, ImGui::GetFrameCount())->frame == warm_frame);
            published.insert(panel.id);
        }
        return published.size() == bp.panels.size();
    });
    CHECK(waits == 1);

    auto pin = [&](int target) {
        REQUIRE(values.set_state("target_class", target, "test", cb::CommandOrigin::ui, nullptr).ok());
    };
    const cb::blueprint::Reference target_class{cb::blueprint::Reference::Kind::state, "target_class", {}, {}, {}};
    auto await_pin = [&](int target) {
        const auto version = values.version(target_class);
        until("visible pin " + std::to_string(target), [&] {
            REQUIRE(draw().empty());
            REQUIRE(state("target_class") == target);
            const auto* host = runtime.ui_panel_host(group.evidence);
            const auto* frame = UiLivePanel::linked_frame(*host, ImGui::GetFrameCount());
            // A held map can stay visible, but a stale click must never publish its map.
            const bool current = frame && frame->states.at("target_class") == target &&
                                 frame->props.at("stroke").at("target_version") == version;
            if (runtime.ui_panel_output(group.evidence)->published) CHECK(current);
            return current && idle();
        });
    };
    auto click_pin = [&](int target) {
        press_segment(group.evidence, "bars", (target + 0.5f) / 10);
        until("bar press on " + std::to_string(target), [&] {
            REQUIRE(draw().empty());
            REQUIRE(state("target_class") == target);
            const auto& input = runtime.ui_panel_host(group.evidence)->piece_input();
            REQUIRE(input.owns_body_button(*ImGui::GetCurrentContext(), ImGuiMouseButton_Left));
            return runtime.ui_panel_output(group.evidence)->published && !input.pending_action();
        });
        // The canvas reports a click on release. This is the draw that can change the pin.
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    };
    pin(3);
    await_pin(3);
    for (int newer : {3, 7}) {
        CAPTURE(newer);
        click_pin(3);
        wait.clock.on_await = [](auto) { return false; };
        until("delayed bar release", [&] {
            REQUIRE(draw().empty());
            CHECK(state("target_class") == 3);
            CHECK_FALSE(runtime.ui_panel_output(group.evidence)->published);
            return true;
        });
        wait.clock.on_await = nullptr;
        pin(7);
        if (newer == 3) pin(3);  // A later edit can restore the same value.
        await_pin(newer);
    }
    // A fresh click on the new pin still returns to the prediction.
    click_pin(7);
    until("fresh unpin", [&] {
        REQUIRE(draw().empty());
        return state("target_class") == -1;
    });
    await_pin(-1);
    visible(first);

    history.append_view("live:conv1.filters", 25,
                        blueprint_test::f32("", "", {32, 1, 3, 3}, std::vector<float>(32 * 9)).tensor);
    auto refresh = request(group.evidence);
    REQUIRE(refresh.command.parent_evaluation == a);
    const auto generation = runtime.blueprint_generation();
    cb::CommandInvocation poll;
    poll.source_panel = group.evidence;
    poll.evaluation_owner = bp.evaluation_owner;
    poll.evaluation_run = refresh.command.evaluation_run;
    poll.args = {{"request_id", 1}};
    auto disposition = [&] { return Controller::command_state(runtime, poll, refresh.receipt, generation); };
    REQUIRE(disposition() == CommandState::current);
    CHECK(Controller::command_state(runtime, poll, {}, generation) == CommandState::current);
    CHECK(Controller::command_state(runtime, poll, first.receipt, generation) == CommandState::retired);
    for (auto field : {&cb::CommandInvocation::evaluation_owner, &cb::CommandInvocation::evaluation_run,
                       &cb::CommandInvocation::evaluation_attachment, &cb::CommandInvocation::source_panel}) {
        auto other = poll;
        other.*field = "other";
        CHECK(Controller::command_state(runtime, other, refresh.receipt, generation) == CommandState::retired);
    }

    const auto b = stamp(0, 25);
    REQUIRE(b != a);
    REQUIRE(disposition() == CommandState::drain);
    // The page polls before draw. The next draw accepts B and observes a new catalog revision.
    ++source.rev;
    until("catalog revision", [&] {
        REQUIRE(draw().empty());
        return true;
    });
    REQUIRE(runtime.blueprint_generation() != generation);
    REQUIRE(state("draw_evaluation") == b);
    CHECK(state("draw_updating") == true);
    shown(13);
    CHECK(Controller::command_state(runtime, poll, {}, generation) == CommandState::retired);
    REQUIRE(disposition() == CommandState::drain);
    REQUIRE_FALSE(refresh.receipt->has_value());
    reply(refresh, 25);
    auto replacement = request(group.evidence);
    CHECK(disposition() == CommandState::retired);
    REQUIRE(replacement.command.parent_evaluation == b);
    CHECK(state("draw_updating") == true);
    shown(13);
    // A priority press on the selected Draw tool must use A, even before
    // any sibling has an anchor. Its no-op release lets B through.
    press_segment(group.pad, "##tool", 0.25f);
    reply(replacement, 25);
    until("Draw press", [&] {
        REQUIRE(draw().empty());
        REQUIRE_FALSE(order.empty());
        CHECK(order.front() == group.pad);
        visible(first);
        return true;
    });
    ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    settle(25);
    visible(replacement);

    // Release Square over the visible controls on the frame a refresh arrives.
    // Only the replacement request may leave the evidence lane.
    history.append_view("live:conv1.filters", 26,
                        blueprint_test::f32("", "", {32, 1, 3, 3}, std::vector<float>(32 * 9)).tensor);
    auto old_size = request(group.evidence);
    press_segment(group.evidence, "Square", 3.0f / 8.0f);
    until("Square press", [&] {
        REQUIRE(draw().empty());
        visible(replacement);
        return runtime.ui_panel_output(group.evidence)->published &&
               !runtime.ui_panel_host(group.evidence)->piece_input().pending_action();
    });
    reply(old_size, 26);
    ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    auto retained = [&](const Runtime::UiPanelCommand& expected) {
        History reopened(group, history);
        reopened.refresh(group);
        const auto pair = reopened.at(26);
        REQUIRE(pair);
        CHECK(pair->scores.id == expected.command.evaluation_id);
    };
    SUBCASE("Square release with the normal service budget") {}
    SUBCASE("Square release still with the worker at the first vote") {
        wait.clock.on_await = [](auto) { return false; };
        until("delayed Square release", [&] {
            REQUIRE(draw().empty());
            CHECK(state("square_size") == 6);
            retained(replacement);
            return true;
        });
        wait.clock.on_await = nullptr;
    }
    until("Square change", [&] {
        REQUIRE(draw().empty());
        visible(replacement);
        retained(replacement);
        return state("square_size") == 3;
    });
    auto resized = request(group.evidence);
    REQUIRE(resized.receipt != old_size.receipt);
    CHECK(resized.command.parent_evaluation == b);
    CHECK(resized.command.args.at("expand").at("occlude").at("size") == 3);
    visible(replacement);
    auto cursor = history.cursor();
    cursor.live = false;
    cursor.step = 26;
    REQUIRE(history.set_cursor(cursor).step == 26);
    settle(25);
    visible(replacement);
    cursor.live = true;
    history.set_cursor(cursor);
    reply(resized, 26);
    until("resized result", [&] {
        REQUIRE(draw().empty());
        if (state("draw_updating") == true) {
            visible(replacement);
            return false;
        }
        visible(resized);
        retained(resized);
        for (const auto& panel : bp.panels) CHECK(runtime.ui_panel_output(panel.id)->published);
        return true;
    });

    const auto refusal_generation = runtime.blueprint_generation();
    const auto refusal = cb::CommandResult::failure("", cb::Error("run.not_attached", "No script is attached.", ""));
    runtime.note_command_result(group.pad, "run.eval", refusal, refusal_generation);
    runtime.note_command_result(group.evidence, "run.eval", refusal, refusal_generation);
    runtime.note_command_result("conv_layers", "run.eval", refusal, refusal_generation);
    REQUIRE(runtime.command_refusals().size() == 3);

    runtime.set_instrument_state(&values, nullptr);
    const auto refusals = runtime.command_refusals();
    CHECK(refusals.count(group.pad) == 0);
    CHECK(refusals.count(group.evidence) == 0);
    CHECK(refusals.count("conv_layers") == 1);
}

TEST_CASE("Stroke Evidence changes Square on a retained pair before the first pad edit") {
    Surface surface;
    Pen p;
    auto& pen = *p.control;
    const auto& group = p.group;
    p.history.select_run("R");
    p.history.retain_depths(cb::requested_depths(p.bp));
    std::vector<float> input(784, -0.375f);
    input[29] = 1.25f;
    p.history.append_view(group.full.catalog, 10, full('b', 10, false, input));
    p.history.append_view(group.scores.catalog, 14, scores('c', 'b', 14));

    UiPanelHost host{UiPanelHost::Mode::Live};
    std::ifstream file(CALIPER_EXAMPLES_DIR "/mnist/pieces/stroke_evidence/2/ui.luau");
    REQUIRE(file.good());
    host.set_piece(group.evidence, "evidence",
                   std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()));
    // Call display outside assertion expressions so a fatal failure aborts the case.
    auto display = [&](int square, int step) {
        INFO("Square display size=", square, ", step=", step);
        surface.until([&] {
            p.begin(square);
            auto frame = p.input(group.evidence);
            frame.states["square_size"] = square;
            frame.frame = ImGui::GetFrameCount();
            Controller::Placements places;
            auto& place = places[group.evidence];
            place.current = pen.current;
            place.intake = [&](const auto& in, auto& out) { pen.intake(in, out, -1); };
            auto out = UiLivePanel::draw_linked(host, {12, 12}, {500, 305}, frame, {}, place);
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            pen.stage(places);
            place.commit(out, frame);
            if (!out.published) return false;
            CHECK(out.shown_step == step);
            return true;
        });
        CHECK_FALSE(pen.submit(group.pad));
        return pen.submit(group.evidence);
    };

    const auto initial_request = display(6, 14);
    CHECK_FALSE(initial_request);
    CHECK_FALSE(pen.updating());
    auto visible = p.input(group.evidence, true);
    CHECK_FALSE(visible.props["stroke"].contains("work"));
    CHECK(visible.bound_sources.front().evaluation_id == id('c'));
    UiPanelDrawOutput change;
    change.state_writes = {{"square_size", 3.0}};
    pen.intake(visible, change, -1);
    REQUIRE(pen.writes.size() == 1);
    CHECK_FALSE(pen.submit(group.evidence));
    auto request = display(3, 14);
    REQUIRE(request);
    const auto& cmd = request->command;
    CHECK(cmd.parent_evaluation == id('b'));
    CHECK(cmd.args.at("reply") == "scores");
    CHECK(cmd.args.at("expand").at("occlude").at("size") == 3);
    const auto& bytes = *cmd.buffers.at("values");
    REQUIRE(bytes.size() == input.size() * sizeof(float));
    CHECK(std::memcmp(bytes.data(), input.data(), bytes.size()) == 0);
    const auto pad = p.input(group.pad).props.at("stroke");
    CHECK(pad.at("revision") == 0);
    CHECK(pad.at("pixels").get<std::vector<float>>() == std::vector<float>(784));
    CHECK(pad.at("request_full") == false);

    SUBCASE("A tab closes before the first poll of a same-step Square reply") {
        const auto next = scores(cmd.evaluation_id, id('b'), 14, 3, -3.0f, cmd.args.at("tag").get<float>());
        p.history.append_view(group.scores.catalog, 18, next);
        REQUIRE_FALSE(request->receipt->has_value());
        const auto raw = p.history.evaluation_at(group.scores.catalog, 14);
        REQUIRE(raw);
        REQUIRE(raw->frame.data() == next.data());
        p.control.reset();
        p.history.configure({}, "other");
        *request->receipt = true;
        p.history.configure(p.bp, "stroke_evidence");
        p.control.emplace(group, p.history);
        auto check = [&] {
            p.begin(3);
            auto frame = p.input(group.evidence);
            REQUIRE(frame.bound_sources.size() == 2);
            CHECK(frame.bound_sources.front().evaluation_id == id('c'));
            CHECK(frame.bound_sources.front().parent_evaluation == id('b'));
            CHECK(frame.bound_sources.back().evaluation_id == id('b'));
            const auto& row = frame.raw_sources.at("eval_result");
            CHECK(row.step == 10);
            CHECK(std::memcmp(row.data + sizeof(float), input.data(), bytes.size()) == 0);
            const auto& table = frame.raw_sources.at("eval_reply");
            CHECK(table.step == 14);
            CHECK(table.shape.front() == 1 + 23 * 23);
            CHECK_FALSE(frame.props["stroke"].contains("work"));
            CHECK_FALSE(p.control->updating());
            CHECK_FALSE(p.control->submit(group.pad));
            CHECK_FALSE(p.control->submit(group.evidence));
        };
        check();
        p.history.append_view(group.scores.catalog, 20, next);
        auto cursor = p.history.cursor();
        cursor.live = false;
        cursor.step = 14;
        REQUIRE(p.history.set_cursor(cursor).step == 14);
        check();
        cursor.step = 10;
        REQUIRE(p.history.set_cursor(cursor).step == 10);
        p.begin(3);
        CHECK(p.input(group.evidence).props["stroke"]["missing"] == true);
    }
    SUBCASE("A second Square change supersedes a same-step reply at intake") {
        p.history.append_view(group.scores.catalog, 14,
            scores(cmd.evaluation_id, id('b'), 14, 3, -3.0f, cmd.args.at("tag").get<float>()));
        *request->receipt = true;
        p.begin(3);
        auto release = p.input(group.evidence, true);
        release.states["square_size"] = 3;
        change.state_writes = {{"square_size", 5.0}};
        pen.intake(release, change, -1);
        REQUIRE(pen.writes.size() == 1);
        Controller::Placements places;
        pen.stage(places);
        History reopened(group, p.history);
        reopened.refresh(group);
        const auto pair = reopened.at(14);
        REQUIRE(pair);
        CHECK(pair->scores.id == id('c'));
    }
    SUBCASE("An accepted refresh survives a later packet") {
        // Only the new map has a low cell. The old map and its scale are flat.
        std::uint32_t low = 0;
        REQUIRE(evaluate_ui_colormap("viridis", 0.0, &low));
        p.history.append_view(group.scores.catalog, 18, scores(cmd.evaluation_id, id('b'), 18, 3, -3.0f));
        const auto unaccepted_request = display(3, 14);
        CHECK_FALSE(unaccepted_request);
        CHECK_FALSE(surface.drew(low));
        CHECK(pen.updating());
        CHECK(p.input(group.evidence, true).bound_sources.front().evaluation_id == id('c'));
        *request->receipt = true;
        const auto accepted_request = display(3, 18);
        CHECK_FALSE(accepted_request);
        CHECK(surface.drew(low));
        p.history.append_view(group.scores.catalog, 18, scores('d', 'b', 18));
        const auto later_packet_request = display(3, 18);
        CHECK_FALSE(later_packet_request);
        CHECK(surface.drew(low));
        visible = p.input(group.evidence, true);
        CHECK(visible.bound_sources.front().evaluation_id == cmd.evaluation_id);
        CHECK(visible.bound_sources.front().parent_evaluation == id('b'));
        CHECK(visible.raw_sources.at("eval_reply").shape.front() == 1 + 26 * 26);
        CHECK_FALSE(visible.props["stroke"].contains("work"));
        CHECK_FALSE(pen.updating());

        Controller viewer(group, p.history);
        viewer.begin(nullptr, 3, false, false, false, 0);
        auto restored = p.input(group.evidence, false, true);
        viewer.prepare(restored, false);
        CHECK(restored.bound_sources.front().evaluation_id == cmd.evaluation_id);
        CHECK(restored.raw_sources.at("eval_reply").step == 18);
        CHECK_FALSE(restored.props["stroke"].contains("work"));

        // Clear can retire the pair before the display replaces its last frame.
        UiPanelDrawOutput clear;
        auto& edit = clear.commands.emplace_back();
        edit.name = "stroke.edit";
        edit.args = {{"revision", 1}, {"action", "clear"}, {"gesture", 0}};
        edit.buffers["raw"] = Pen::buffer(0);
        pen.intake(p.input(group.pad), clear, -1);
        pen.accept_input(false);
        p.begin(3);
        visible.states["square_size"] = 3;
        change.state_writes = {{"square_size", 5.0}};
        pen.intake(visible, change, -1);
        REQUIRE(pen.writes.size() == 1);
        p.begin(5);
        CHECK(p.input(group.evidence).raw_sources.empty());
        CHECK(pen.work_id().empty());
        CHECK_FALSE(pen.updating());
    }
}

struct Upload final : UiSceneProvider {
    bool ready = false, visited = false;
    int commits = 0, rollbacks = 0;
    std::set<std::string> skipped;
    void finish_key_mask_frame(bool commit) override {
        if (commit) ++commits;
        else ++rollbacks;
    }
    void skip_key_mask_merge(const std::set<std::string>& spaces) override {
        skipped.insert(spaces.begin(), spaces.end());
    }
    std::function<bool()> end_panel_frame() override {
        return [this] { visited = true; return ready; };
    }
    BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
        const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override { return {}; }
    void stage_points(std::string_view, const UiScenePoints&) override {}
    void stage_lines(std::string_view, const UiSceneLines&) override {}
    std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
    std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
    UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
    void abort_viewport() override {}
};

TEST_CASE("Live Stroke Evidence dispatches the last edit on the first shared replay") {
    Surface surface;
    Pen p(true);
    auto& pen = *p.control;
    const auto& group = p.group;
    Upload upload;
    UiPanelHost pad{UiPanelHost::Mode::Live}, evidence{UiPanelHost::Mode::Live};
    evidence.set_scene_provider(&upload);
    const auto script = R"luau(
return { draw = function(ctx: UiContext)
    canvas.begin("marker", 120, 90)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
end }
)luau";
    pad.set_piece(group.pad, group.pad, script);
    evidence.set_piece(group.evidence, group.evidence, script);
    p.begin();
    p.edit('a', .25f);
    pen.accept_input(false);
    auto request = pen.submit(group.pad);
    REQUIRE(request);
    auto watch = std::make_shared<Watch>();
    pen.admitted(watch);
    auto first = full(id('a'), 0, 0, {}, false, 6);
    p.history.append_view(group.full.catalog, 0, first);
    watch->outcome.frame = first;
    watch->outcome.stamp = 0;
    *request->receipt = true;
    auto input = [&](const std::string& panel) {
        auto frame = p.input(panel);
        frame.frame = ImGui::GetFrameCount();
        return frame;
    };
    auto draw = [&] {
        p.begin();
        Controller::Placements places;
        auto& slow = places[group.evidence];
        slow.current = pen.current;
        auto map = UiLivePanel::draw_linked(evidence, {270, 12}, {490, 210}, input(group.evidence), {}, slow);
        auto& fast = places[group.pad];
        fast.current = pen.current;
        fast.draw_previous = !pen.ready(places);
        fast.controls = [&](auto& frame, const auto*) { pen.prepare(frame, true); };
        auto ink = UiLivePanel::draw_linked(pad, {12, 12}, {232, 210}, input(group.pad), {}, fast);
        pen.stage(places);
        slow.commit(map, input(group.evidence));
        fast.commit(ink, input(group.pad));
        REQUIRE_MESSAGE(map.error.ok(), map.error.message);
        REQUIRE_MESSAGE(ink.error.ok(), ink.error.message);
        if (pen.displayed_id().empty()) {
            CHECK_FALSE(watch->retired);
            CHECK_FALSE(pen.submit(group.pad));
            CHECK_FALSE(map.published);
            return !upload.ready && upload.visited && ink.published;
        }
        REQUIRE(upload.ready);
        REQUIRE(map.published);
        REQUIRE(ink.published);
        CHECK(watch->retired);
        CHECK(pen.displayed_id() == id('a'));
        for (auto* panel : {&pad, &evidence}) {
            const auto* shown = UiLivePanel::linked_frame(*panel, ImGui::GetFrameCount());
            REQUIRE(shown);
            REQUIRE_FALSE(shown->bound_sources.empty());
            for (const auto& source : shown->bound_sources) CHECK(source.evaluation_id == id('a'));
        }
        auto next = pen.submit(group.pad);
        REQUIRE(next);
        CHECK(next->command.evaluation_id == id('c'));
        CHECK(pen.active_revision() == 3);
        return true;
    };
    while (!surface.frame(draw)) std::this_thread::yield();
    p.edit('b', .5f);
    pen.accept_input(false);
    p.edit('c', .75f, "release");
    pen.accept_input(false);
    while (!surface.frame(draw)) std::this_thread::yield();
    CHECK(pen.waiting_revision() == 3);
    upload.ready = true;
    while (!surface.frame(draw)) std::this_thread::yield();
}

#ifndef __EMSCRIPTEN__
TEST_CASE("Stroke Evidence preserves Previous on a published redraw before replacement") {
    Surface surface;
    Pen p(true);
    p.history.select_run("run");
    auto& pen = *p.control;
    const auto& group = p.group;
    UiPanelHost panel{UiPanelHost::Mode::Live};
    bool titled = true;
    SUBCASE("The title owns the Previous label") {}
    SUBCASE("The titleless body owns the Previous label") { titled = false; }
    panel.set_piece(group.evidence, group.evidence, R"luau(
return { draw = function(ctx: UiContext)
    canvas.begin("marker", 120, 90)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
end }
)luau");

    constexpr ImU32 body_mark = IM_COL32(23, 191, 137, 255);
    auto show = [&](int square, int rendered_square, const std::string& evaluation, int step,
                    bool previous) {
        auto draw = [&] {
            p.begin(square);
            REQUIRE(pen.problem().empty());
            auto frame = p.input(group.evidence);
            frame.frame = ImGui::GetFrameCount();
            frame.states["square_size"] = square;
            frame.held_mark_in_chrome = titled;
            Controller::Placements places;
            auto& place = places[group.evidence];
            place.current = pen.current;
            auto out = UiLivePanel::draw_linked(panel, {12, 44}, {500, 305}, frame, {}, place);
            pen.stage(places);
            auto* list = ImGui::GetWindowDrawList();
            ImGui::PushStyleColor(ImGuiCol_FrameBg, body_mark);
            place.commit(out, frame);
            ImGui::PopStyleColor();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            REQUIRE_FALSE(out.stopped);
            if (!out.published) return false;
            CHECK_FALSE(out.kept_last_good_frame);
            CHECK(out.shown_step == step);
            CHECK(out.held_mark == previous);
            CHECK((out.held_stage.label == "Previous") == previous);
            CHECK(pen.displayed_id() == evaluation);
            const auto* linked = UiLivePanel::linked_frame(panel, ImGui::GetFrameCount());
            REQUIRE(linked);
            REQUIRE_FALSE(linked->bound_sources.empty());
            for (const auto& source : linked->bound_sources) CHECK(source.evaluation_id == evaluation);
            CHECK(linked->raw_sources.at("eval_reply").shape.front() ==
                  1 + (29 - rendered_square) * (29 - rendered_square));
            // Use the same held-title renderer as the deferred native header.
            caliper_host::BlueprintLook look;
            const ImRect strip({12, 12}, {500, 38});
            const int title_begin = list->VtxBuffer.Size;
            if (titled && out.held_mark && !out.running)
                caliper_host::draw_blueprint_held_title(list, strip, "Stroke Evidence", out, look);
            std::vector<ImVec2> ink;
            for (int i = title_begin; i < list->VtxBuffer.Size; ++i) {
                const auto& vertex = list->VtxBuffer[i];
                if (vertex.col != look.accent) continue;
                CHECK(strip.Contains(vertex.pos));
                ink.push_back(vertex.uv);
            }
            const std::u16string_view expected = previous && titled ? u"Step 9  \u00b7  Previous" : u"";
            auto* font = ImGui::GetFont()->GetFontBaked(look.mono_size);
            REQUIRE(font);
            std::size_t offset = 0;
            for (const auto character : expected) {
                if (character == u' ') continue;
                const auto* glyph = font->FindGlyph(character);
                REQUIRE(glyph);
                REQUIRE(offset < ink.size());
                CHECK(ink[offset].x == glyph->U0);
                CHECK(ink[offset].y == glyph->V0);
                offset += 4;
            }
            CHECK(ink.size() == offset);
            return true;
        };
        while (!surface.frame(draw)) std::this_thread::yield();
        CHECK(surface.drew(body_mark) == (previous && !titled));
    };

    auto reply = [&](const Request& request, int square, int step) {
        auto watch = std::make_shared<Watch>();
        pen.admitted(watch);
        std::vector<float> input(784);
        const auto& bytes = *request.command.buffers.at("values");
        REQUIRE(bytes.size() == input.size() * sizeof(float));
        std::memcpy(input.data(), bytes.data(), bytes.size());
        watch->outcome.frame = full(request.command.evaluation_id, step, 0, input, false, square);
        watch->outcome.stamp = step;
        *request.receipt = true;
        return watch;
    };

    p.begin();
    p.edit('a', .25f);
    pen.accept_input(false);
    const auto first = pen.submit(group.pad);
    REQUIRE(first);
    auto initial = reply(*first, 6, 9);
    show(6, 6, first->command.evaluation_id, 9, false);
    CHECK(initial->retired);

    UiPanelDrawOutput edit;
    edit.state_writes = {{"square_size", 1.0}};
    pen.intake(p.input(group.evidence, true), edit, -1);
    REQUIRE(pen.writes.size() == 1);
    CHECK(pen.writes.front().value == 1);
    show(1, 6, first->command.evaluation_id, 9, true);

    UiPanelDrawOutput pad;
    auto next = Pen::request('b');
    next.args = first->command.args;
    next.args["expand"]["occlude"]["size"] = 1;
    next.buffers["values"] = Pen::buffer(.25f);
    next.evaluation_run = p.history.run();
    pad.commands.push_back(std::move(next));
    pen.intake(p.input(group.pad), pad, -1);
    const auto replacement = pen.submit(group.pad);
    REQUIRE(replacement);
    CHECK(replacement->command.evaluation_id != first->command.evaluation_id);
    auto accepted = reply(*replacement, 1, 10);
    show(1, 1, replacement->command.evaluation_id, 10, false);
    CHECK(accepted->retired);
}
#endif

TEST_CASE("Stroke Evidence follows the cursor while the pad retains its stopped body") {
    Surface surface;
    Pen p;
    auto& pen = *p.control;
    const auto& group = p.group;
    p.history.append_view(group.full.catalog, 5, full('a', 5));
    p.history.append_view(group.scores.catalog, 10, scores('c', 'a', 10));
    p.history.append_view(group.full.catalog, 20, full('b', 20));
    p.history.append_view(group.scores.catalog, 20, scores('d', 'b', 20));
    Upload upload;
    UiPanelHost evidence{UiPanelHost::Mode::Live};
    evidence.set_scene_provider(&upload);
    evidence.set_piece(group.evidence, "evidence", R"luau(
return { draw = function(ctx: UiContext)
    local pen = ctx.props and ctx.props.stroke
    if not pen then return end
    ui.text(if pen.missing then "Previous" else "Evidence")
end }
)luau");
    bool stopped = false;
    auto display = [&](std::optional<int> step, int scores_step, bool missing = false) {
        auto cursor = p.history.cursor();
        cursor.live = !step;
        if (step) cursor.step = *step;
        p.history.set_cursor(cursor);
        upload.ready = upload.visited = false;
        std::optional<std::uint64_t> revision;
        surface.until([&] {
            pen.begin(nullptr, 6, true, stopped, false, 0);
            if (!revision) revision = pen.wanted;
            REQUIRE(pen.wanted == *revision);
            auto frame = p.input(group.evidence);
            REQUIRE(frame.raw_sources.at("eval_reply").step == scores_step);
            CHECK(frame.props["stroke"]["missing"] == missing);
            CHECK_FALSE(frame.props["stroke"].contains("work"));
            CHECK(p.input(group.pad).props["stroke"]["request_full"] == false);
            frame.frame = ImGui::GetFrameCount();
            Controller::Placements places;
            auto& place = places[group.evidence];
            place.current = pen.current;
            auto out = UiLivePanel::draw_linked(evidence, {12, 12}, {500, 305}, frame, {}, place);
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            pen.stage(places);
            place.commit(out, frame);
            CHECK_FALSE(pen.submit(group.pad));
            CHECK_FALSE(pen.submit(group.evidence));
            upload.ready = upload.visited;
            if (out.published && !missing) CHECK(out.shown_step == scores_step);
            return out.published;
        });
        CHECK(pen.current == *revision);
    };

    display(std::nullopt, 20);
    p.edit('e', 0.5f);
    pen.accept_input(false);
    auto pending = pen.submit(group.pad);
    REQUIRE(pending);
    SUBCASE("Stop at Live") {
        stopped = true;
        display(std::nullopt, 20);
        display(10, 10);
    }
    SUBCASE("Stop on the older pair") {
        display(10, 10);
        stopped = true;
        display(10, 10);
    }
    p.history.append_view(group.full.catalog, 30, full('e', 30));
    *pending->receipt = true;
    display(5, 10, true);
    display(std::nullopt, 20);
    CHECK(pen.work_id().empty());
    p.begin();
    auto pad = p.input(group.pad);
    CHECK(pad.props["stroke"]["pixels"][0] == 0.5);
    CHECK(pad.props["stroke"]["request_full"] == true);
}

TEST_CASE("Stroke Evidence holds both replays through a delayed sibling upload in either order") {
    Surface surface;
    Pen p;
    Upload upload, maps_upload;
    maps_upload.ready = true;
    UiPanelHost fast{UiPanelHost::Mode::Live}, slow{UiPanelHost::Mode::Live};
    fast.set_scene_provider(&maps_upload);
    slow.set_scene_provider(&upload);
    const auto script = R"luau(
return { draw = function(ctx: UiContext)
    local step = sources.tensor_step("eval_result")
    if state.get("emit") then
        if not state.get("progress") then
            state.set("progress", 1)
            cmd.run("run.eval", { stage = 1 })
            ui.scan_progress(1, 2)
            return
        end
        local gain = params.get("gain") or 0
        state.set("progress", 2)
        state.set("scaled", gain * 10)
        picks.select({ space = "items", key = 2 })
        cursor.set({ step = 10 })
        cmd.run("run.set_param", { gain = gain })
    end
    canvas.begin("marker", 120, 90)
    canvas.rect_filled(10, 10, 80, 40, if step == 10 then 0xFF228844 else 0xFF3366AA)
    canvas.finish()
    ui.button("Inspect")
end }
)luau";
    fast.set_piece("maps", "maps", script);
    slow.set_piece("detail", "detail", script);
    auto& pen = *p.control;
    bool reverse = false, omit_slow = false, rejoining = false, titled = false;
    constexpr ImU32 previous_fill = IM_COL32(23, 191, 137, 255);
    constexpr float detail_x = 270;
    ImVec2 inspect;
    bool emit = false;
    double gain = 2;
    int scans = 0;
    UiPanelDrawOutput maps;
    auto input = [&](const std::string& panel) {
        auto frame = p.input(panel);
        frame.frame = ImGui::GetFrameCount();
        frame.states["emit"] = emit && panel == "maps";
        frame.params["gain"] = gain;
        frame.cursor.has_history = true;
        frame.cursor.steps = {10, 12, 20};
        frame.held_mark_in_chrome = titled && panel == "detail";
        return frame;
    };
    auto draw = [&](int previous, int wanted, bool miss = false) {
        p.begin();
        Controller::Placements places;
        std::map<std::string, UiPanelDrawOutput> outputs;
        for (bool second : {reverse, !reverse}) {
            if (second && omit_slow) continue;
            const std::string panel = second ? "detail" : "maps";
            auto frame = input(panel);
            auto& place = places[panel];
            place.current = pen.current;
            const float x = second ? detail_x : 12;
            outputs[panel] = UiLivePanel::draw_linked(second ? slow : fast, {x, 12}, {x + 220, 210},
                                                        frame, {}, place);
        }
        const bool fast_ready = places.at("maps").ready(pen.wanted);
        pen.stage(places);
        for (auto& [panel, place] : places) {
            auto& out = outputs.at(panel);
            const bool held_detail = rejoining && panel == "detail" && place.mark_previous && !place.publishing();
            if (held_detail) {
                // The final placement supplies the retained step even without the early output.
                out.shown_step.reset();
                out.kept_last_good_frame = false;
                ImGui::PushStyleColor(ImGuiCol_FrameBg, previous_fill);
            }
            place.commit(out, input(panel));
            if (held_detail) ImGui::PopStyleColor();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            if (miss || out.published) {
                const auto* shown = UiLivePanel::linked_frame(panel == "detail" ? slow : fast, ImGui::GetFrameCount());
                REQUIRE(shown);
                CHECK(shown->props.at("stroke").at("missing") == (miss && out.published));
            }
            if (miss && !out.published) {
                CHECK(out.held_mark);
                CHECK(std::any_of(out.widgets.begin(), out.widgets.end(),
                                  [](const auto& widget) { return widget.label == "Inspect"; }));
            }
            if (!rejoining) CHECK((out.held_stage.label == "Previous") == (miss && !out.published));
            if (panel == "maps") {
                maps = out;
                if (!out.published) {
                    CHECK(out.state_writes.empty());
                    CHECK(out.pick_writes.empty());
                    CHECK(out.cursor_writes.empty());
                    if (!out.commands.empty()) {
                        REQUIRE(out.commands.size() == 1);
                        CHECK(out.commands.front().name == "run.eval");
                        ++scans;
                    }
                }
            }
            if (panel == "detail" && out.published) {
                const auto button = std::find_if(out.widgets.begin(), out.widgets.end(),
                    [](const auto& widget) { return widget.label == "Inspect"; });
                REQUIRE(button != out.widgets.end());
                const auto& rect = button->rect;
                inspect = {rect[0] + rect[2] / 2, rect[1] + rect[3] / 2};
            }
            if (panel == "detail" && slow.stopped()) {
                CHECK_FALSE(place.active());
                CHECK(out.stopped);
                CHECK(out.kept_last_good_frame);
                CHECK_FALSE(out.published);
                CHECK(out.shown_step == previous);
                CHECK(std::any_of(out.widgets.begin(), out.widgets.end(),
                                  [](const auto& widget) { return widget.label == "Restart"; }));
            } else if (rejoining) {
                CHECK_FALSE(out.stopped);
                CHECK_FALSE(out.loading);
                CHECK_FALSE(out.empty_state);
                if (panel == "maps") {
                    CHECK(out.shown_step == wanted);
                } else if (out.published) {
                    CHECK(upload.ready);
                    CHECK(maps_upload.ready);
                    CHECK(out.shown_step == wanted);
                    CHECK_FALSE(out.held_mark);
                    CHECK_FALSE(out.kept_last_good_frame);
                } else {
                    CHECK(out.kept_last_good_frame);
                    CHECK(out.shown_step == previous);
                    CHECK(out.held_mark);
                    CHECK(out.held_stage.label == "Previous");
                    CHECK_FALSE(place.pending());
                    CHECK_FALSE(slow.piece_input().body_hovered(*ImGui::GetCurrentContext()));
                    CHECK(std::all_of(out.widgets.begin(), out.widgets.end(),
                                      [](const auto& widget) { return widget.label == "Stop"; }));
                }
            } else if (upload.ready || omit_slow || slow.stopped()) {
                CHECK(out.published);
                CHECK(out.shown_step == wanted);
            } else if (previous) {
                CHECK(out.kept_last_good_frame);
                CHECK_FALSE(out.loading);
                CHECK_FALSE(out.empty_state);
                CHECK(out.shown_step == previous);
            } else {
                CHECK_FALSE(out.shown_step);
                CHECK_FALSE(out.published);
                if (panel == "detail") CHECK(out.loading);
            }
        }
        if (!maps_upload.ready) return maps_upload.visited && places.at("detail").ready(pen.wanted);
        if (rejoining) return upload.ready ? outputs.at("detail").published : upload.visited;
        return fast_ready && (upload.visited || slow.stopped());
    };
    p.history.append_view(p.group.full.catalog, 10, full('a', 10));
    p.history.append_view(p.group.scores.catalog, 12, scores('c', 'a', 12));
    surface.until([&] { return draw(0, 10); });
    upload.ready = true;
    surface.until([&] { return draw(0, 10); });
    REQUIRE(surface.drew(0xFF228844));
    reverse = true;
    upload.ready = upload.visited = false;
    p.history.append_view(p.group.full.catalog, 20, full('b', 20));
    p.history.append_view(p.group.scores.catalog, 20, scores('d', 'b', 20));
    bool conflict = false;
    SUBCASE("A read parameter changes after the maps finish") {
        reverse = false;
        emit = conflict = true;
    }
    SUBCASE("The dispatch inputs still match at the delayed vote") { emit = true; }
    const int commits = maps_upload.commits, rollbacks = maps_upload.rollbacks;
    surface.until([&] { return draw(10, 20); });
    CHECK(surface.drew(0xFF228844));
    CHECK_FALSE(surface.drew(0xFF3366AA));
    if (emit) {
        REQUIRE(scans == 1);
        CHECK(maps_upload.commits == commits);
        CHECK(maps_upload.rollbacks == rollbacks + 1); // Only the scan rolled back.
        if (conflict) gain = 3;
        surface.until([&] { return draw(10, 20); });
        CHECK(maps_upload.commits == commits);
        CHECK(maps_upload.rollbacks == rollbacks + 1);
        upload.ready = true;
    }
    SUBCASE("All visible members change together") { upload.ready = true; }
    SUBCASE("A hidden sibling returns before the group can publish the held selection") {
        SUBCASE("A title owns the Previous indication") { titled = true; }
        SUBCASE("A titleless panel draws the Previous indication in its body") {}
        omit_slow = true;
        surface.until([&] { return draw(10, 20); });
        CHECK_FALSE(surface.drew(0xFF228844));
        CHECK(surface.drew(0xFF3366AA));
        omit_slow = false;
        rejoining = true;
        p.scrub(20);
        upload.ready = true;
        maps_upload.ready = maps_upload.visited = false;
        surface.until([&] { return draw(10, 20); });
        CHECK(surface.drew(0xFF228844, detail_x));
        CHECK_FALSE(surface.drew(0xFF3366AA, detail_x));
        CHECK(surface.drew(previous_fill, detail_x) == !titled);
        maps_upload.ready = true;
    }
    SUBCASE("A stopped sibling keeps its body and rejoins at the current result") {
        slow.stop();
        REQUIRE(slow.stopped());
        upload.visited = false;
        surface.until([&] { return draw(10, 20); });
        CHECK_FALSE(slow.busy());
        CHECK_FALSE(upload.visited);
        CHECK(surface.drew(0xFF228844, detail_x));
        CHECK(surface.drew(0xFF3366AA));
        slow.restart();
        rejoining = true;
        ImGui::GetIO().AddMousePosEvent(inspect.x, inspect.y);
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        surface.until([&] { return draw(10, 20); });
        CHECK(surface.drew(0xFF228844, detail_x));
        CHECK(surface.drew(0xFF3366AA));
        CHECK_FALSE(surface.drew(0xFF3366AA, detail_x));
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        upload.ready = true;
    }
    SUBCASE("A miss marks the previous pair from the first held frame") {
        const auto prior = pen.current;
        p.scrub(10); // The first scores belong to step 12.
        upload.visited = false;
        surface.until([&] { return draw(10, 10, true); });
        CHECK(pen.current == prior);
        CHECK(surface.drew(0xFF228844, detail_x));
        CHECK_FALSE(surface.drew(0xFF3366AA));
        upload.ready = true;
        surface.until([&] { return draw(10, 10, true); });
        REQUIRE(pen.current == pen.wanted);
        auto cursor = p.history.cursor();
        cursor.live = true;
        p.history.set_cursor(cursor);
        upload.ready = upload.visited = false;
        surface.until([&] { return draw(10, 20); });
        upload.ready = true;
    }
    surface.until([&] { return draw(10, 20); });
    CHECK_FALSE(surface.drew(0xFF228844));
    CHECK(surface.drew(0xFF3366AA));
    CHECK(surface.drew(0xFF3366AA, detail_x));
    if (emit) {
        REQUIRE(maps.published);
        const std::size_t effects = conflict ? 0 : 1;
        CHECK(maps_upload.commits == commits + (conflict ? 0 : 1));
        CHECK(maps_upload.rollbacks == rollbacks + (conflict ? 2 : 1));
        CHECK(maps_upload.skipped.count("") == conflict);
        CHECK(maps_upload.skipped.count("items") == conflict);
        REQUIRE(maps.state_writes.size() == 1 + effects);
        CHECK(maps.state_writes.front().id == "progress");
        CHECK(maps.state_writes.front().value == (conflict ? 1 : 2));
        CHECK(maps.pick_write.has_value() == !conflict);
        CHECK(maps.pick_writes.size() == effects);
        CHECK(maps.cursor_writes.size() == effects);
        CHECK(maps.commands_queued == effects);
        REQUIRE(maps.commands.size() == effects);
        if (!conflict) CHECK(maps.commands.front().name == "run.set_param");

        // Replaying the accepted body while both new uploads wait has no effects.
        emit = false;
        maps_upload.ready = upload.ready = false;
        surface.until([&] { draw(20, 20); return true; });
        CHECK(maps.kept_last_good_frame);
        CHECK_FALSE(maps.published);
        CHECK(maps.commands.empty());
        CHECK(scans == 1);
        CHECK(maps_upload.commits == commits + (conflict ? 0 : 1));
        CHECK(maps_upload.rollbacks == rollbacks + (conflict ? 2 : 1));
    }
}

TEST_CASE("Stroke Evidence keeps the visible channel choice through a delayed pair change") {
    Surface surface;
    Pen p;
    auto& pen = *p.control;
    const std::string maps = "conv_layers", detail = "pool_inspector";
    std::string writer;
    json states = {{"selected_layer", "conv1"}, {"selected_channel", 0}};
    SUBCASE("Maps select a channel in Conv2") { writer = maps; }
    SUBCASE("Maps switch layers at the same channel") {
        writer = maps;
        states["selected_channel"] = 7;
    }
    SUBCASE("Detail changes the channel with its own upload on hold") {
        writer = detail;
        states["selected_layer"] = "conv2";
    }
    const auto& reader = writer == maps ? detail : maps;
    Upload click, sibling;
    click.ready = sibling.ready = true;
    UiPanelHost control{UiPanelHost::Mode::Live}, peer{UiPanelHost::Mode::Live};
    control.set_scene_provider(&click);
    peer.set_scene_provider(&sibling);
    const auto script = R"luau(
return { draw = function(ctx: UiContext)
    local step = sources.tensor_step("eval_result")
    local layer = state_typed.str("selected_layer", "conv1")
    local channel = state_typed.int("selected_channel", 0)
    if ui.button("Select", 120, 36) then
        if layer ~= "conv2" then state.set("selected_layer", "conv2") end
        state.set("selected_channel", if step == 10 then 7 else 9)
    end
    canvas.begin("marker", 120, 90)
    local color = if step == 10 then 0xFF228844
        elseif layer == "conv2" and channel == 7 then 0xFF3366AA else 0xFFBB1122
    canvas.rect_filled(10, 10, 80, 40, color)
    canvas.finish()
end }
)luau";
    control.set_piece(writer, writer, script);
    peer.set_piece(reader, reader, script);
    std::map<std::string, UiPanelDrawOutput> outputs;
    int changes = 0;
    auto input = [&](const auto& panel) {
        auto frame = p.input(panel);
        frame.frame = ImGui::GetFrameCount();
        frame.states = states;
        return frame;
    };
    auto draw = [&] {
        p.begin();
        Controller::Placements places;
        // Keep the service and publication order fixed as the writer changes sides.
        for (const auto& panel : {maps, detail}) {
            auto& place = places[panel];
            place.current = pen.current;
            place.controls = [&](auto& frame, const auto*) { pen.prepare(frame, true); };
            place.intake = [&](const auto& frame, auto& out) { pen.intake(frame, out, -1); };
            const float x = panel == maps ? 12 : 270;
            outputs[panel] = UiLivePanel::draw_linked(panel == writer ? control : peer,
                {x, 12}, {x + 220, 210}, input(panel), {}, place);
        }
        const bool prepared = places.at(reader).ready(pen.wanted);
        pen.stage(places);
        for (const auto& panel : {maps, detail}) {
            auto& out = outputs.at(panel);
            places.at(panel).commit(out, input(panel));
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            CHECK(out.commands.empty());
            if (!out.state_writes.empty()) {
                CHECK(panel == writer);
                CHECK(out.shown_step == 10);
                ++changes;
                for (const auto& write : out.state_writes) states[write.id] = write.value;
            }
            if (out.shown_step == 20) {
                const auto* shown = UiLivePanel::linked_frame(panel == writer ? control : peer, ImGui::GetFrameCount());
                REQUIRE(shown);
                CHECK(shown->states.at("selected_layer") == "conv2");
                CHECK(shown->states.at("selected_channel") == 7);
            }
        }
        CHECK(outputs.at(maps).shown_step == outputs.at(detail).shown_step);
        return prepared;
    };
    p.history.append_view(p.group.full.catalog, 10, full('a', 10));
    p.history.append_view(p.group.scores.catalog, 10, scores('c', 'a', 10));
    surface.until([&] { draw(); return outputs.at(writer).published; });
    const auto& widgets = outputs.at(writer).widgets;
    const auto button = std::find_if(widgets.begin(), widgets.end(),
                                     [](const auto& w) { return w.label == "Select"; });
    REQUIRE(button != widgets.end());
    const auto r = button->rect;

    // The sibling has a complete B before the press reaches A.
    click.ready = click.visited = false;
    p.history.append_view(p.group.full.catalog, 20, full('b', 20));
    p.history.append_view(p.group.scores.catalog, 20, scores('d', 'b', 20));
    surface.until([&] { return draw() && click.visited; });
    REQUIRE(outputs.at(reader).shown_step == 10);
    const int rollbacks = sibling.rollbacks;
    ImGui::GetIO().AddMousePosEvent(r[0] + r[2] / 2, r[1] + r[3] / 2);
    ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    click.ready = true;
    surface.until([&] { draw(); return outputs.at(writer).published; });
    REQUIRE(outputs.at(writer).shown_step == 10);
    ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    if (writer == detail) {
        click.ready = click.visited = false;
        surface.until([&] { draw(); return click.visited; });
        CHECK(changes == 0);
        click.ready = true;
    }
    surface.until([&] { draw(); return outputs.at(writer).published; });
    REQUIRE(changes == 1);
    REQUIRE(states.at("selected_layer") == "conv2");
    REQUIRE(states.at("selected_channel") == 7);
    REQUIRE(sibling.rollbacks == rollbacks);
    CHECK(surface.drew(0xFF228844));
    // The next vote must reject the old selection before either B replay appears.
    surface.until([&] { draw(); return outputs.at(reader).shown_step == 20; });
    CHECK(changes == 1);
    CHECK(sibling.rollbacks == rollbacks + 1);
    CHECK_FALSE(surface.drew(0xFF228844));
    CHECK_FALSE(surface.drew(0xFFBB1122));
    CHECK(surface.drew(0xFF3366AA, 270));
}

TEST_CASE("Stroke Evidence takes the local edit before a refused body and releases only on publication") {
    Surface surface;
    Pen p;
    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_piece("pad", "pad", R"luau(
return { draw = function(ctx: UiContext)
    local pen = ctx.props and ctx.props.stroke
    if not pen then return end
    if pen.revision == 0 then
        local raw = buffer.create(784 * 4)
        buffer.writef32(raw, 0, 0.5)
        cmd.run("stroke.edit", {revision = 1, gesture = 1, action = "ink", raw = raw})
        cmd.run("run.eval", {shape = {1,1,28,28}, values = buffer.create(784 * 4)})
        return
    end
    if pen.pixels[1] == 0.5 then
        ui.text("Restored ink")
        cmd.run("run.set_param", { gain = 2 })
    end
end }
)luau");
    auto& pen = *p.control;
    const auto& pad = p.group.pad;
    bool refused = false;
    surface.until([&] {
        p.begin();
        auto input = p.input(pad);
        input.frame = ImGui::GetFrameCount();
        Controller::Placements places;
        auto& place = places[pad];
        place.current = pen.current;
        place.intake = [&](const auto& frame, auto& out) { pen.intake(frame, out, -1); };
        auto out = UiLivePanel::draw_linked(host, {12, 12}, {300, 220}, input, {}, place);
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        pen.accept_input(false);
        pen.stage(places);
        place.commit(out, input);
        if (!out.published) CHECK(out.commands.empty());
        if (out.partial_frame) {
            CHECK_FALSE(out.published);
            CHECK(p.input(pad).props["stroke"]["pixels"][0] == 0.5);
            refused = true;
        }
        if (!out.published) return false;
        CHECK(refused);
        REQUIRE(out.commands.size() == 1);
        CHECK(out.commands.front().name == "run.set_param");
        auto command = pen.submit(pad);
        REQUIRE(command);
        CHECK(command->command.name == "run.eval");
        CHECK_FALSE(pen.submit(pad));
        return true;
    });
}

}  // namespace
