#include "exemplar_test_support.h"

using namespace exemplar_test;

namespace {
// The gallery uses a deterministic distance classifier, not saved or invented MNIST model scores.
// Every reply comes from the piece's actual normalized input buffer.
void evaluate_gallery_batch(SyntheticMnistLiveSource& live, const caliper_ui::UiCommandCall& call) {
    if (call.name != "run.eval") return;
    // The probes send a float buffer. The Morph stage sends a number array.
    std::vector<float> input;
    if (call.buffers.count("values")) {
        const auto& bytes = *call.buffers.at("values");
        input.resize(bytes.size() / sizeof(float));
        std::memcpy(input.data(), bytes.data(), input.size() * sizeof(float));
    } else if (call.args.contains("values") && call.args["values"].is_array()) {
        for (const auto& value : call.args["values"]) input.push_back(static_cast<float>(value.get<double>()));
    } else {
        return;
    }
    const std::size_t rows = input.size() / 784;
    std::vector<float> probs(rows * 10);
    for (std::size_t row = 0; row < rows; ++row) {
        double sum = 0;
        for (int label = 0; label < 10; ++label) {
            const auto reference = synthetic_digit_image(label, 0);
            double distance = 0;
            for (int pixel = 0; pixel < 784; ++pixel) {
                const double delta = input[row * 784 + pixel] * 0.3081 + 0.1307 - reference[pixel];
                distance += delta * delta;
            }
            const float score = static_cast<float>(std::exp(-distance / 16));
            probs[row * 10 + label] = score;
            sum += score;
        }
        for (int label = 0; label < 10; ++label) probs[row * 10 + label] /= static_cast<float>(sum);
    }
    std::vector<float> paired(rows * 795);
    for (std::size_t row = 0; row < rows; ++row) {
        paired[row * 795] = 40;
        std::copy_n(input.begin() + row * 784, 784, paired.begin() + row * 795 + 1);
        std::copy_n(probs.begin() + row * 10, 10, paired.begin() + row * 795 + 785);
    }
    live.set_tensor("live:eval.classification", make_f32_tensor({static_cast<int64_t>(rows), 795}, paired));
    live.set_tensor("live:eval.input", make_f32_tensor({static_cast<int64_t>(rows), 28, 28}, input));
    live.set_tensor("live:eval.probs", make_f32_tensor({static_cast<int64_t>(rows), 10}, probs));
    // Morph also reads the logits and the fc1 values of each row. The logits are log probabilities, and the fc1
    // values follow the scores of the row.
    std::vector<float> logits(rows * 10);
    std::vector<float> fc1(rows * 128);
    for (std::size_t row = 0; row < rows; ++row) {
        for (int label = 0; label < 10; ++label) logits[row * 10 + label] = std::log(std::max(probs[row * 10 + label], 1e-12f));
        for (int unit = 0; unit < 128; ++unit)
            fc1[row * 128 + unit] = std::max(0.0f, probs[row * 10 + unit % 10] * static_cast<float>(std::cos(unit * 0.3)));
    }
    live.set_tensor("live:eval.output", make_f32_tensor({static_cast<int64_t>(rows), 10}, logits));
    live.set_tensor("live:eval.fc1.act", make_f32_tensor({static_cast<int64_t>(rows), 128}, fc1));
    if (rows == 1) {
        live.set_tensor("live:eval.single.classification", make_f32_tensor({1, 795}, paired));
        live.set_tensor("live:eval.single.input", make_f32_tensor({1, 28, 28}, input));
        live.set_tensor("live:eval.single.probs", make_f32_tensor({1, 10}, probs));
    }
}
} // namespace

TEST_SUITE("gpu") {

TEST_CASE("gallery: five MNIST exemplars retain same-frame links at two sizes") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    const char* update = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = update && std::string(update) == "1";
    const fs::path mnist = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";
    const std::string ws = fresh_dir("exemplar_gestures");
    copy_pieces_dir(mnist, ws);
    struct Spec {
        const char* name;
        const char* panel;
        double x, y, x2, y2;
    };
    const Spec specs[] = {
        {"class_separation", "class_projection", .50, .41, .66, .56},
        {"draw", "conv_layers", .12, .32, .40, .48},
        {"morph", "morph_stage", .35, .49, .65, .49},
        {"digit_occlusion", "probe_stage", .24, .52, .33, .58},
        {"spatial_invariance", "probe_stage", .24, .52, .28, .56},
    };
    for (const auto& spec : specs) {
        CAPTURE(spec.name);
        auto session = open_test_session(ws);
        auto& s = *session;
        auto live = make_synthetic_mnist_source();
        s.data_sources().set(caliper_builder::CatalogKind::live, live);
        const std::string text = read_text_file(mnist / "instruments" / spec.name / (std::string(spec.name) + ".blueprint.toml"));
        invoke_ok(s, "blueprint.new", {{"title", "Exemplar Check"}});
        invoke_ok(s, "blueprint.set_text", {{"text", text}});
        const auto bp = s.open_blueprint();
        REQUIRE(bp.has_value());
        if (std::string(spec.name) == "class_separation") {
            seed_class_separation_history(s.history(), bp->blueprint);
            s.values().set_cursor(s.history().cursor());
        } else if (std::string(spec.panel) == "probe_stage" || std::string(spec.name) == "morph") {
            // The gallery classifier evaluates the model at checkpoint 40.
            s.history().append_view("live:loss", 40, live->read("live:loss", {}).tensor, true);
        }
        auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
        s.set_host(host);
        for (const auto size : {std::pair{960, 600}, std::pair{1440, 900}}) {
            CAPTURE(size.first);
            json gestures = json::array({
                {{"op", "drag"}, {"panel", spec.panel}, {"fx", spec.x}, {"fy", spec.y},
                 {"fx2", spec.x2}, {"fy2", spec.y2}, {"frames", 4}},
            });
            if (std::string(spec.name) == "class_separation") {
                // The drag starts on the handle of class 2, which the data radius puts at 16 pixels from the plot edge.
                gestures[0]["fx"] = size.first == 960 ? .707 : .784;
                gestures[0]["fy"] = size.first == 960 ? .539 : .472;
                gestures.push_back({{"op", "key"}, {"key", "LeftArrow"}, {"expect_linked_change", true}});
            } else {
                gestures[0]["expect_linked_change"] = true;
            }
            if (std::string(spec.name) == "morph") {
                gestures[0]["x"] = size.first * (0.28 + 0.72 * .35);
                gestures[0]["y"] = 230;
                gestures[0]["x2"] = size.first * (0.28 + 0.72 * .65);
                gestures[0]["y2"] = 230;
            }
            if (std::string(spec.panel) == "probe_stage") {
                gestures[0]["fy"] = size.first == 960 ? .48 : .42;
                gestures[0]["fy2"] = size.first == 960 ? .54 : .48;
            }
            if (std::string(spec.name) == "draw")
                gestures.push_back({{"op", "drag"}, {"panel", "draw_pad"}, {"fx", .40}, {"fy", .30},
                                    {"fx2", .65}, {"fy2", .40}, {"frames", 4}});
            const json result = invoke_ok(s, "blueprint.check", {{"width", size.first}, {"height", size.second}, {"gestures", gestures}});
            INFO("runtime=" << result["runtime_errors"].dump() << " lint=" << result["lint"].dump()
                 << " clipped=" << result["clipped_text"].dump() << " overlap=" << result["overlapping_text"].dump());
            CHECK(result["ok"] == true);
            CHECK(result["runtime_errors"].empty());
            CHECK(result["lint"].empty());
            CHECK(result["clipped_text"].empty());
            CHECK(result["overlapping_text"].empty());
            REQUIRE(result["replay"].size() == gestures.size());
            for (std::size_t i = 0; i < result["replay"].size(); ++i) {
                const auto& frame = result["replay"][i];
                const std::string target = gestures[i].value("panel", std::string(spec.panel));
                INFO("changed=" << frame["changed_panels"].dump());
                CHECK(frame["linked_changed"] == true);
                CHECK(contains_str(frame["changed_panels"], target));
                if (std::string(spec.panel) == "probe_stage")
                    CHECK(contains_str(frame["changed_panels"], "probe_scores"));
                if (target == "conv_layers")
                    CHECK(contains_str(frame["changed_panels"], "pool_inspector"));
                if (std::string(spec.name) == "morph")
                    CHECK(contains_str(frame["changed_panels"], "digit_selector"));
            }
        }
        const bool probe = std::string(spec.panel) == "probe_stage";
        // Morph shows the instrument with data, so its reference renders with the gallery classifier too.
        const bool evaluates = probe || std::string(spec.name) == "morph";
        const std::string png = render_blueprint_png(c, s, ws, bp->blueprint, 960, 600, evaluates ? 160 : 4,
            evaluates ? std::function<void(const caliper_ui::UiCommandCall&)>([&](const auto& call) { evaluate_gallery_batch(*live, call); })
                  : std::function<void(const caliper_ui::UiCommandCall&)>{});
        if (probe) CHECK(state_num(s.values(), "completed") > 0);
        verify_or_update_gallery_png(fs::path(CALIPER_GALLERY_DIR) / "exemplars" / (std::string(spec.name) + ".png"), png, 960, 600, update_mode);
        s.set_host(nullptr);
        s.close();
    }
}

TEST_CASE("gallery: the digit tag of Class Separation stays inside the plot and off the handles for the selected digits") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    const fs::path mnist = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";
    const std::string ws = fresh_dir("exemplar_digit_tag");
    copy_pieces_dir(mnist, ws);
    auto session = open_test_session(ws);
    auto& s = *session;
    auto live = make_synthetic_mnist_source();
    s.data_sources().set(caliper_builder::CatalogKind::live, live);
    const std::string text =
        read_text_file(mnist / "instruments" / "class_separation" / "class_separation.blueprint.toml");
    invoke_ok(s, "blueprint.new", {{"title", "Digit Tag Check"}});
    invoke_ok(s, "blueprint.set_text", {{"text", text}});
    const auto bp = s.open_blueprint();
    REQUIRE(bp.has_value());
    seed_class_separation_history(s.history(), bp->blueprint);
    s.values().set_cursor(s.history().cursor());
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);
    // Every seventh digit puts the tag at another place of the plot, near each of its edges and corners among them.
    for (const auto size : {std::pair{960, 600}, std::pair{1440, 900}}) {
        for (int digit = 0; digit < 512; digit += 7) {
            CAPTURE(size.first);
            CAPTURE(digit);
            invoke_ok(s, "state.set", {{"id", "selected_digit"}, {"value", digit}});
            const json result = invoke_ok(s, "blueprint.check", {{"width", size.first}, {"height", size.second}});
            CHECK(result["runtime_errors"].empty());
            CHECK(result["clipped_text"].empty());
            INFO("overlap=" << result["overlapping_text"].dump());
            CHECK(result["overlapping_text"].empty());
        }
    }
    s.close();
}

} // TEST_SUITE("gpu")
