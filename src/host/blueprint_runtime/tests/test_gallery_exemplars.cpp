#include "exemplar_test_support.h"

using namespace exemplar_test;

namespace {
// The gallery uses a deterministic distance classifier, not saved or invented MNIST model scores.
// Every reply comes from the piece's actual normalized input buffer.
void evaluate_gallery_batch(SyntheticMnistLiveSource& live, const caliper_ui::UiCommandCall& call) {
    if (call.name != "run.eval" || !call.buffers.count("values")) return;
    const auto& bytes = *call.buffers.at("values");
    const std::size_t rows = bytes.size() / (784 * sizeof(float));
    std::vector<float> input(rows * 784);
    std::memcpy(input.data(), bytes.data(), bytes.size());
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
    if (rows == 1) {
        live.set_tensor("live:eval.single.classification", make_f32_tensor({1, 795}, paired));
        live.set_tensor("live:eval.single.input", make_f32_tensor({1, 28, 28}, input));
        live.set_tensor("live:eval.single.probs", make_f32_tensor({1, 10}, probs));
    }
}

void set_synthetic_evidence_reply(SyntheticMnistLiveSource& live) {
    // The keyed scores reply of the Evidence panel: tag 1, step 40, 6 px square.
    std::vector<float> reply(static_cast<std::size_t>(1 + 23 * 23) * 12, 0.0f);
    for (std::size_t r = 0; r < static_cast<std::size_t>(1 + 23 * 23); ++r) {
        reply[r * 12] = 1;
        reply[r * 12 + 1] = 40;
        for (int c = 0; c < 10; ++c)
            reply[r * 12 + 2 + c] = std::log(c == 3 ? 0.9f - 0.2f * static_cast<float>(r % 23) / 23.0f : 0.011f);
    }
    live.set_tensor("live:eval.reply.evidence", make_f32_tensor({1 + 23 * 23, 12}, reply));
}
} // namespace

TEST_SUITE("gpu") {

TEST_CASE("gallery: four MNIST exemplars retain same-frame links at two sizes") {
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
        {"stroke_evidence", "conv_layers", .12, .32, .40, .48},
        {"digit_occlusion", "probe_stage", .24, .52, .33, .58},
        {"spatial_invariance", "probe_stage", .24, .52, .28, .56},
    };
    for (const auto& spec : specs) {
        CAPTURE(spec.name);
        auto session = open_test_session(ws);
        auto& s = *session;
        auto live = make_synthetic_mnist_source();
        if (std::string(spec.name) == "stroke_evidence") set_synthetic_evidence_reply(*live);
        s.data_sources().set(caliper_builder::CatalogKind::live, live);
        const std::string text = read_text_file(mnist / "instruments" / spec.name / (std::string(spec.name) + ".blueprint.toml"));
        invoke_ok(s, "blueprint.new", {{"title", "Exemplar Check"}});
        invoke_ok(s, "blueprint.set_text", {{"text", text}});
        const auto bp = s.open_blueprint();
        REQUIRE(bp.has_value());
        if (std::string(spec.name) == "class_separation") {
            seed_class_separation_history(s.history(), bp->blueprint);
            s.values().set_cursor(s.history().cursor());
        } else if (std::string(spec.panel) == "probe_stage") {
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
            if (std::string(spec.panel) == "probe_stage") {
                gestures[0]["fy"] = size.first == 960 ? .48 : .42;
                gestures[0]["fy2"] = size.first == 960 ? .54 : .48;
            }
            if (std::string(spec.name) == "stroke_evidence") {
                if (size.first == 1440) {
                    // The 58/42 top split narrows conv_layers at 1440 so the conv1 mosaic spans y=96..166 of 485 px; aim inside row 1.
                    gestures[0]["fy"] = .25;
                    gestures[0]["fy2"] = .25;
                }
                gestures.push_back({{"op", "drag"}, {"panel", "draw_pad"}, {"fx", .40}, {"fy", .30},
                                    {"fx2", .65}, {"fy2", .40}, {"frames", 4}});
            }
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
            }
        }
        const bool probe = std::string(spec.panel) == "probe_stage";
        const std::string png = render_blueprint_png(c, s, ws, bp->blueprint, 960, 600, probe ? 160 : 4,
            probe ? std::function<void(const caliper_ui::UiCommandCall&)>([&](const auto& call) { evaluate_gallery_batch(*live, call); })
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
