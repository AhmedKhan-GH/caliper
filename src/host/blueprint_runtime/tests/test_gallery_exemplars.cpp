#include "exemplar_test_support.h"

#include <caliper_builder/session/evaluation_scope.h>

using namespace exemplar_test;

namespace {
// The affine expansion of a scores request, in the order of the reference code of Engstrom and others (padded by
// half the size, rotated about the center, translated with a second bilinear resample, cropped to the center).
constexpr int kPad = 14;
constexpr int kCanvas = 28 + 2 * kPad;

double canvas_pixel(const std::vector<double>& a, int col, int row) {
    return (col < 0 || col >= kCanvas || row < 0 || row >= kCanvas) ? 0.0 : a[static_cast<std::size_t>(row * kCanvas + col)];
}

double bilinear(const std::vector<double>& a, double ix, double iy) {
    const int x0 = static_cast<int>(std::floor(ix)), y0 = static_cast<int>(std::floor(iy));
    const double fx = ix - x0, fy = iy - y0;
    return canvas_pixel(a, x0, y0) * (1 - fx) * (1 - fy) + canvas_pixel(a, x0 + 1, y0) * fx * (1 - fy) +
           canvas_pixel(a, x0, y0 + 1) * (1 - fx) * fy + canvas_pixel(a, x0 + 1, y0 + 1) * fx * fy;
}

std::vector<float> affine_row(const float* x, double dx, double dy, double degrees, double fill) {
    const double rad = degrees * 3.14159265358979323846 / 180.0;
    const double c = std::cos(rad), s = std::sin(rad), mid = (kCanvas - 1) / 2.0;
    std::vector<double> canvas(kCanvas * kCanvas, 0.0), turned(kCanvas * kCanvas, 0.0);
    for (int row = 0; row < 28; ++row)
        for (int col = 0; col < 28; ++col) canvas[static_cast<std::size_t>((row + kPad) * kCanvas + col + kPad)] = x[row * 28 + col] - fill;
    for (int row = 0; row < kCanvas; ++row)
        for (int col = 0; col < kCanvas; ++col)
            turned[static_cast<std::size_t>(row * kCanvas + col)] =
                bilinear(canvas, c * (col - mid) - s * (row - mid) + mid, s * (col - mid) + c * (row - mid) + mid);
    std::vector<float> out(784);
    for (int oy = 0; oy < 28; ++oy)
        for (int ox = 0; ox < 28; ++ox)
            out[static_cast<std::size_t>(oy * 28 + ox)] = static_cast<float>(bilinear(turned, ox + kPad - dx, oy + kPad - dy) + fill);
    return out;
}

// The gallery uses a deterministic distance classifier, not saved or invented MNIST model scores.
// Every reply comes from the piece's actual normalized input buffer.
void evaluate_gallery_batch(SyntheticMnistLiveSource& live, const caliper_ui::UiCommandCall& call) {
    if (call.name != "run.eval") return;
    // The probes send a float buffer. The Decision Boundary stage sends a number array.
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
    std::size_t rows = input.size() / 784;
    if (call.args.contains("expand") && call.args["expand"].contains("affine")) {
        const auto& a = call.args["expand"]["affine"];
        const double fill = a.at("fill").get<double>();
        std::vector<float> expanded(input.begin(), input.begin() + 784);
        for (const double dx : a.at("dx"))
            for (const double dy : a.at("dy"))
                for (const double deg : a.at("angles")) {
                    const auto row = affine_row(input.data(), dx, dy, deg, fill);
                    expanded.insert(expanded.end(), row.begin(), row.end());
                }
        input = std::move(expanded);
        rows = input.size() / 784;
    }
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
    if (call.args.value("reply", std::string("full")) == "scores") {
        // A scores reply: the tag, the step, then the log-probabilities of each row.
        std::vector<float> reply(rows * 12);
        for (std::size_t row = 0; row < rows; ++row) {
            reply[row * 12] = static_cast<float>(call.args.at("tag").get<int>());
            reply[row * 12 + 1] = 40;
            for (int label = 0; label < 10; ++label)
                reply[row * 12 + 2 + static_cast<std::size_t>(label)] = std::log(std::max(probs[row * 10 + static_cast<std::size_t>(label)], 1.17549435e-38f));
        }
        const std::string key = call.args.value("key", std::string());
        live.set_tensor(key.empty() ? "live:eval.reply" : "live:eval.reply." + key, make_f32_tensor({static_cast<int64_t>(rows), 12}, reply));
        return;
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
    // Decision Boundary also reads the logits and the fc1 values of each row. The logits are log probabilities, and the fc1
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

void set_synthetic_stroke_replies(SyntheticMnistLiveSource& live, const blueprint::Blueprint& bp) {
    const std::string full_id(32, 'a');
    const auto publish = [&](const std::string& key, const std::string& id, bool scores,
                             const std::vector<std::pair<std::string, caliper_builder::TensorData>>& tensors) {
        json header{{"format", "instrument_eval/1"}, {"id", id}, {"step", 40},
                    {"views", json::array()}, {"single", !scores}};
        if (scores) header["parent"] = full_id;
        for (const auto& [role, tensor] : tensors) header["views"].push_back({role, tensor.shape()});
        const std::string bytes = header.dump();
        std::vector<float> packed{static_cast<float>(bytes.size())};
        for (unsigned char byte : bytes) packed.push_back(float(byte));
        for (const auto& [role, tensor] : tensors) {
            for (std::uint64_t i = 0; i < tensor.numel(); ++i) packed.push_back(tensor.element(i));
        }
        const std::string catalog = std::string(scores ? caliper_builder::kOwnedEvalPrefix
                                                      : caliper_builder::kOwnedSingleEvalPrefix) +
                                    caliper_builder::evaluation_lane(bp.evaluation_owner, key, scores);
        live.set_tensor(catalog, make_f32_tensor({1, static_cast<std::int64_t>(packed.size())}, packed));
    };
    std::vector<std::pair<std::string, caliper_builder::TensorData>> full;
    for (const char* role : {"input", "classification", "conv1.act", "conv2.act", "dropout1.act",
                             "fc1.act", "dropout2.act", "fc2.act", "probs"})
        full.emplace_back(role, live.read(std::string("live:eval.single.") + role, {}).tensor);
    publish("", full_id, false, full);

    // The keyed scores reply of the Evidence panel: tag 1, step 40, 6 px square.
    std::vector<float> reply(static_cast<std::size_t>(1 + 23 * 23) * 12, 0.0f);
    for (std::size_t r = 0; r < static_cast<std::size_t>(1 + 23 * 23); ++r) {
        reply[r * 12] = 1;
        reply[r * 12 + 1] = 40;
        for (int c = 0; c < 10; ++c)
            reply[r * 12 + 2 + c] = std::log(c == 3 ? 0.9f - 0.2f * static_cast<float>(r % 23) / 23.0f : 0.011f);
    }
    publish("evidence", std::string(32, 'b'), true, {{"reply", make_f32_tensor({1 + 23 * 23, 12}, reply)}});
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
        {"class_separation", "class_projection", .7943925234, .4669867947, .8273925234, .4959867947},
        {"stroke_evidence", "conv_layers", .12, .32, .40, .48},
        {"decision_boundary", "morph_stage", .35, .49, .65, .49},
        {"digit_occlusion", "probe_stage", .24, .52, .33, .58},
        {"spatial_robustness", "landscape", .55, .30, .60, .36},
    };
    for (const auto& spec : specs) {
        CAPTURE(spec.name);
        const bool stroke = std::string(spec.name) == "stroke_evidence";
        auto session = open_test_session(ws, stroke);
        auto& s = *session;
        auto live = make_synthetic_mnist_source();
        s.data_sources().set(caliper_builder::CatalogKind::live, live);
        const std::string text = read_text_file(mnist / "instruments" / spec.name / (std::string(spec.name) + ".blueprint.toml"));
        invoke_ok(s, "blueprint.new", {{"title", "Exemplar Check"}});
        invoke_ok(s, "blueprint.set_text", {{"text", text}});
        const auto bp = s.open_blueprint();
        REQUIRE(bp.has_value());
        if (stroke) set_synthetic_stroke_replies(*live, bp->blueprint);
        if (std::string(spec.name) == "class_separation") {
            seed_class_separation_history(s.history(), bp->blueprint);
            s.values().set_cursor(s.history().cursor());
        } else if (std::string(spec.name) == "spatial_robustness") {
            seed_spatial_robustness_history(s.history(), bp->blueprint);
            s.values().set_cursor(s.history().cursor());
        } else if (std::string(spec.panel) == "probe_stage" || std::string(spec.name) == "decision_boundary") {
            // The gallery classifier evaluates the model at checkpoint 40.
            s.history().append_view("live:loss", 40, live->read("live:loss", {}).tensor, true);
            if (std::string(spec.name) == "decision_boundary") {
                const auto meta = live->read("live:program.probe_digit_meta", {});
                s.history().append_view("live:program.probe_digit_meta", 40, meta.tensor);
            }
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
                // The class 2 handle has a different position at 960x600.
                if (size.first == 960) {
                    gestures[0]["fx"] = .7216981132;
                    gestures[0]["fy"] = .5347091932;
                    gestures[0]["fx2"] = .7896981132;
                    gestures[0]["fy2"] = .5117091932;
                }
                gestures.push_back({{"op", "key"}, {"key", "LeftArrow"}, {"expect_linked_change", true}});
            } else if (std::string(spec.name) != "spatial_robustness") {
                gestures[0]["expect_linked_change"] = true;
            }
            if (std::string(spec.name) == "decision_boundary") {
                gestures[0]["x"] = size.first * (0.28 + 0.72 * .35);
                gestures[0]["y"] = 230;
                gestures[0]["x2"] = size.first * (0.28 + 0.72 * .65);
                gestures[0]["y2"] = 230;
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
            }
            if (std::string(spec.name) == "spatial_robustness") {
                // A drag of the digit, which needs no evaluation: the check runs with no model to answer the
                // landscape's requests, so the map is empty and a drag on it changes nothing.
                gestures[0]["fx"] = .18;
                gestures[0]["fx2"] = .22;
                gestures[0]["fy"] = size.first == 960 ? .46 : .48;
                gestures[0]["fy2"] = size.first == 960 ? .46 : .48;
            }
            if (std::string(spec.name) == "stroke_evidence") {
                gestures.push_back({{"op", "drag"}, {"panel", "draw_pad"}, {"fx", .40}, {"fy", .30},
                                    {"fx2", .65}, {"fy2", .40}, {"frames", 4}});
            }
            const json result = invoke_ok(s, "blueprint.check", {{"width", size.first}, {"height", size.second}, {"gestures", gestures}});
            INFO("runtime=" << result["runtime_errors"].dump() << " lint=" << result["lint"].dump()
                 << " clipped=" << result["clipped_text"].dump() << " overlap=" << result["overlapping_text"].dump()
                 << " missing=" << result["missing_sources"].dump() << " empty=" << result["empty_sources"].dump()
                 << " nan=" << result["nan_values"].dump());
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
                if (std::string(spec.name) == "decision_boundary")
                    CHECK(contains_str(frame["changed_panels"], "digit_selector"));
            }
        }
        const bool evaluates = std::string(spec.panel) == "probe_stage" || std::string(spec.name) == "decision_boundary" ||
                               std::string(spec.name) == "spatial_robustness";
        const std::string png = render_blueprint_png(c, s, ws, bp->blueprint, 960, 600, evaluates ? 160 : 4,
            evaluates ? std::function<void(const caliper_ui::UiCommandCall&)>([&](const auto& call) { evaluate_gallery_batch(*live, call); })
                  : std::function<void(const caliper_ui::UiCommandCall&)>{});
        if (std::string(spec.panel) == "probe_stage") CHECK(state_num(s.values(), "completed") > 0);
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
