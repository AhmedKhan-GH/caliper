// Gesture replay and gallery verification tests (PR 1, M15).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"
#include "env_gen.h"
#include "export_service.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include "live/live_scene.h"
#include "scene/camera.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <stb_image.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace caliper_host;
using namespace blueprint_test;
namespace blueprint = caliper_builder::blueprint;
namespace pg = caliper_builder::programs;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_binary_file(const fs::path& p, const std::string& bytes) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    REQUIRE_MESSAGE(out.good(), "failed to open " << p.string());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    REQUIRE_MESSAGE(out.good(), "failed to write " << p.string());
}

std::string decode_base64(const std::string& in) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    uint32_t buf = 0;
    int bits = 0;
    for (char c : in) {
        const int v = val(c);
        if (v < 0) continue;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>((buf >> bits) & 0xffu);
        }
    }
    return out;
}

bool decode_png_rgba(const std::string& png_bytes, int* out_w, int* out_h, std::vector<uint8_t>* out_rgba) {
    int w = 0, h = 0, comp = 0;
    unsigned char* px = stbi_load_from_memory(
        reinterpret_cast<const stbi_uc*>(png_bytes.data()), static_cast<int>(png_bytes.size()), &w, &h, &comp, 4);
    if (!px) return false;
    *out_w = w;
    *out_h = h;
    out_rgba->assign(px, px + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u);
    stbi_image_free(px);
    return true;
}

double image_diff_ratio(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int channel_tol = 4) {
    if (a.size() != b.size() || a.empty()) return 1.0;
    const std::size_t n_px = a.size() / 4u;
    std::size_t diff = 0;
    for (std::size_t i = 0; i < n_px; ++i) {
        const std::size_t idx = i * 4u;
        const int dr = std::abs(static_cast<int>(a[idx + 0]) - static_cast<int>(b[idx + 0]));
        const int dg = std::abs(static_cast<int>(a[idx + 1]) - static_cast<int>(b[idx + 1]));
        const int db = std::abs(static_cast<int>(a[idx + 2]) - static_cast<int>(b[idx + 2]));
        if (dr > channel_tol || dg > channel_tol || db > channel_tol) ++diff;
    }
    return static_cast<double>(diff) / static_cast<double>(n_px);
}

blueprint::Piece make_inline_ui_piece(std::string name, std::string luau_src) {
    blueprint::Piece p;
    p.name = std::move(name);
    p.version = 1;
    p.ui = blueprint::Ui{16.0};
    p.files["ui.luau"] = std::move(luau_src);
    p.hash = pg::piece_hash(p);
    return p;
}

blueprint::StateVar make_num_state(std::string id, double init = 0.0) {
    blueprint::StateVar s;
    s.id = std::move(id);
    s.type = blueprint::StateType::number;
    s.default_value = init;
    return s;
}

double state_num(const caliper_builder::ValueStore& v, const std::string& id, double fb = 0.0) {
    blueprint::Reference r;
    r.kind = blueprint::Reference::Kind::state;
    r.target = id;
    const nlohmann::json j = v.value(r);
    return j.is_number() ? j.get<double>() : fb;
}

caliper_builder::TensorData make_f32_tensor(const std::vector<int64_t>& shape, const std::vector<float>& vals) {
    auto res = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, shape);
    REQUIRE_MESSAGE(res.error.ok(), res.error.message);
    REQUIRE(res.tensor.nbytes() == vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(res.tensor.mutable_data(), vals.data(), res.tensor.nbytes());
    return std::move(res.tensor);
}

// Deterministic procedural 28x28 grayscale digit stroke generator (digits 0..9).
void draw_stroke(std::vector<float>& img, float x0, float y0, float x1, float y1, float radius) {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(dx, dy) * 2.5f)));
    const float r2 = radius * radius;
    for (int s = 0; s <= steps; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(steps);
        const float cx = x0 + dx * t;
        const float cy = y0 + dy * t;
        const int ix0 = std::max(0, static_cast<int>(std::floor(cx - radius - 1.0f)));
        const int ix1 = std::min(27, static_cast<int>(std::ceil(cx + radius + 1.0f)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(cy - radius - 1.0f)));
        const int iy1 = std::min(27, static_cast<int>(std::ceil(cy + radius + 1.0f)));
        for (int y = iy0; y <= iy1; ++y) {
            for (int x = ix0; x <= ix1; ++x) {
                const float d2 = (x + 0.5f - cx) * (x + 0.5f - cx) + (y + 0.5f - cy) * (y + 0.5f - cy);
                if (d2 < r2) {
                    const float u = 1.0f - d2 / r2;
                    const float v = std::min(1.0f, u * u * (3.0f - 2.0f * u) * 1.15f);
                    float& dst = img[static_cast<std::size_t>(y * 28 + x)];
                    if (v > dst) dst = v;
                }
            }
        }
    }
}

void draw_arc(std::vector<float>& img, float cx, float cy, float rx, float ry, float a0, float a1, int segs, float r) {
    float px = cx + std::cos(a0) * rx;
    float py = cy + std::sin(a0) * ry;
    for (int i = 1; i <= segs; ++i) {
        const float a = a0 + (a1 - a0) * (static_cast<float>(i) / static_cast<float>(segs));
        const float nx = cx + std::cos(a) * rx;
        const float ny = cy + std::sin(a) * ry;
        draw_stroke(img, px, py, nx, ny, r);
        px = nx;
        py = ny;
    }
}

std::vector<float> synthetic_digit_image(int digit, int variant) {
    std::vector<float> img(784, 0.0f);
    const float sx = static_cast<float>((variant % 3) - 1) * 0.75f;
    const float sy = static_cast<float>(((variant / 3) % 3) - 1) * 0.65f;
    constexpr float kPi = 3.14159265f;
    const float r = 2.0f;
    switch (digit % 10) {
        case 0: draw_arc(img, 14 + sx, 14 + sy, 6.2f, 8.8f, 0.0f, 2.0f * kPi, 24, r); break;
        case 1:
            draw_stroke(img, 14.5f + sx, 5.5f + sy, 14.5f + sx, 22.5f + sy, r);
            draw_stroke(img, 11.0f + sx, 8.5f + sy, 14.5f + sx, 5.5f + sy, r);
            break;
        case 2:
            draw_arc(img, 14 + sx, 10 + sy, 5.5f, 4.5f, kPi * 1.05f, kPi * 2.15f, 14, r);
            draw_stroke(img, 19.2f + sx, 11.0f + sy, 8.5f + sx, 22.0f + sy, r);
            draw_stroke(img, 8.5f + sx, 22.0f + sy, 20.0f + sx, 22.0f + sy, r);
            break;
        case 3:
            draw_arc(img, 13.5f + sx, 9.5f + sy, 5.5f, 4.3f, -kPi * 0.85f, kPi * 0.45f, 14, r);
            draw_arc(img, 13.8f + sx, 18.0f + sy, 5.8f, 4.7f, -kPi * 0.45f, kPi * 0.90f, 14, r);
            break;
        case 4:
            draw_stroke(img, 17.5f + sx, 5.5f + sy, 8.0f + sx, 16.5f + sy, r);
            draw_stroke(img, 8.0f + sx, 16.5f + sy, 21.0f + sx, 16.5f + sy, r);
            draw_stroke(img, 17.5f + sx, 5.5f + sy, 17.5f + sx, 22.5f + sy, r);
            break;
        case 5:
            draw_stroke(img, 19.0f + sx, 6.0f + sy, 9.5f + sx, 6.0f + sy, r);
            draw_stroke(img, 9.5f + sx, 6.0f + sy, 9.0f + sx, 13.0f + sy, r);
            draw_arc(img, 13.8f + sx, 17.5f + sy, 5.8f, 5.0f, -kPi * 0.75f, kPi * 0.85f, 16, r);
            break;
        case 6:
            draw_arc(img, 14.5f + sx, 11.5f + sy, 5.5f, 6.2f, -kPi * 0.2f, -kPi * 1.15f, 14, r);
            draw_arc(img, 14.0f + sx, 17.5f + sy, 5.6f, 5.0f, 0.0f, 2.0f * kPi, 18, r);
            break;
        case 7:
            draw_stroke(img, 8.0f + sx, 6.0f + sy, 20.5f + sx, 6.0f + sy, r);
            draw_stroke(img, 20.5f + sx, 6.0f + sy, 12.0f + sx, 22.5f + sy, r);
            break;
        case 8:
            draw_arc(img, 14 + sx, 9.5f + sy, 4.8f, 4.0f, 0.0f, 2.0f * kPi, 16, r);
            draw_arc(img, 14 + sx, 18.0f + sy, 5.6f, 4.6f, 0.0f, 2.0f * kPi, 18, r);
            break;
        default:
            draw_arc(img, 14 + sx, 10.5f + sy, 5.4f, 4.8f, 0.0f, 2.0f * kPi, 18, r);
            draw_stroke(img, 19.2f + sx, 10.5f + sy, 16.0f + sx, 22.5f + sy, r);
            break;
    }
    return img;
}

// Deterministic [512, 10] logits at a given training progress `alpha` in [0, 1].
std::vector<float> make_probe_logits_for_alpha(float alpha) {
    std::vector<float> logits(512 * 10, -2.0f);
    for (int i = 0; i < 512; ++i) {
        const int cls = i % 10;
        const int runner_up = (cls + 3) % 10;
        const bool hard_case = (i % 37 == 5);
        const float jitter = std::sin(static_cast<float>(i) * 1.31f) * 0.45f;
        for (int c = 0; c < 10; ++c) {
            const float noise = 0.25f * std::cos(static_cast<float>(i * 7 + c * 13) * 0.37f);
            if (c == cls) {
                const float base = hard_case ? (0.4f + 1.8f * alpha) : (1.1f + 4.4f * alpha);
                logits[static_cast<std::size_t>(i * 10 + c)] = base + jitter + noise;
            } else if (c == runner_up && hard_case) {
                logits[static_cast<std::size_t>(i * 10 + c)] = (2.3f - 0.9f * alpha) + noise;
            } else {
                logits[static_cast<std::size_t>(i * 10 + c)] = (-0.5f - 1.6f * alpha) + noise;
            }
        }
    }
    return logits;
}

class SyntheticMnistLiveSource final : public caliper_builder::CatalogDataSource {
public:
    void set_tensor(const std::string& id, caliper_builder::TensorData t) {
        tensors_[id] = std::move(t);
        ++gen_;
    }
    std::uint64_t generation(const std::string& id) override { return tensors_.count(id) ? gen_ : 0; }
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest&) override {
        caliper_builder::ServedData out;
        if (const auto it = tensors_.find(id); it != tensors_.end()) {
            out.generation = gen_;
            out.tabular = false;
            out.tensor = it->second;
            return out;
        }
        out.error = caliper_builder::Error("resolve.unavailable", "Live source " + id + " is not populated.");
        return out;
    }

private:
    std::uint64_t gen_ = 1;
    std::map<std::string, caliper_builder::TensorData> tensors_;
};

std::shared_ptr<SyntheticMnistLiveSource> make_synthetic_mnist_source() {
    auto live = std::make_shared<SyntheticMnistLiveSource>();

    const std::vector<float> logits = make_probe_logits_for_alpha(1.0f);
    std::vector<float> labels(512, 0.0f);
    std::vector<float> img_top(512 * 392, 0.0f);
    std::vector<float> img_bot(512 * 392, 0.0f);
    for (int i = 0; i < 512; ++i) {
        const int cls = i % 10;
        labels[static_cast<std::size_t>(i)] = static_cast<float>(cls);
        const std::vector<float> d = synthetic_digit_image(cls, i / 10);
        std::memcpy(&img_top[static_cast<std::size_t>(i * 392)], d.data(), 392 * sizeof(float));
        std::memcpy(&img_bot[static_cast<std::size_t>(i * 392)], d.data() + 392, 392 * sizeof(float));
    }
    live->set_tensor("live:program.probe_logits", make_f32_tensor({512, 10}, logits));
    live->set_tensor("live:program.probe_labels", make_f32_tensor({512}, labels));
    live->set_tensor("live:program.probe_img_top", make_f32_tensor({512, 392}, img_top));
    live->set_tensor("live:program.probe_img_bot", make_f32_tensor({512, 392}, img_bot));

    std::vector<float> loss_vals(32), acc_vals(32);
    for (int i = 0; i < 32; ++i) {
        const float s = static_cast<float>(i + 1);
        loss_vals[static_cast<std::size_t>(i)] = 2.15f / std::sqrt(s);
        acc_vals[static_cast<std::size_t>(i)] = std::min(0.985f, 0.36f + 0.020f * s);
    }
    live->set_tensor("live:loss", make_f32_tensor({32}, loss_vals));
    live->set_tensor("live:accuracy", make_f32_tensor({32}, acc_vals));

    // Draw conv1 filters [32, 1, 3, 3].
    std::vector<float> filters(32 * 9, 0.0f);
    for (std::size_t i = 0; i < filters.size(); ++i) filters[i] = std::sin(static_cast<float>(i) * 0.43f) * 0.6f;
    live->set_tensor("live:conv1.filters", make_f32_tensor({32, 1, 3, 3}, filters));

    // Morph digit atlas [280, 224] (10 rows x 8 cols of 28x28 synthetic digits) & metadata [80, 4].
    std::vector<float> bank(280 * 224, 0.0f);
    std::vector<float> meta(80 * 4, 0.0f);
    for (int d = 0; d < 10; ++d) {
        for (int ex = 0; ex < 8; ++ex) {
            const std::vector<float> glyph = synthetic_digit_image(d, ex);
            for (int r = 0; r < 28; ++r) {
                for (int c = 0; c < 28; ++c) {
                    bank[static_cast<std::size_t>((d * 28 + r) * 224 + (ex * 28 + c))] =
                        glyph[static_cast<std::size_t>(r * 28 + c)];
                }
            }
            const int slot = d * 8 + ex;
            meta[static_cast<std::size_t>(slot * 4 + 0)] = static_cast<float>(d);
            meta[static_cast<std::size_t>(slot * 4 + 1)] = static_cast<float>(d);
            meta[static_cast<std::size_t>(slot * 4 + 2)] = 0.94f + 0.005f * static_cast<float>(ex);
            meta[static_cast<std::size_t>(slot * 4 + 3)] = static_cast<float>(slot);
        }
    }
    live->set_tensor("live:program.probe_digit_bank", make_f32_tensor({280, 224}, bank));
    live->set_tensor("live:program.probe_digit_meta", make_f32_tensor({80, 4}, meta));

    // Eval tensors (digit 3 normalized for Draw & Morph).
    const std::vector<float> digit3 = synthetic_digit_image(3, 0);
    std::vector<float> eval_in(784, 0.0f);
    for (std::size_t i = 0; i < 784; ++i) eval_in[i] = (digit3[i] - 0.1307f) / 0.3081f;
    live->set_tensor("live:eval.input", make_f32_tensor({1, 1, 28, 28}, eval_in));

    std::vector<float> conv1(32 * 26 * 26, 0.0f);
    for (int ch = 0; ch < 32; ++ch) {
        for (int r = 0; r < 26; ++r) {
            for (int c = 0; c < 26; ++c) {
                const float g = digit3[static_cast<std::size_t>((r + 1) * 28 + (c + 1))];
                const float w = 0.55f + 0.45f * std::sin(static_cast<float>(ch) * 0.41f + static_cast<float>(r) * 0.12f);
                conv1[static_cast<std::size_t>((ch * 26 + r) * 26 + c)] = std::max(0.0f, g * w + 0.08f * std::cos(static_cast<float>(ch + c)));
            }
        }
    }
    live->set_tensor("live:eval.conv1.act", make_f32_tensor({1, 32, 26, 26}, conv1));

    std::vector<float> conv2(64 * 24 * 24, 0.0f);
    for (int ch = 0; ch < 64; ++ch) {
        for (int r = 0; r < 24; ++r) {
            for (int c = 0; c < 24; ++c) {
                const float g = digit3[static_cast<std::size_t>((r + 2) * 28 + (c + 2))];
                const float w = 0.45f + 0.50f * std::cos(static_cast<float>(ch) * 0.29f - static_cast<float>(c) * 0.15f);
                conv2[static_cast<std::size_t>((ch * 24 + r) * 24 + c)] = std::max(0.0f, g * w + 0.06f);
            }
        }
    }
    live->set_tensor("live:eval.conv2.act", make_f32_tensor({1, 64, 24, 24}, conv2));

    std::vector<float> pool1(64 * 12 * 12, 0.0f);
    for (int ch = 0; ch < 64; ++ch) {
        for (int r = 0; r < 12; ++r) {
            for (int c = 0; c < 12; ++c) {
                const float g = digit3[static_cast<std::size_t>((r * 2 + 2) * 28 + (c * 2 + 2))];
                pool1[static_cast<std::size_t>((ch * 12 + r) * 12 + c)] =
                    std::max(0.0f, g * (0.6f + 0.35f * std::sin(static_cast<float>(ch) * 0.33f)));
            }
        }
    }
    live->set_tensor("live:eval.dropout1.act", make_f32_tensor({1, 64, 12, 12}, pool1));

    std::vector<float> fc1(128, 0.0f);
    for (int i = 0; i < 128; ++i) fc1[static_cast<std::size_t>(i)] = std::max(0.0f, 0.7f * std::sin(static_cast<float>(i) * 0.21f) + 0.25f);
    live->set_tensor("live:eval.fc1.act", make_f32_tensor({1, 128}, fc1));
    live->set_tensor("live:eval.dropout2.act", make_f32_tensor({1, 128}, fc1));

    std::vector<float> fc2 = {-1.2f, -0.8f, 0.4f, 4.3f, -1.5f, 0.3f, -1.0f, -0.5f, 0.2f, -0.9f};
    live->set_tensor("live:eval.fc2.act", make_f32_tensor({1, 10}, fc2));
    live->set_tensor("live:eval.output", make_f32_tensor({1, 10}, fc2));

    std::vector<float> probs = {0.004f, 0.006f, 0.022f, 0.912f, 0.003f, 0.018f, 0.005f, 0.009f, 0.015f, 0.006f};
    live->set_tensor("live:eval.probs", make_f32_tensor({1, 10}, probs));
    return live;
}

void seed_grand_tour_history(caliper_builder::StepHistory& history, const blueprint::Blueprint& bp) {
    history.configure(bp);
    const std::array<std::pair<std::int64_t, float>, 4> steps = {{
        {10, 0.10f},
        {20, 0.42f},
        {30, 0.75f},
        {40, 1.00f},
    }};
    for (const auto& [step, alpha] : steps) {
        const std::vector<float> logits = make_probe_logits_for_alpha(alpha);
        history.append("live:program.probe_logits", step, make_f32_tensor({512, 10}, logits));
    }
    caliper_builder::CursorState cur = history.cursor();
    cur.step = 40;
    cur.live = true;
    cur.playing = false;
    history.set_cursor(cur);
}

class ReplaySessionHost final : public caliper_builder::SessionHost {
public:
    ReplaySessionHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
        : renderer_(canvas), session_(session), workspace_(std::move(workspace)) {}

    caliper_builder::CommandOutput app_info() override { return fail(); }
    caliper_builder::CommandOutput app_instruments() override { return fail(); }
    caliper_builder::CommandOutput app_launch(const std::string&) override { return fail(); }
    caliper_builder::CommandOutput capture_frame() override { return fail(); }

    caliper_builder::CommandOutput render_panel(const blueprint::Blueprint& bp,
                                                const caliper_builder::PanelData& data, int width,
                                                int height) override {
        sync();
        return panel_render_output(renderer_.render_panel(bp, data, width, height));
    }

    caliper_builder::CommandOutput check_blueprint(const blueprint::Blueprint& bp,
                                                   const std::vector<caliper_builder::PanelData>& panel_data,
                                                   int width, int height) override {
        return check_blueprint(bp, panel_data, width, height, caliper_builder::BlueprintCheckOptions{});
    }

    caliper_builder::CommandOutput check_blueprint(const blueprint::Blueprint& bp,
                                                   const std::vector<caliper_builder::PanelData>& panel_data,
                                                   int width, int height,
                                                   const caliper_builder::BlueprintCheckOptions& options) override {
        sync();
        return blueprint_check_output(renderer_.check_blueprint(bp, panel_data, width, height, options));
    }

private:
    void sync() {
        renderer_.set_workspace(workspace_);
        if (session_) renderer_.set_instrument_state(&session_->values(), &session_->history());
    }
    static caliper_builder::CommandOutput fail() {
        return caliper_builder::CommandOutput::fail(caliper_builder::Error("command.not_bound", "unused in test"));
    }
    OffscreenPanelRenderer renderer_;
    caliper_builder::Session* session_ = nullptr;
    std::string workspace_;
};

json invoke_ok(caliper_builder::Session& s, const std::string& cmd, const json& args = json::object()) {
    caliper_builder::CommandInvocation inv;
    inv.name = cmd;
    inv.args = args;
    inv.origin = caliper_builder::CommandOrigin::ui;
    const caliper_builder::CommandResult r = s.invoke(std::move(inv));
    REQUIRE_MESSAGE(r.ok, cmd << " failed: " << r.error.code << ": " << r.error.message << " (" << r.error.where << ")");
    return r.result;
}

std::unique_ptr<caliper_builder::Session> open_test_session(const std::string& ws_dir) {
    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws_dir, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    return std::move(opened.session);
}

void copy_pieces_dir(const fs::path& src_root, const fs::path& dst_ws) {
    const fs::path src = src_root / "pieces";
    const fs::path dst = dst_ws / "pieces";
    std::error_code ec;
    fs::create_directories(dst, ec);
    fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    REQUIRE_MESSAGE(!ec, "copy pieces failed: " << ec.message());
}

bool contains_str(const json& arr, const std::string& want) {
    if (!arr.is_array()) return false;
    for (const auto& el : arr) {
        if (el.is_string() && el.get_ref<const std::string&>() == want) return true;
    }
    return false;
}

bool lint_has_code(const json& lint, const std::string& code) {
    if (!lint.is_array()) return false;
    for (const auto& item : lint) {
        if (item.is_object() && item.value("code", std::string()) == code) return true;
    }
    return false;
}

#if defined(__APPLE__)
void attach_metal(BlueprintRuntime& rt, BlueprintOffscreen* c) {
    rt.set_scene_layer([dev = c->native_device(), q = c->native_queue()](
                           std::unique_ptr<caliper_gfx::Backend>* owned,
                           caliper_gfx::Backend** gfx,
                           const caliper_gfx::ProgramDesc** programs,
                           std::string* err) {
        *owned = caliper_gfx::make_metal_backend(dev, q);
        if (!*owned) {
            if (err) *err = "no Metal backend";
            return false;
        }
        *gfx = owned->get();
        *programs = caliper_gfx::shaders::kMetalPrograms;
        return true;
    });
}
#endif

// Renders a full multi-panel blueprint into a 960x600 RGBA8 buffer via an isolated BlueprintRuntime.
std::string render_blueprint_png(BlueprintOffscreen* c, caliper_builder::Session& s, const std::string& workspace,
                                 const blueprint::Blueprint& bp, int width, int height) {
    REQUIRE(c->resize(width, height));
    SessionPanelSource src(s);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(workspace);
        rt->set_instrument_state(&s.values(), &s.history());
        rt->set_source(&src);
#if defined(__APPLE__)
        if (c->native_device()) attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
    });
    std::vector<uint8_t> rgba;
    std::string why;
    for (int f = 0; f < 4; ++f) {
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [f](ImGuiIO& io) {
                    if (f == 0) {
                        io.AddFocusEvent(true);
                        io.AddMouseButtonEvent(0, false);
                        io.AddMouseButtonEvent(1, false);
                        io.AddMouseButtonEvent(2, false);
                        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                    }
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 3) ? &rgba : nullptr, &why),
            why);
    }
    c->with_context([&] { rt.reset(); });
    std::string png;
    REQUIRE(export_encode_png(rgba.data(), static_cast<uint32_t>(width), static_cast<uint32_t>(height), &png));
    return png;
}

void verify_or_update_gallery_png(const fs::path& ref_path, const std::string& actual_png, int expected_w,
                                  int expected_h, bool update_mode) {
    int aw = 0, ah = 0;
    std::vector<uint8_t> actual_rgba;
    REQUIRE_MESSAGE(decode_png_rgba(actual_png, &aw, &ah, &actual_rgba), "failed to decode rendered PNG");
    CHECK(aw == expected_w);
    CHECK(ah == expected_h);
    CHECK_MESSAGE(actual_png.size() < 200u * 1024u,
                  ref_path.filename().string() << " PNG size " << actual_png.size() << " exceeds 200 KB cap");

    if (update_mode) {
        write_binary_file(ref_path, actual_png);
        std::fprintf(stderr, "[GALLERY] wrote %s (%zu bytes, %dx%d)\n", ref_path.string().c_str(), actual_png.size(),
                     aw, ah);
        return;
    }

    REQUIRE_MESSAGE(fs::exists(ref_path), "missing gallery reference PNG: " << ref_path.string());
    const std::string ref_bytes = read_text_file(ref_path);
    int rw = 0, rh = 0;
    std::vector<uint8_t> ref_rgba;
    REQUIRE_MESSAGE(decode_png_rgba(ref_bytes, &rw, &rh, &ref_rgba), "failed to decode reference PNG");
    REQUIRE(rw == expected_w);
    REQUIRE(rh == expected_h);
    const double diff = image_diff_ratio(ref_rgba, actual_rgba, 4);
    INFO("gallery=" << ref_path.string() << " diff_ratio=" << diff);
    CHECK(diff <= 0.005);
}

std::string make_two_panel_inline_blueprint(const std::string& title, const std::string& state_id, double init_val,
                                            const std::string& a_name, const std::string& a_luau,
                                            const std::string& b_name, const std::string& b_luau) {
    blueprint::Piece pa = make_inline_ui_piece(a_name, a_luau);
    blueprint::Piece pb = make_inline_ui_piece(b_name, b_luau);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = title;
    bp.states.push_back(make_num_state(state_id, init_val));

    blueprint::Panel p1;
    p1.id = "driver";
    p1.primitive = blueprint::Primitive::ui;
    p1.title = "Driver";
    bp.panels.push_back(p1);

    blueprint::Panel p2;
    p2.id = "viewer";
    p2.primitive = blueprint::Primitive::ui;
    p2.title = "Viewer";
    bp.panels.push_back(p2);

    bp.pieces.push_back(pa);
    bp.pieces.push_back(pb);

    blueprint::Program prog1;
    prog1.id = "driver_ui";
    prog1.panel = "driver";
    prog1.piece = blueprint::PieceRef{pa.name, pa.version, pa.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog1);

    blueprint::Program prog2;
    prog2.id = "viewer_ui";
    prog2.panel = "viewer";
    prog2.piece = blueprint::PieceRef{pb.name, pb.version, pb.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog2);

    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {55.0, 45.0};
    root.children = {blueprint::LayoutNode::of_panel("driver"), blueprint::LayoutNode::of_panel("viewer")};
    bp.layout = std::move(root);

    return blueprint::to_toml(bp);
}

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("spike1: offscreen input injection across ImGui, ImPlot, VectorSurface, UiSceneHost, and keys") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(800, 600));

    const std::string luau = R"luau(
--!strict
local clicks = 0
local knob_x = 60.0
local dragging_knob = false
local wheel_sum = 0.0
local line_x = 0.5
local pick_count = 0

return {
    draw = function(ctx: UiContext): ()
        state.set("last_dt", ctx.dt)
        if ui.button("Act", 120, 28) then
            clicks += 1
            state.set("btn_clicks", clicks)
        end

        local inp = canvas.begin("vec", 320, 120)
        canvas.rect_filled(0, 0, 320, 120, theme.deep)
        if inp.wheel ~= 0 then
            wheel_sum += inp.wheel
            state.set("wheel_sum", wheel_sum)
        end
        local lp = canvas.local_pointer()
        if lp.pressed and inp.hit == "knob" then
            dragging_knob = true
        end
        if dragging_knob and lp.dragging then
            knob_x = math.clamp(lp.x, 12, 308)
            state.set("knob_x", knob_x)
        elseif dragging_knob and lp.released then
            dragging_knob = false
        end
        canvas.circle_filled(knob_x, 60, 14, theme.accent, { id = "knob", hit_padding = 4 })
        canvas.finish()

        if plot.begin("P", { width = 320, height = 140, x_min = 0, x_max = 1, y_min = 0, y_max = 1, legend = false }) then
            plot.line("s", { 0, 1 }, { 0.2, 0.8 })
            local nx, changed = plot.drag_line_x(1, line_x)
            if changed then
                line_x = nx
                state.set("line_x", line_x)
            end
            plot.finish()
        end

        if scene.begin("sc2d", 200, 160, { center_x = 0, center_y = 0, half_height = 1, interactive = false }) then
            scene.points("pts", { xs = { 0.0 }, ys = { 0.0 }, color = theme.accent, size = 32.0 })
            local r = scene.rect()
            state.set("sc_rx", r.x)
            state.set("sc_ry", r.y)
            local si = scene.finish()
            if si.pick and si.pick.entity == "pts" then
                pick_count += 1
                state.set("pick_count", pick_count)
            end
        end
        ui.same_line()
        if scene.begin("sc3d", 200, 160, { camera = "orbit", distance = 3.0, interactive = true }) then
            scene.points("pts3", { xs = { 0.0 }, ys = { 0.0 }, zs = { 0.0 }, color = theme.accent, size = 18.0 })
            local r = scene.rect()
            state.set("sc3_rx", r.x)
            state.set("sc3_ry", r.y)
            scene.finish()
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("spike1_piece", luau);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel p;
    p.id = "main";
    p.primitive = blueprint::Primitive::ui;
    p.title = "Spike 1";
    bp.panels.push_back(p);
    for (const char* sid : {"last_dt", "btn_clicks", "knob_x", "wheel_sum", "line_x",
                            "sc_rx", "sc_ry", "pick_count", "sc3_rx", "sc3_ry"}) {
        bp.states.push_back(
            make_num_state(sid, sid == std::string("knob_x") ? 60.0 : (sid == std::string("line_x") ? 0.5 : 0.0)));
    }
    blueprint::Control tr;
    tr.id = "transport";
    tr.kind = blueprint::ControlKind::transport;
    tr.bind = "cursor";
    bp.controls.push_back(tr);

    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "spike1_ui";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;
    blueprint::Source dummy_src;
    dummy_src.id = "s";
    dummy_src.catalog = "live:s";
    dummy_src.history = 16;
    bp.sources.push_back(dummy_src);
    history.configure(bp);
    auto t = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, {1}).tensor;
    for (int step = 10; step <= 40; step += 10) history.append("live:s", step, t);

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated();
        rt->set_instrument_state(&values, &history);
#if defined(__APPLE__)
        attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
    });

    auto step_frame = [&](float dt, const std::function<void(ImGuiIO&)>& in) {
        std::string why;
        REQUIRE_MESSAGE(
            c->render_step(dt, in, [&](const ImRect& area) { rt->draw(area, c->look()); }, nullptr, &why),
            why);
    };

    for (int i = 0; i < 3; ++i) {
        step_frame(1.0f / 60.0f, [](ImGuiIO& io) {
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            io.AddMouseButtonEvent(0, false);
            io.AddMouseButtonEvent(1, false);
            io.AddMouseButtonEvent(2, false);
        });
    }

    step_frame(0.05f, nullptr);
    CHECK(state_num(values, "last_dt") == doctest::Approx(0.05).epsilon(1e-4));

    const auto out0 = rt->ui_panel_output("main");
    REQUIRE(out0.has_value());
    REQUIRE_MESSAGE(out0->error.ok(), out0->error.code << ": " << out0->error.message);
    float btn_x = 0, btn_y = 0, vec_x = 0, vec_y = 0;
    for (const auto& w : out0->widgets) {
        if (w.label == "Act") { btn_x = w.rect[0] + w.rect[2] * 0.5f; btn_y = w.rect[1] + w.rect[3] * 0.5f; }
        if (w.kind == "canvas" && w.label == "vec") { vec_x = w.rect[0]; vec_y = w.rect[1]; }
    }
    REQUIRE(btn_x > 0.0f);
    REQUIRE(vec_x >= 0.0f);

    // Pre-hover frame before button-down hits VectorSurface knob cleanly.
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(vec_x + 60.0f, vec_y + 60.0f); });
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(vec_x + 180.0f, vec_y + 60.0f); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    CHECK(state_num(values, "knob_x") == doctest::Approx(180.0).epsilon(2.0));

    // Wheel on VectorSurface canvas.
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMouseWheelEvent(0.0f, 2.0f); });
    CHECK(state_num(values, "wheel_sum") == doctest::Approx(2.0).epsilon(0.01));

    // ImGui button click.
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(btn_x, btn_y); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    CHECK(state_num(values, "btn_clicks") == 1.0);

    // ImPlot drag_line_x.
    float plot_x = vec_x + 160.0f;
    float plot_y = vec_y + 120.0f + 70.0f;
    double line_before = state_num(values, "line_x");
    for (float off = -20.0f; off <= 40.0f && std::fabs(state_num(values, "line_x") - line_before) < 0.05; off += 6.0f) {
        step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(plot_x + off, plot_y); });
        step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
        step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(plot_x + off + 50.0f, plot_y); });
        step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    }
    CHECK(state_num(values, "line_x") > line_before + 0.1);

#if defined(__APPLE__)
    // UiSceneHost 2D GPU click pick (delivers on +1 extra frame).
    const float sc_cx = static_cast<float>(state_num(values, "sc_rx")) + 100.0f;
    const float sc_cy = static_cast<float>(state_num(values, "sc_ry")) + 80.0f;
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(sc_cx, sc_cy); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    int extra_frames = 0;
    while (state_num(values, "pick_count") < 1.0 && extra_frames < 5) {
        ++extra_frames;
        step_frame(1.0f / 60.0f, nullptr);
    }
    CHECK(state_num(values, "pick_count") == 1.0);
    CHECK(extra_frames == 1);

    // UiSceneHost 3D orbit drag.
    const float sc3_cx = static_cast<float>(state_num(values, "sc3_rx")) + 100.0f;
    const float sc3_cy = static_cast<float>(state_num(values, "sc3_ry")) + 80.0f;
    caliper_live_views::SceneView* sv3 = rt->ui_viewport_scene("main", "sc3d");
    REQUIRE(sv3 != nullptr);
    const auto* orb_before = std::get_if<caliper_scene::Orbit>(&sv3->camera());
    REQUIRE(orb_before != nullptr);
    const double az0 = orb_before->azimuth;
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(sc3_cx, sc3_cy); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    step_frame(1.0f / 60.0f, [&](ImGuiIO& io) { io.AddMousePosEvent(sc3_cx + 45.0f, sc3_cy - 20.0f); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    const auto* orb_after = std::get_if<caliper_scene::Orbit>(&sv3->camera());
    REQUIRE(orb_after != nullptr);
    CHECK(std::fabs(orb_after->azimuth - az0) > 0.05);
#endif

    // Keyboard LeftArrow steps cursor from 40 -> 30.
    CHECK(history.cursor().step == 40);
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddKeyEvent(ImGuiKey_LeftArrow, true); });
    step_frame(1.0f / 60.0f, [](ImGuiIO& io) { io.AddKeyEvent(ImGuiKey_LeftArrow, false); });
    CHECK(history.cursor().step == 30);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("gesture_replay: Grand Tour replayed drag updates linked panels in same frame without mutating session") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const fs::path mnist_dir = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";
    const fs::path gt_path = mnist_dir / "instruments/grand_tour/grand_tour.blueprint.toml";
    REQUIRE(fs::exists(gt_path));

    const std::string ws = fresh_dir("grand_tour_replay");
    copy_pieces_dir(mnist_dir, ws);

    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto live = make_synthetic_mnist_source();
    s.data_sources().set(caliper_builder::CatalogKind::live, live);

    const std::string gt_toml = read_text_file(gt_path);
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Projection Replay"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", gt_toml}}).contains("diff"));
    const auto open_bp = s.open_blueprint();
    REQUIRE(open_bp.has_value());
    seed_grand_tour_history(s.history(), open_bp->blueprint);
    s.values().set_cursor(s.history().cursor());

    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    // Record live session state before replay to confirm blueprint.check is strictly non-mutating.
    const caliper_builder::CursorState live_cur_before = s.history().cursor();
    const double live_digit_before = state_num(s.values(), "selected_digit", -1.0);
    REQUIRE(live_cur_before.step == 40);
    REQUIRE(live_cur_before.live == true);
    REQUIRE(live_digit_before == 259.0);

    // Replay:
    //  step 0: drag class 0 axis handle inside class_projection (direct vector/scene interaction)
    //  step 1: step back via LeftArrow transport key -> updates cursor -> both class_projection and digit_inspector change on same frame
    //  step 2: drag step timeline / step back again -> updates both panels on same frame
    const json gestures = json::array({
        {{"op", "drag"}, {"panel", "class_projection"}, {"fx", 0.50}, {"fy", 0.41}, {"fx2", 0.66}, {"fy2", 0.56}, {"frames", 4}},
        {{"op", "key"}, {"key", "LeftArrow"}, {"expect_linked_change", true}},
        {{"op", "key"}, {"key", "LeftArrow"}, {"expect_linked_change", true}},
    });

    const json res = invoke_ok(s, "blueprint.check", {{"width", 1440}, {"height", 900}, {"gestures", gestures}});
    INFO("grand_tour_replay=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].is_array());
    REQUIRE(res["replay"].size() == 3);

    // Step 0: Class-axis drag moves points inside class_projection without breaking any links.
    CHECK(res["replay"][0]["op"] == "drag");
    CHECK(res["replay"][0]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][0]["changed_panels"], "class_projection"));

    // Steps 1 and 2: Linked cursor scrub updates both class_projection and digit_inspector on the exact same frame.
    for (int step_idx : {1, 2}) {
        const json& sr = res["replay"][step_idx];
        CHECK(sr["mutated_links"] == true);
        CHECK(sr["linked_changed"] == true);
        CHECK(contains_str(sr["changed_panels"], "class_projection"));
        CHECK(contains_str(sr["changed_panels"], "digit_inspector"));

        int w = 0, h = 0;
        std::vector<uint8_t> rgba;
        const std::string png = decode_base64(sr["png_base64"].get<std::string>());
        REQUIRE(decode_png_rgba(png, &w, &h, &rgba));
        CHECK(w == 1440);
        CHECK(h == 900);
    }

    // Live session state must remain completely untouched after blueprint.check replay.
    const caliper_builder::CursorState live_cur_after = s.history().cursor();
    CHECK(live_cur_after.step == live_cur_before.step);
    CHECK(live_cur_after.live == live_cur_before.live);
    CHECK(state_num(s.values(), "selected_digit", -1.0) == live_digit_before);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gesture_replay: broken-link pieces fail with blueprint.lint_broken_link") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("broken_link_replay");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string driver_writes_luau = R"luau(
--!strict
local dragging = false
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        local _ = canvas.begin("drv", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.pressed then
            dragging = true
        end
        if dragging and lp.down then
            local nv = math.clamp(lp.x / cw, 0.0, 1.0)
            if math.abs(nv - v) > 1e-4 then
                v = nv
                state.set("target_val", v)
            end
        elseif not lp.down then
            dragging = false
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * v, 24, theme.accent)
        canvas.circle_filled(16 + (cw - 32) * v, ch * 0.5, 10, theme.text)
        canvas.finish()
    end,
}
)luau";

    // Case A: viewer reads state.get("target_val") statically, but ignores it when drawing (auto-flagged!).
    {
        const std::string broken_viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _ignored = state.get("target_val")
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("brk", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(20, 40, 80, 30, theme.line)
        canvas.text(20, 14, "Static Broken Readout", theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";
        const std::string toml = make_two_panel_inline_blueprint(
            "Broken Link Ignored", "target_val", 0.2, "drv_ok", driver_writes_luau, "vw_broken", broken_viewer_luau);
        const json gestures = json::array({
            {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.20}, {"fy", 0.50}, {"fx2", 0.80}, {"fy2", 0.50}, {"frames", 4}},
        });
        const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO("caseA=" << res["lint"].dump());
        CHECK(res["ok"] == false);
        REQUIRE(res["replay"].size() == 1);
        CHECK(res["replay"][0]["mutated_links"] == true);
        CHECK(res["replay"][0]["linked_changed"] == false);
        CHECK(lint_has_code(res["lint"], "blueprint.lint_broken_link"));
    }

    // Case B: viewer deliberately lags behind by 1 frame (auto-flagged on first mutated frame!).
    {
        const std::string lagged_viewer_luau = R"luau(
--!strict
local delayed_val = 0.2
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local cur = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("lag", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * delayed_val, 28, theme.accent)
        canvas.text(16, 14, string.format("Lagged %.2f", delayed_val), theme.text, { mono = true })
        canvas.finish()
        delayed_val = cur
    end,
}
)luau";
        const std::string toml = make_two_panel_inline_blueprint(
            "Broken Link 1-Frame Lag", "target_val", 0.2, "drv_ok2", driver_writes_luau, "vw_lag", lagged_viewer_luau);
        const json gestures = json::array({
            {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.20}, {"fy", 0.50}, {"fx2", 0.80}, {"fy2", 0.50}, {"frames", 4}},
        });
        const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO("caseB=" << res["lint"].dump());
        CHECK(res["ok"] == false);
        REQUIRE(res["replay"].size() == 1);
        CHECK(res["replay"][0]["mutated_links"] == true);
        CHECK(res["replay"][0]["linked_changed"] == false);
        CHECK(lint_has_code(res["lint"], "blueprint.lint_broken_link"));
    }

    // Case C: driver forgets to call state.set (updates only a local variable), caught by expect_linked_change=true.
    {
        const std::string local_only_driver_luau = R"luau(
--!strict
local dragging = false
local local_v = 0.2
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("loc", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.pressed then dragging = true end
        if dragging and lp.down then
            local_v = math.clamp(lp.x / cw, 0.0, 1.0)
        elseif not lp.down then
            dragging = false
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * local_v, 24, theme.accent)
        canvas.finish()
    end,
}
)luau";
        const std::string good_viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("okv", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * v, 28, theme.accent)
        canvas.text(16, 14, string.format("Val %.2f", v), theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";
        const std::string toml = make_two_panel_inline_blueprint(
            "Broken Link Local Only", "target_val", 0.2, "drv_local", local_only_driver_luau, "vw_good", good_viewer_luau);
        const json gestures = json::array({
            {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.20}, {"fy", 0.50}, {"fx2", 0.80}, {"fy2", 0.50}, {"frames", 4}, {"expect_linked_change", true}},
        });
        const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
        INFO("caseC=" << res["lint"].dump());
        CHECK(res["ok"] == false);
        REQUIRE(res["replay"].size() == 1);
        CHECK(res["replay"][0]["mutated_links"] == false);
        CHECK(res["replay"][0]["linked_changed"] == false);
        CHECK(lint_has_code(res["lint"], "blueprint.lint_broken_link"));
    }

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gesture_replay: click-only Luau error fails blueprint.check and populates runtime_errors") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("click_error_replay");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string click_throws_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("clk_err", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        local clicked = lp.pressed
        if lp.dragging then
            state.set("target_val", math.clamp(lp.x / cw, 0.0, 1.0))
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * v, 24, theme.accent)
        canvas.finish()
        if clicked then
            error("click_boom")
        end
    end,
}
)luau";

    const std::string viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("clk_vw", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * v, 28, theme.accent)
        canvas.text(16, 14, string.format("Val %.2f", v), theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";

    const std::string toml = make_two_panel_inline_blueprint(
        "Click Runtime Error", "target_val", 0.2, "drv_click_err", click_throws_luau, "vw_click_err", viewer_luau);

    // Without gestures, the piece renders cleanly.
    const json static_res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}});
    INFO("static_lint=" << static_res["lint"].dump());
    CHECK(static_res["ok"] == true);
    CHECK(static_res["runtime_errors"].empty());

    // Replaying a click triggers the Luau error and fails blueprint.check via runtime_errors.
    const json gestures = json::array({
        {{"op", "click"}, {"panel", "driver"}, {"fx", 0.50}, {"fy", 0.50}},
    });
    const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
    INFO("click_runtime_errors=" << res["runtime_errors"].dump());
    CHECK(res["ok"] == false);
    CHECK(res["lint"].empty());
    REQUIRE(res["runtime_errors"].is_array());
    REQUIRE_FALSE(res["runtime_errors"].empty());
    bool found_boom = false;
    for (const auto& entry : res["runtime_errors"]) {
        if (entry.is_string() && entry.get_ref<const std::string&>().find("click_boom") != std::string::npos) {
            found_boom = true;
            break;
        }
    }
    CHECK(found_boom);

    bool found_panel_err = false;
    for (const auto& p : res["panels"]) {
        if (p.is_object() && p.value("id", std::string()) == "driver") {
            const std::string pe = p.value("runtime_error", std::string());
            if (pe.find("click_boom") != std::string::npos) found_panel_err = true;
        }
    }
    CHECK(found_panel_err);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gesture_replay: drag across control leaf preserves UI release priority for same-frame link updates") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("drag_release_priority");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string release_driver_luau = R"luau(
--!strict
local dragging = false
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("rel_drv", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.pressed then
            dragging = true
        end
        if dragging and lp.released then
            dragging = false
            v = 0.85
            state.set("target_val", v)
        elseif dragging and not lp.down then
            dragging = false
        end
        canvas.rect_filled(16, ch * 0.5 - 12, (cw - 32) * v, 24, theme.accent)
        canvas.finish()
    end,
}
)luau";

    const std::string viewer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_val")
        local v = if type(raw) == "number" then math.clamp(raw, 0.0, 1.0) else 0.2
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("rel_vw", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(16, 48, (cw - 32) * v, 28, theme.accent)
        canvas.text(16, 14, string.format("Val %.2f", v), theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";

    blueprint::Piece p_vw = make_inline_ui_piece("rel_viewer", viewer_luau);
    blueprint::Piece p_drv = make_inline_ui_piece("rel_driver", release_driver_luau);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Release Priority";
    bp.states.push_back(make_num_state("target_val", 0.2));
    bp.states.push_back(make_num_state("other_val", 0.5));

    blueprint::Panel pv;
    pv.id = "viewer";
    pv.primitive = blueprint::Primitive::ui;
    pv.title = "Viewer";
    bp.panels.push_back(pv);

    blueprint::Panel pd;
    pd.id = "driver";
    pd.primitive = blueprint::Primitive::ui;
    pd.title = "Driver";
    bp.panels.push_back(pd);

    blueprint::Control ctrl;
    ctrl.id = "other_slider";
    ctrl.kind = blueprint::ControlKind::slider;
    ctrl.bind = "state:other_val";
    ctrl.title = "Other";
    ctrl.options.min = 0.0;
    ctrl.options.max = 1.0;
    bp.controls.push_back(ctrl);

    bp.pieces.push_back(p_vw);
    bp.pieces.push_back(p_drv);

    blueprint::Program prog_vw;
    prog_vw.id = "viewer_ui";
    prog_vw.panel = "viewer";
    prog_vw.piece = blueprint::PieceRef{p_vw.name, p_vw.version, p_vw.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog_vw);

    blueprint::Program prog_drv;
    prog_drv.id = "driver_ui";
    prog_drv.panel = "driver";
    prog_drv.piece = blueprint::PieceRef{p_drv.name, p_drv.version, p_drv.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog_drv);

    // Put viewer first, control in the middle, driver last: dragging driver across the control
    // and releasing on top of the control must still run driver before viewer on the release frame.
    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {35.0, 20.0, 45.0};
    root.children = {
        blueprint::LayoutNode::of_panel("viewer"),
        blueprint::LayoutNode::of_panel("other_slider"),
        blueprint::LayoutNode::of_panel("driver"),
    };
    bp.layout = std::move(root);

    const std::string toml = blueprint::to_toml(bp);
    const json gestures = json::array({
        {{"op", "drag"}, {"panel", "driver"}, {"fx", 0.50}, {"fy", 0.50}, {"x2", 340.0}, {"y2", 210.0}, {"frames", 4}, {"expect_linked_change", true}},
    });
    const json res = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
    INFO("release_priority_lint=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 1);
    CHECK(res["replay"][0]["mutated_links"] == true);
    CHECK(res["replay"][0]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][0]["changed_panels"], "viewer"));

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gallery: reference PNGs match at 960x600 within 0.5% pixel tolerance") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path gallery_dir = fs::path(CALIPER_GALLERY_DIR);
    const fs::path mnist_dir = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";

    // 1-3. MNIST Exemplars: grand_tour, draw, morph at 960x600.
    {
        const std::string ws = fresh_dir("gallery_exemplars");
        copy_pieces_dir(mnist_dir, ws);

        auto sp = open_test_session(ws);
        auto& s = *sp;
        auto live = make_synthetic_mnist_source();
        s.data_sources().set(caliper_builder::CatalogKind::live, live);

        struct ExemplarSpec {
            const char* bp_rel;
            const char* ref_rel;
            bool seed_history;
        };
        const std::array<ExemplarSpec, 3> specs = {{
            {"instruments/grand_tour/grand_tour.blueprint.toml", "exemplars/grand_tour.png", true},
            {"instruments/draw/draw.blueprint.toml", "exemplars/draw.png", false},
            {"instruments/morph/morph.blueprint.toml", "exemplars/morph.png", false},
        }};

        for (const auto& sp_item : specs) {
            const std::string text = read_text_file(mnist_dir / sp_item.bp_rel);
            REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Gallery"}}).contains("text"));
            REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", text}}).contains("diff"));
            const auto open_bp = s.open_blueprint();
            REQUIRE(open_bp.has_value());
            if (sp_item.seed_history) {
                seed_grand_tour_history(s.history(), open_bp->blueprint);
                s.values().set_cursor(s.history().cursor());
            }
            const std::string png = render_blueprint_png(c, s, ws, open_bp->blueprint, 960, 600);
            verify_or_update_gallery_png(gallery_dir / sp_item.ref_rel, png, 960, 600, update_mode);
        }
        s.close();
    }

    // 4. Showcase gesture_replay blueprint + before/after reference PNGs at 960x600.
    {
        const fs::path gr_dir = gallery_dir / "gesture_replay";
        const std::string ws = fresh_dir("gallery_gesture_replay");
        copy_pieces_dir(gr_dir, ws);

        if (update_mode) {
            // Print canonical hashes for the two gallery pieces when regenerating.
            blueprint::Blueprint empty_bp;
            for (const char* pname : {"replay_probe_stage", "replay_probe_readout"}) {
                const auto fp = caliper_builder::find_piece(
                    caliper_builder::PieceLibrary::builtin(), ws, empty_bp,
                    blueprint::PieceFrom::workspace, pname, 1);
                if (!fp.error) {
                    std::fprintf(stderr, "[GALLERY] piece %s@1 hash = %s\n", pname, pg::piece_hash(fp.piece).c_str());
                } else {
                    std::fprintf(stderr, "[GALLERY] piece %s@1 error = %s: %s\n", pname, fp.error.code.c_str(),
                                 fp.error.message.c_str());
                }
            }
        }

        auto sp = open_test_session(ws);
        auto& s = *sp;
        auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
        s.set_host(host);

        const std::string bp_toml = read_text_file(gr_dir / "gesture_replay.blueprint.toml");
        const json gestures = json::parse(read_text_file(gr_dir / "gestures.json"));
        REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Gesture Replay Probe"}}).contains("text"));
        REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

        const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
        INFO("gesture_replay_gallery=" << res["lint"].dump());
        CHECK(res["ok"] == true);
        CHECK(res["lint"].empty());
        REQUIRE(res["replay"].size() == 2);
        CHECK(res["replay"][0]["op"] == "wait");
        CHECK(res["replay"][0]["linked_changed"] == true);
        CHECK(res["replay"][1]["op"] == "drag");
        CHECK(res["replay"][1]["mutated_links"] == true);
        CHECK(res["replay"][1]["linked_changed"] == true);
        CHECK(contains_str(res["replay"][1]["changed_panels"], "probe_stage"));
        CHECK(contains_str(res["replay"][1]["changed_panels"], "probe_readout"));

        const std::string before_png = decode_base64(res["replay"][0]["png_base64"].get<std::string>());
        const std::string after_png = decode_base64(res["replay"][1]["png_base64"].get<std::string>());
        verify_or_update_gallery_png(gr_dir / "before.png", before_png, 960, 600, update_mode);
        verify_or_update_gallery_png(gr_dir / "after.png", after_png, 960, 600, update_mode);

        // Ensure before and after actually differ visually.
        int bw = 0, bh = 0, aw = 0, ah = 0;
        std::vector<uint8_t> b_rgba, a_rgba;
        REQUIRE(decode_png_rgba(before_png, &bw, &bh, &b_rgba));
        REQUIRE(decode_png_rgba(after_png, &aw, &ah, &a_rgba));
        CHECK(image_diff_ratio(b_rgba, a_rgba, 4) > 0.01);

        s.set_host(nullptr);
        s.close();
    }
}

}  // TEST_SUITE("gpu")
