// Shared synthetic inputs and offscreen helpers for exemplar tests.
#pragma once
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
#include <functional>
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

namespace exemplar_test {

inline std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

inline void write_binary_file(const fs::path& p, const std::string& bytes) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    REQUIRE_MESSAGE(out.good(), "failed to open " << p.string());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    REQUIRE_MESSAGE(out.good(), "failed to write " << p.string());
}

inline std::string decode_base64(const std::string& in) {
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

inline bool decode_png_rgba(const std::string& png_bytes, int* out_w, int* out_h, std::vector<uint8_t>* out_rgba) {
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

inline double image_diff_ratio(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int channel_tol = 4) {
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

inline blueprint::Piece make_inline_ui_piece(std::string name, std::string luau_src) {
    blueprint::Piece p;
    p.name = std::move(name);
    p.version = 1;
    p.ui = blueprint::Ui{16.0};
    p.files["ui.luau"] = std::move(luau_src);
    p.hash = pg::piece_hash(p);
    return p;
}

inline blueprint::StateVar make_num_state(std::string id, double init = 0.0) {
    blueprint::StateVar s;
    s.id = std::move(id);
    s.type = blueprint::StateType::number;
    s.default_value = init;
    return s;
}

inline double state_num(const caliper_builder::ValueStore& v, const std::string& id, double fb = 0.0) {
    blueprint::Reference r;
    r.kind = blueprint::Reference::Kind::state;
    r.target = id;
    const nlohmann::json j = v.value(r);
    return j.is_number() ? j.get<double>() : fb;
}

inline caliper_builder::TensorData make_f32_tensor(const std::vector<int64_t>& shape, const std::vector<float>& vals) {
    auto res = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, shape);
    REQUIRE_MESSAGE(res.error.ok(), res.error.message);
    REQUIRE(res.tensor.nbytes() == vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(res.tensor.mutable_data(), vals.data(), res.tensor.nbytes());
    return std::move(res.tensor);
}

// Deterministic procedural 28x28 grayscale digit stroke generator (digits 0..9).
inline void draw_stroke(std::vector<float>& img, float x0, float y0, float x1, float y1, float radius) {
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

inline void draw_arc(std::vector<float>& img, float cx, float cy, float rx, float ry, float a0, float a1, int segs, float r) {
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

inline std::vector<float> synthetic_digit_image(int digit, int variant) {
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
inline std::vector<float> make_probe_logits_for_alpha(float alpha) {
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
        generations_[id] = ++gen_;
    }
    std::uint64_t generation(const std::string& id) override { return tensors_.count(id) ? generations_.at(id) : 0; }
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest&) override {
        caliper_builder::ServedData out;
        if (const auto it = tensors_.find(id); it != tensors_.end()) {
            out.generation = generations_.at(id);
            out.tabular = false;
            out.tensor = it->second;
            return out;
        }
        out.error = caliper_builder::Error("resolve.unavailable", "Live source " + id + " is not populated.");
        return out;
    }

private:
    std::uint64_t gen_ = 1;
    std::map<std::string, std::uint64_t> generations_;
    std::map<std::string, caliper_builder::TensorData> tensors_;
};

// The ten draws of worst-of-10 for each of the 512 probe digits, as the demo script publishes them: for draw k the
// shift dx, the shift dy, the angle, the loss and 1 when it is wrong.
inline std::vector<float> synthetic_robust_draws() {
    std::vector<float> draws(512 * 50, 0.0f);
    for (int digit = 0; digit < 512; ++digit)
        for (int k = 0; k < 10; ++k) {
            const std::size_t base = static_cast<std::size_t>(digit * 50 + k * 5);
            draws[base] = std::sin(static_cast<float>(digit * 10 + k)) * 3.0f;
            draws[base + 1] = std::cos(static_cast<float>(digit * 7 + k)) * 3.0f;
            draws[base + 2] = std::sin(static_cast<float>(digit + k * 3)) * 30.0f;
            draws[base + 3] = 0.2f + 0.4f * static_cast<float>(k);
            draws[base + 4] = k >= 7 ? 1.0f : 0.0f;
        }
    return draws;
}

inline std::shared_ptr<SyntheticMnistLiveSource> make_synthetic_mnist_source() {
    auto live = std::make_shared<SyntheticMnistLiveSource>();

    const std::vector<float> logits = make_probe_logits_for_alpha(1.0f);
    std::vector<float> labels(512, 0.0f);
    std::vector<float> images(512 * 784, 0.0f);
    for (int i = 0; i < 512; ++i) {
        const int cls = i % 10;
        labels[static_cast<std::size_t>(i)] = static_cast<float>(cls);
        const std::vector<float> d = synthetic_digit_image(cls, i / 10);
        std::memcpy(&images[static_cast<std::size_t>(i * 784)], d.data(), 784 * sizeof(float));
    }
    for (int page = 0; page < 8; ++page) {
        const auto first = images.begin() + page * 50176;
        live->set_tensor("live:program.probe_images_" + std::to_string(page),
                         make_f32_tensor({224, 224}, std::vector<float>(first, first + 50176)));
    }
    live->set_tensor("live:probe.class_separation.labels", make_f32_tensor({1, 512}, labels));
    live->set_tensor("live:program.probe_labels", make_f32_tensor({512}, labels));
    live->set_tensor("live:probe.class_separation.logits", make_f32_tensor({512, 10}, logits));
    live->set_tensor("live:probe.class_separation.images", make_f32_tensor({512, 784}, images));

    std::vector<float> loss_vals(32), acc_vals(32);
    for (int i = 0; i < 32; ++i) {
        const float s = static_cast<float>(i + 1);
        loss_vals[static_cast<std::size_t>(i)] = 2.15f / std::sqrt(s);
        acc_vals[static_cast<std::size_t>(i)] = std::min(0.985f, 0.36f + 0.020f * s);
    }
    live->set_tensor("live:loss", make_f32_tensor({32}, loss_vals));
    live->set_tensor("live:accuracy", make_f32_tensor({32}, acc_vals));
    // The accuracy series and the draws that the demo script logs for Spatial Robustness at its probe steps.
    for (const auto& [name, level] : {std::pair<const char*, float>{"natural", 0.97f}, {"random", 0.92f}, {"worst10", 0.70f}}) {
        std::vector<float> values(32);
        for (int i = 0; i < 32; ++i) values[static_cast<std::size_t>(i)] = std::min(level, 0.3f + level * 0.03f * static_cast<float>(i + 1));
        live->set_tensor(std::string("live:robust.") + name, make_f32_tensor({32}, values));
    }
    {
        const std::vector<float> draws = synthetic_robust_draws();
        live->set_tensor("live:robust.draws", make_f32_tensor({512, 50}, draws));
        // The blueprint reads the draws through its copy program, as the probe logits.
        live->set_tensor("live:program.robust_draws", make_f32_tensor({512, 50}, draws));
    }

    // Stroke Evidence conv1 filters [32, 1, 3, 3].
    std::vector<float> filters(32 * 9, 0.0f);
    for (std::size_t i = 0; i < filters.size(); ++i) filters[i] = std::sin(static_cast<float>(i) * 0.43f) * 0.6f;
    live->set_tensor("live:conv1.filters", make_f32_tensor({32, 1, 3, 3}, filters));

    // Decision Boundary digit atlas [280, 224] (10 rows x 8 cols of 28x28 synthetic digits) & metadata [80, 4].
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

    // Eval tensors (digit 3 normalized for Stroke Evidence and Decision Boundary).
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
    std::vector<float> paired(795);
    paired[0] = 40;
    std::copy(eval_in.begin(), eval_in.end(), paired.begin() + 1);
    std::copy(probs.begin(), probs.end(), paired.begin() + 785);
    live->set_tensor("live:eval.classification", make_f32_tensor({1, 795}, paired));
    for (const char* name : {"input", "conv1.act", "conv2.act", "dropout1.act", "fc1.act", "dropout2.act",
                             "fc2.act", "output", "probs", "classification"}) {
        const std::string base = std::string("live:eval.") + name;
        live->set_tensor("live:eval.single." + std::string(name), live->read(base, {}).tensor);
    }
    return live;
}

inline void seed_class_separation_history(caliper_builder::StepHistory& history, const blueprint::Blueprint& bp) {
    history.configure(bp);
    const std::array<std::pair<std::int64_t, float>, 4> steps = {{
        {10, 0.10f},
        {20, 0.42f},
        {30, 0.75f},
        {40, 1.00f},
    }};
    for (const auto& [step, alpha] : steps) {
        const std::vector<float> logits = make_probe_logits_for_alpha(alpha);
        history.append("live:probe.class_separation.logits", step, make_f32_tensor({512, 10}, logits));
        history.append_series("live:accuracy", step, alpha);
        history.append_series("live:loss", step, 2.30f - 2.00f * alpha);
    }
    caliper_builder::CursorState cur = history.cursor();
    cur.step = 40;
    cur.live = true;
    cur.playing = false;
    history.set_cursor(cur);
}

// The kept steps of Spatial Robustness: the three accuracy series and the draws at the demo's probe steps, so
// that the chart's windows over the series have steps, as Grand Tour's accuracy window has.
inline void seed_spatial_robustness_history(caliper_builder::StepHistory& history, const blueprint::Blueprint& bp) {
    history.configure(bp);
    const std::vector<float> draws = synthetic_robust_draws();
    for (std::int64_t step = 2; step <= 40; step += 2) {
        const float t = static_cast<float>(step) / 40.0f;
        history.append_series("live:robust.natural", step, 0.30f + 0.67f * t);
        history.append_series("live:robust.random", step, 0.20f + 0.50f * t);
        history.append_series("live:robust.worst10", step, 0.02f + 0.10f * t);
        history.append("live:program.robust_draws", step, make_f32_tensor({512, 50}, draws));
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

inline json invoke_ok(caliper_builder::Session& s, const std::string& cmd, const json& args = json::object()) {
    caliper_builder::CommandInvocation inv;
    inv.name = cmd;
    inv.args = args;
    inv.origin = caliper_builder::CommandOrigin::ui;
    const caliper_builder::CommandResult r = s.invoke(std::move(inv));
    REQUIRE_MESSAGE(r.ok, cmd << " failed: " << r.error.code << ": " << r.error.message << " (" << r.error.where << ")");
    return r.result;
}

inline std::unique_ptr<caliper_builder::Session> open_test_session(const std::string& ws_dir,
                                                                 bool scope_evaluations = false) {
    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    opts.scope_instrument_evaluations = scope_evaluations;
    auto opened = caliper_builder::Session::open(ws_dir, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    return std::move(opened.session);
}

inline void copy_pieces_dir(const fs::path& src_root, const fs::path& dst_ws) {
    const fs::path src = src_root / "pieces";
    const fs::path dst = dst_ws / "pieces";
    std::error_code ec;
    fs::create_directories(dst, ec);
    fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    REQUIRE_MESSAGE(!ec, "copy pieces failed: " << ec.message());
}

inline bool contains_str(const json& arr, const std::string& want) {
    if (!arr.is_array()) return false;
    for (const auto& el : arr) {
        if (el.is_string() && el.get_ref<const std::string&>() == want) return true;
    }
    return false;
}

inline bool lint_has_code(const json& lint, const std::string& code) {
    if (!lint.is_array()) return false;
    for (const auto& item : lint) {
        if (item.is_object() && item.value("code", std::string()) == code) return true;
    }
    return false;
}

#if defined(__APPLE__)
inline void attach_metal(BlueprintRuntime& rt, BlueprintOffscreen* c) {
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
inline std::string render_blueprint_png(BlueprintOffscreen* c, caliper_builder::Session& s, const std::string& workspace,
                                 const blueprint::Blueprint& bp, int width, int height,
                                 int frame_count = 4,
                                 const std::function<void(const caliper_ui::UiCommandCall&)>& evaluate = {}) {
    REQUIRE(c->resize(width, height));
    SessionPanelSource src(s);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(workspace, bool(evaluate));
        rt->set_instrument_state(&s.values(), &s.history());
        rt->set_source(&src);
#if defined(__APPLE__)
        if (c->native_device()) attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
    });
    std::vector<uint8_t> rgba;
    std::string why;
    for (int f = 0; f < frame_count; ++f) {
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
                (f == frame_count - 1) ? &rgba : nullptr, &why),
            why);
        if (evaluate)
            for (const auto& call : rt->take_ui_commands()) evaluate(call.command);
    }
    c->with_context([&] { rt.reset(); });
    std::string png;
    REQUIRE(export_encode_png(rgba.data(), static_cast<uint32_t>(width), static_cast<uint32_t>(height), &png));
    return png;
}

inline void verify_or_update_gallery_png(const fs::path& ref_path, const std::string& actual_png, int expected_w,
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

inline std::string make_two_panel_inline_blueprint(const std::string& title, const std::string& state_id, double init_val,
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
