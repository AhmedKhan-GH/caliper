#pragma once
// caliper/torch.hpp: header-only LibTorch adapter for Caliper C++ (Caliper::Caliper).
//
// Provides:
//   - caliper::from_torch(const torch::Tensor&) -> caliper::TensorView
//     (zero-copy CPU + zero-copy MPS via at::toDLPack, plus lazy CPU staging).
//   - torch::Tensor overloads of show, points, series, histogram, and publish.
//   - caliper::watch(model[, optimizer], opts) one-line training instrumentation:
//     forward activation views (<module>.act), optional gradient views
//     (<module>.<param>.grad), grouped views (weights, activations, gradients),
//     live:<name> publications, automatic serve(), loss/lr series, live lr
//     control, pause/step checkpoint at backward end (before optimizer.step()),
//     torch::mps::commit() GPU sync before programs, and the 3-D `model` scene.
#include <caliper/caliper.hpp>

#include <torch/torch.h>
#include <ATen/record_function.h>
#include <torch/csrc/autograd/engine.h>
#if defined(__APPLE__)
#  include <torch/mps.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace caliper {

// ---- Tensor conversion (CPU + zero-copy MPS via DLPack) ---------------------

inline TensorView from_torch(const torch::Tensor& input) {
    at::DisableRecordFunctionGuard no_rf;
    if (!input.defined()) {
        throw std::invalid_argument("from_torch: tensor is undefined");
    }

    torch::Tensor t = input.detach();

    auto map_dtype = [](c10::ScalarType st, DType* out) -> bool {
        switch (st) {
            case c10::ScalarType::Float: *out = DType::F32; return true;
            case c10::ScalarType::Half: *out = DType::F16; return true;
            case c10::ScalarType::BFloat16: *out = DType::BF16; return true;
            case c10::ScalarType::Long: *out = DType::I64; return true;
            case c10::ScalarType::Int: *out = DType::I32; return true;
            case c10::ScalarType::Byte: *out = DType::U8; return true;
            case c10::ScalarType::UInt16: *out = DType::U16; return true;
            case c10::ScalarType::UInt32: *out = DType::U32; return true;
            default: return false;
        }
    };

    DType dt = DType::F32;
    if (!map_dtype(t.scalar_type(), &dt)) {
        if (t.is_floating_point()) {
            t = t.to(torch::kFloat32);
            dt = DType::F32;
        } else if (t.scalar_type() == c10::ScalarType::Bool) {
            t = t.to(torch::kUInt8);
            dt = DType::U8;
        } else {
            t = t.to(torch::kInt32);
            dt = DType::I32;
        }
    }

    std::vector<int64_t> shape(t.sizes().begin(), t.sizes().end());
    std::vector<int64_t> strides(t.strides().begin(), t.strides().end());

    if (t.is_cpu()) {
        auto owner = std::make_shared<torch::Tensor>(t);
        TensorView tv = TensorView::from_cpu(owner->data_ptr(), dt, std::move(shape), std::move(strides), owner);
        return tv;
    }

    auto make_cpu_stage = [t]() -> TensorView {
        at::DisableRecordFunctionGuard inner_no_rf;
        return from_torch(t.to(torch::kCPU, /*non_blocking=*/false).contiguous());
    };

    if (t.is_mps()) {
        torch::Tensor mt = t.is_contiguous() ? t : t.contiguous();
        auto owner = std::make_shared<torch::Tensor>(mt);
        void* mtl_buf = const_cast<void*>(owner->storage().data());
        const uint64_t byte_off = static_cast<uint64_t>(owner->storage_offset()) * dtype_size(dt);
        std::vector<int64_t> mshape(owner->sizes().begin(), owner->sizes().end());
        std::vector<int64_t> mstrides(owner->strides().begin(), owner->strides().end());
        TensorView tv = TensorView::from_metal(mtl_buf, byte_off, dt, std::move(mshape), std::move(mstrides),
                                               std::move(owner), std::move(make_cpu_stage));
        tv.device = Device::metal(static_cast<int>(mt.get_device()));
        return tv;
    }

    if (t.is_cuda()) {
        auto owner = std::make_shared<torch::Tensor>(t);
        TensorView tv;
        tv.native_handle = owner->data_ptr();
        tv.dtype = dt;
        tv.shape = std::move(shape);
        tv.strides = std::move(strides);
        tv.device = Device::cuda(static_cast<int>(t.get_device()));
        tv.owner = std::move(owner);
        tv.to_cpu = std::move(make_cpu_stage);
        return tv;
    }

    return make_cpu_stage();
}

// ---- torch::Tensor overloads for Session and default_session() --------------

inline bool show(Session& s, const torch::Tensor& tensor, const std::string& name,
                 const ShowOptions& opts = {}) {
    return s.show(from_torch(tensor), name, opts);
}

inline bool show(const torch::Tensor& tensor, const std::string& name, const ShowOptions& opts = {}) {
    return show(default_session(), tensor, name, opts);
}

inline bool points(Session& s, const torch::Tensor& xyz, const std::string& name,
                   const PointsOptions& opts = {}) {
    return s.points(from_torch(xyz), name, opts);
}

inline bool points(const torch::Tensor& xyz, const std::string& name, const PointsOptions& opts = {}) {
    return points(default_session(), xyz, name, opts);
}

inline bool points(Session& s, const torch::Tensor& xyz, const torch::Tensor& aux_or_labels,
                   const std::string& name, const PointsOptions& opts = {}) {
    return s.points(from_torch(xyz), from_torch(aux_or_labels), name, opts);
}

inline bool points(const torch::Tensor& xyz, const torch::Tensor& aux_or_labels, const std::string& name,
                   const PointsOptions& opts = {}) {
    return points(default_session(), xyz, aux_or_labels, name, opts);
}

inline bool series(Session& s, const torch::Tensor& values, const std::string& name,
                   const SeriesOptions& opts = {}) {
    return s.series(from_torch(values), name, opts);
}

inline bool series(const torch::Tensor& values, const std::string& name, const SeriesOptions& opts = {}) {
    return series(default_session(), values, name, opts);
}

inline bool histogram(Session& s, const torch::Tensor& values, const std::string& name,
                      const HistogramOptions& opts = {}) {
    return s.histogram(from_torch(values), name, opts);
}

inline bool histogram(const torch::Tensor& values, const std::string& name,
                      const HistogramOptions& opts = {}) {
    return histogram(default_session(), values, name, opts);
}

inline void publish(Session& s, const std::string& name, const torch::Tensor& tensor) {
    s.publish(name, from_torch(tensor));
}

inline void publish(const std::string& name, const torch::Tensor& tensor) {
    publish(default_session(), name, tensor);
}

// ---- caliper::watch(model[, optimizer], opts) -------------------------------

struct WatchOptions {
    bool activations = true;
    bool gradients = false;
    int every = 1;
    std::vector<std::string> include;  // glob patterns; empty selects all leaf modules
    std::optional<double> rate_hz;
    bool groups = true;
    std::string group_prefix;
    bool scene = true;
    Session* session = nullptr;        // nullptr uses default_session()
};

namespace detail {

inline bool glob_match(const char* pat, const char* str) {
    while (*pat) {
        if (*pat == '*') {
            while (*pat == '*') ++pat;
            if (!*pat) return true;
            for (; *str; ++str) {
                if (glob_match(pat, str)) return true;
            }
            return false;
        }
        if (*pat == '?') {
            if (!*str) return false;
            ++pat;
            ++str;
        } else {
            if (*pat != *str) return false;
            ++pat;
            ++str;
        }
    }
    return *str == '\0';
}

inline bool is_forward_module_op(const char* name) {
    if (!name || std::strncmp(name, "aten::", 6) != 0) return false;
    const char* op = name + 6;
    static const char* const kOps[] = {
        "conv1d",
        "conv2d",
        "conv3d",
        "convolution",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "linear",
        "addmm",
        "matmul",
        "bmm",
        "batch_norm",
        "layer_norm",
        "group_norm",
        "instance_norm",
        "rms_norm",
        "embedding",
        "gru",
        "lstm",
        "rnn_tanh",
        "rnn_relu",
        "scaled_dot_product_attention",
        "multi_head_attention_forward",
        "prelu",
    };
    for (const char* cand : kOps) {
        if (std::strcmp(op, cand) == 0) return true;
    }
    return false;
}

inline int loss_op_priority(const char* name) {
    if (!name || std::strncmp(name, "aten::", 6) != 0) return 0;
    const char* op = name + 6;
    static const char* const kExplicitLoss[] = {
        "nll_loss",
        "nll_loss_nd",
        "nll_loss_forward",
        "nll_loss2d",
        "nll_loss2d_forward",
        "cross_entropy_loss",
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "huber_loss",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "kl_div",
        "ctc_loss",
        "triplet_margin_loss",
        "cosine_embedding_loss",
        "margin_ranking_loss",
    };
    for (const char* cand : kExplicitLoss) {
        if (std::strcmp(op, cand) == 0) return 2;
    }
    if (std::strcmp(op, "mean") == 0 || std::strcmp(op, "sum") == 0) return 1;
    return 0;
}

inline std::vector<std::string> activation_dim_names(size_t ndim, bool is_conv) {
    if (ndim == 0) return {};
    if (ndim == 1) return {"batch"};
    if (ndim == 2) return {"batch", "feature"};
    if (ndim == 3) {
        return is_conv ? std::vector<std::string>{"batch", "channel", "length"}
                       : std::vector<std::string>{"batch", "position", "feature"};
    }
    if (ndim == 4) return {"batch", "channel", "height", "width"};
    if (ndim == 5) return {"batch", "channel", "depth", "height", "width"};
    std::vector<std::string> out = {"batch"};
    for (size_t i = 1; i < ndim; ++i) out.push_back("dim" + std::to_string(i));
    return out;
}

inline torch::Tensor flatten_weight_2d(const torch::Tensor& t) {
    at::DisableRecordFunctionGuard no_rf;
    torch::Tensor d = t.detach();
    if (d.dim() <= 2) return d;
    return d.reshape({d.size(0), -1});
}

inline std::array<uint8_t, 4> viridis_rgba(float t) {
    static constexpr std::array<std::array<float, 3>, 5> kLut = {{
        {0.267f, 0.005f, 0.329f},
        {0.229f, 0.322f, 0.546f},
        {0.128f, 0.567f, 0.551f},
        {0.369f, 0.789f, 0.383f},
        {0.993f, 0.906f, 0.144f},
    }};
    const float u = (std::max)(0.0f, (std::min)(1.0f, t)) * 4.0f;
    const size_t i = (std::min)(size_t(3), static_cast<size_t>(std::floor(u)));
    const float f = u - static_cast<float>(i);
    auto to_u8 = [](float x) -> uint8_t {
        const float c = (std::max)(0.0f, (std::min)(1.0f, x));
        return static_cast<uint8_t>(std::lround(c * 255.0f));
    };
    return {
        to_u8(kLut[i][0] * (1.0f - f) + kLut[i + 1][0] * f),
        to_u8(kLut[i][1] * (1.0f - f) + kLut[i + 1][1] * f),
        to_u8(kLut[i][2] * (1.0f - f) + kLut[i + 1][2] * f),
        255,
    };
}

struct WatchState : public std::enable_shared_from_this<WatchState> {
    struct ModInfo {
        std::string label;
        bool is_conv = false;
        int64_t param_count = 0;
        std::vector<std::string> weight_sources;
        int64_t call_count = 0;
        std::optional<double> last_mean_abs;
        bool act_shape_offered = false;
    };

    struct GradHookReg {
        torch::Tensor param;
        unsigned hook_handle = 0;
    };

    Session* session = nullptr;
    torch::optim::Optimizer* optimizer = nullptr;
    WatchOptions opts;

    std::atomic<bool> active{true};
    std::mutex mu;

    std::vector<ModInfo> mods;
    std::unordered_map<const c10::TensorImpl*, size_t> impl_to_mod;
    std::vector<GradHookReg> grad_hooks;
    std::vector<std::string> published_names;

    std::vector<std::string> module_names;
    std::vector<std::string> view_names;
    std::vector<std::string> group_names;
    std::string weights_group;
    std::string activations_group;
    std::string gradients_group;

    // Optimizer run state
    ParamHandle<double> lr_param;
    uint64_t seen_lr_version = 0;
    std::atomic<bool> post_backward_queued{false};
    torch::Tensor last_loss;
    int last_loss_priority = 0;

    // Model 3-D scene state
    Scene model_scene;
    std::vector<float> scene_centers;
    std::vector<float> scene_halves;
    std::vector<std::string> scene_labels;
    std::chrono::steady_clock::time_point last_scene_emit{};
    bool scene_has_colors = false;

    void publish_model_scene(bool with_colors) {
        if (!model_scene || mods.empty()) return;
        const int64_t n = static_cast<int64_t>(mods.size());
        TensorView centers_tv = TensorView::from_cpu(scene_centers.data(), DType::F32, {n, 3});
        TensorView halves_tv = TensorView::from_cpu(scene_halves.data(), DType::F32, {n, 3});
        SceneBoxesOptions bopts;
        bopts.fill = true;
        bopts.rate_hz = 0.0;
        bopts.labels = scene_labels;
        std::vector<uint8_t> rgba;
        if (with_colors) {
            double max_m = 1e-30;
            bool any = false;
            for (const auto& m : mods) {
                if (m.last_mean_abs.has_value() && std::isfinite(*m.last_mean_abs)) {
                    max_m = (std::max)(max_m, *m.last_mean_abs);
                    any = true;
                }
            }
            if (any) {
                rgba.resize(static_cast<size_t>(n) * 4);
                for (size_t i = 0; i < mods.size(); ++i) {
                    const double val = mods[i].last_mean_abs.value_or(0.0);
                    const auto c = viridis_rgba(static_cast<float>(val / max_m));
                    rgba[i * 4 + 0] = c[0];
                    rgba[i * 4 + 1] = c[1];
                    rgba[i * 4 + 2] = c[2];
                    rgba[i * 4 + 3] = c[3];
                }
                bopts.colors = TensorView::from_cpu(rgba.data(), DType::U8, {n, 4});
            } else {
                bopts.color = std::array<uint8_t, 4>{140, 140, 153, 255};
            }
        } else {
            bopts.color = std::array<uint8_t, 4>{140, 140, 153, 255};
        }
        model_scene.boxes("modules", centers_tv, halves_tv, bopts);
    }

    void on_forward_output(size_t mod_idx, const torch::Tensor& out) {
        if (!active.load(std::memory_order_relaxed)) return;
        if (!out.defined() || !out.is_floating_point() || out.numel() == 0) return;

        std::string label;
        bool is_conv = false;
        bool emit_act = false;
        std::vector<std::string> wsrcs;
        std::string act_grp;
        std::string w_grp;
        std::optional<double> rate_hz;

        {
            std::lock_guard<std::mutex> lk(mu);
            if (!active.load(std::memory_order_relaxed) || mod_idx >= mods.size()) return;
            ModInfo& mi = mods[mod_idx];
            label = mi.label;
            is_conv = mi.is_conv;
            wsrcs = mi.weight_sources;
            act_grp = activations_group;
            w_grp = weights_group;
            rate_hz = opts.rate_hz;

            if (model_scene) {
                try {
                    torch::Tensor ma = out.detach().abs().mean();
                    mi.last_mean_abs = ma.to(torch::kCPU).item<double>();
                } catch (...) {
                }
            }
            mi.call_count++;
            emit_act = opts.activations && (opts.every <= 1 || (mi.call_count % opts.every) == 0);
        }

        if (emit_act) {
            TensorView tv = from_torch(out);
            ShowOptions so;
            so.rate_hz = rate_hz;
            so.dims = activation_dim_names(static_cast<size_t>(out.dim()), is_conv);
            session->show(tv, label + ".act", so);
            if (!act_grp.empty()) {
                session->update_source(act_grp, label, tv);
            }
            session->publish(label + ".act", tv);
        }
        if (!w_grp.empty()) {
            for (const auto& ws : wsrcs) {
                session->trigger_source(w_grp, ws);
            }
        }
    }

    void on_loss_output(const torch::Tensor& loss_t, int priority) {
        if (!active.load(std::memory_order_relaxed) || !optimizer) return;
        if (!loss_t.defined() || loss_t.dim() != 0 || !loss_t.is_floating_point()) return;
        if (priority == 1 && !loss_t.requires_grad()) return;
        std::lock_guard<std::mutex> lk(mu);
        if (priority >= last_loss_priority || !last_loss.defined()) {
            last_loss = loss_t.detach();
            last_loss_priority = priority;
        }
    }

    void on_post_backward() {
        post_backward_queued.store(false, std::memory_order_release);
        if (!active.load(std::memory_order_relaxed) || !optimizer) return;
        at::DisableRecordFunctionGuard no_rf;

        // 1. Publish loss series.
        torch::Tensor loss_snap;
        {
            std::lock_guard<std::mutex> lk(mu);
            loss_snap = last_loss;
            last_loss = torch::Tensor();
            last_loss_priority = 0;
        }
        if (loss_snap.defined()) {
            try {
                const double lv = loss_snap.to(torch::kCPU).item<double>();
                if (std::isfinite(lv)) session->series(lv, "loss");
            } catch (...) {
            }
        }

        // 2. Checkpoint: apply pending params, run queued actions, pause/wait, run GPU programs.
        session->step();

        if (!active.load(std::memory_order_relaxed)) return;

        // 3. Apply changed lr parameter to all optimizer param groups.
        auto& groups = optimizer->param_groups();
        if (!groups.empty()) {
            if (lr_param) {
                const uint64_t ver = lr_param.version();
                if (ver != seen_lr_version) {
                    seen_lr_version = ver;
                    const double target_lr = lr_param.value();
                    const double cur_g0 = groups[0].options().get_lr();
                    if (cur_g0 > 0.0 && std::isfinite(cur_g0)) {
                        const double scale = target_lr / cur_g0;
                        for (auto& g : groups) {
                            g.options().set_lr(g.options().get_lr() * scale);
                        }
                    } else {
                        for (auto& g : groups) {
                            g.options().set_lr(target_lr);
                        }
                    }
                }
            }
            // 4. Publish effective lr series.
            const double cur_lr = groups[0].options().get_lr();
            if (std::isfinite(cur_lr)) session->series(cur_lr, "lr");
        }

        // 5. Update `model` 3-D scene box colors at up to 10 Hz (and once after first activations).
        if (model_scene) {
            const auto now = std::chrono::steady_clock::now();
            const bool watched = model_scene.watched();
            const bool due = !scene_has_colors ||
                             (watched && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_scene_emit)
                                                 .count() >= 100);
            if (due) {
                std::lock_guard<std::mutex> lk(mu);
                publish_model_scene(/*with_colors=*/true);
                last_scene_emit = now;
                scene_has_colors = true;
            }
        }
    }
};

struct WatchDispatcher {
    std::mutex mu;
    std::vector<std::weak_ptr<WatchState>> states;
    at::CallbackHandle cb_handle = 0;
    bool registered = false;

    static WatchDispatcher& instance() {
        static WatchDispatcher d;
        return d;
    }

    static bool& reentrancy_guard() {
        thread_local bool in_hook = false;
        return in_hook;
    }

    struct ActiveModKey {
        const WatchState* st;
        size_t mod_idx;
    };

    static std::vector<ActiveModKey>& active_mod_stack() {
        thread_local std::vector<ActiveModKey> stack;
        return stack;
    }

    struct Ctx : public at::ObserverContext {
        struct Match {
            std::shared_ptr<WatchState> state;
            size_t mod_idx = 0;
        };
        std::vector<Match> matches;
        std::vector<std::shared_ptr<WatchState>> loss_targets;
        int loss_prio = 0;
    };

    static std::unique_ptr<at::ObserverContext> start_cb(const at::RecordFunction& fn) {
        if (reentrancy_guard()) return nullptr;
        if (fn.scope() != at::RecordScope::FUNCTION) return nullptr;

        const char* op_name = fn.name();
        const bool fwd_op = is_forward_module_op(op_name);
        const int lprio = loss_op_priority(op_name);
        if (!fwd_op && lprio == 0) return nullptr;

        auto& disp = instance();
        std::vector<std::shared_ptr<WatchState>> live;
        {
            std::lock_guard<std::mutex> lk(disp.mu);
            live.reserve(disp.states.size());
            for (const auto& w : disp.states) {
                if (auto s = w.lock()) {
                    if (s->active.load(std::memory_order_relaxed)) live.push_back(std::move(s));
                }
            }
        }
        if (live.empty()) return nullptr;

        std::unique_ptr<Ctx> ctx;

        if (fwd_op) {
            const auto inputs = fn.inputs();
            auto& stack = active_mod_stack();
            for (const auto& st : live) {
                for (const auto& iv : inputs) {
                    if (!iv.isTensor()) continue;
                    const torch::Tensor& t = iv.toTensor();
                    if (!t.defined()) continue;
                    auto it = st->impl_to_mod.find(t.unsafeGetTensorImpl());
                    if (it == st->impl_to_mod.end()) continue;
                    const size_t midx = it->second;
                    bool already_active = false;
                    for (const auto& ak : stack) {
                        if (ak.st == st.get() && ak.mod_idx == midx) {
                            already_active = true;
                            break;
                        }
                    }
                    if (already_active) continue;
                    if (!ctx) ctx = std::make_unique<Ctx>();
                    bool dup = false;
                    for (const auto& m : ctx->matches) {
                        if (m.state.get() == st.get() && m.mod_idx == midx) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        ctx->matches.push_back({st, midx});
                        stack.push_back({st.get(), midx});
                    }
                }
            }
        }

        if (lprio > 0) {
            for (const auto& st : live) {
                if (!st->optimizer) continue;
                if (!ctx) ctx = std::make_unique<Ctx>();
                ctx->loss_targets.push_back(st);
                ctx->loss_prio = lprio;
            }
        }

        return ctx;
    }

    static void end_cb(const at::RecordFunction& fn, at::ObserverContext* raw_ctx) {
        if (!raw_ctx) return;
        auto* ctx = static_cast<Ctx*>(raw_ctx);

        auto& stack = active_mod_stack();
        for (size_t k = ctx->matches.size(); k-- > 0;) {
            const WatchState* st = ctx->matches[k].state.get();
            const size_t midx = ctx->matches[k].mod_idx;
            for (size_t j = stack.size(); j-- > 0;) {
                if (stack[j].st == st && stack[j].mod_idx == midx) {
                    stack.erase(stack.begin() + static_cast<std::ptrdiff_t>(j));
                    break;
                }
            }
        }

        if (reentrancy_guard()) return;
        reentrancy_guard() = true;
        struct ResetGuard {
            ~ResetGuard() { reentrancy_guard() = false; }
        } reset_guard;
        at::DisableRecordFunctionGuard no_rf;

        torch::Tensor out_tensor;
        for (const auto& iv : fn.outputs()) {
            if (iv.isTensor()) {
                const torch::Tensor& t = iv.toTensor();
                if (t.defined() && t.is_floating_point()) {
                    out_tensor = t;
                    break;
                }
            }
        }
        if (!out_tensor.defined()) return;

        for (const auto& m : ctx->matches) {
            m.state->on_forward_output(m.mod_idx, out_tensor);
        }
        if (ctx->loss_prio > 0) {
            for (const auto& st : ctx->loss_targets) {
                st->on_loss_output(out_tensor, ctx->loss_prio);
            }
        }
    }

    void add(const std::shared_ptr<WatchState>& st) {
        std::lock_guard<std::mutex> lk(mu);
        states.erase(std::remove_if(states.begin(), states.end(),
                                    [](const std::weak_ptr<WatchState>& w) { return w.expired(); }),
                     states.end());
        states.push_back(st);
        if (!registered) {
            auto cb = at::RecordFunctionCallback(&WatchDispatcher::start_cb, &WatchDispatcher::end_cb)
                          .needsInputs(true)
                          .needsOutputs(true)
                          .scopes({at::RecordScope::FUNCTION});
            cb_handle = at::addGlobalCallback(std::move(cb));
            registered = true;
        }
    }

    void remove(const WatchState* target) {
        std::lock_guard<std::mutex> lk(mu);
        states.erase(std::remove_if(states.begin(), states.end(),
                                    [target](const std::weak_ptr<WatchState>& w) {
                                        auto sp = w.lock();
                                        return !sp || sp.get() == target;
                                    }),
                     states.end());
        if (states.empty() && registered) {
            at::removeCallback(cb_handle);
            cb_handle = 0;
            registered = false;
        }
    }
};

inline void collect_modules_recursive(const std::string& prefix, const torch::nn::Module& mod,
                                      const std::vector<std::string>& include,
                                      std::vector<std::pair<std::string, const torch::nn::Module*>>& out) {
    const auto children = mod.named_children();
    const bool is_leaf = children.is_empty();
    bool selected = false;
    if (include.empty()) {
        selected = is_leaf && !prefix.empty();
    } else if (!prefix.empty()) {
        for (const auto& pat : include) {
            if (glob_match(pat.c_str(), prefix.c_str())) {
                selected = true;
                break;
            }
        }
    }
    if (selected) {
        out.emplace_back(prefix, &mod);
    }
    for (const auto& item : children) {
        const std::string child_name = prefix.empty() ? item.key() : (prefix + "." + item.key());
        collect_modules_recursive(child_name, *item.value(), include, out);
    }
}

}  // namespace detail

class WatchHandle {
public:
    WatchHandle() = default;
    explicit WatchHandle(std::shared_ptr<detail::WatchState> st) : state_(std::move(st)) {}
    ~WatchHandle() { remove(); }

    WatchHandle(const WatchHandle&) = delete;
    WatchHandle& operator=(const WatchHandle&) = delete;
    WatchHandle(WatchHandle&& o) noexcept = default;
    WatchHandle& operator=(WatchHandle&& o) noexcept {
        if (this != &o) {
            remove();
            state_ = std::move(o.state_);
        }
        return *this;
    }

    void remove() {
        if (!state_) return;
        const bool was_active = state_->active.exchange(false, std::memory_order_acq_rel);
        if (!was_active) {
            state_.reset();
            return;
        }
        detail::WatchDispatcher::instance().remove(state_.get());
        for (auto& gh : state_->grad_hooks) {
            try {
                if (gh.param.defined()) gh.param.remove_hook(gh.hook_handle);
            } catch (...) {
            }
        }
        state_->grad_hooks.clear();
        if (state_->lr_param) state_->lr_param.remove();
        for (const auto& gname : state_->group_names) {
            state_->session->remove(gname);
        }
        for (const auto& pname : state_->published_names) {
            state_->session->unpublish(pname);
        }
        state_.reset();
    }

    bool active() const noexcept { return state_ && state_->active.load(std::memory_order_relaxed); }

    std::vector<std::string> modules() const { return state_ ? state_->module_names : std::vector<std::string>{}; }
    std::vector<std::string> views() const { return state_ ? state_->view_names : std::vector<std::string>{}; }
    std::vector<std::string> groups() const { return state_ ? state_->group_names : std::vector<std::string>{}; }

    explicit operator bool() const noexcept { return active(); }

private:
    std::shared_ptr<detail::WatchState> state_;
};

namespace detail {

inline WatchHandle watch_impl(torch::nn::Module& model, torch::optim::Optimizer* optimizer,
                              const WatchOptions& opts) {
    if (opts.every < 1) throw std::invalid_argument("watch: every must be >= 1");
    at::DisableRecordFunctionGuard no_rf;

    auto st = std::make_shared<WatchState>();
    st->session = opts.session ? opts.session : &default_session();
    st->optimizer = optimizer;
    st->opts = opts;

    std::vector<std::pair<std::string, const torch::nn::Module*>> picked;
    collect_modules_recursive("", model, opts.include, picked);
    if (picked.empty()) {
        picked.emplace_back("model", &model);
    }

    std::vector<OfferSource> weight_sources;
    std::vector<OfferSource> act_sources;
    std::vector<OfferSource> grad_sources;

    std::vector<int64_t> param_counts;
    int64_t max_params = 1;

    for (size_t i = 0; i < picked.size(); ++i) {
        const std::string& label = picked[i].first;
        const torch::nn::Module* mod = picked[i].second;

        WatchState::ModInfo mi;
        mi.label = label;
        const std::string mtype = mod->name();
        mi.is_conv = mtype.find("Conv") != std::string::npos || mtype.find("conv") != std::string::npos;

        const auto params = mod->named_parameters(/*recurse=*/false);
        for (const auto& item : params) {
            const torch::Tensor& p = item.value();
            if (!p.defined()) continue;
            mi.param_count += p.numel();
            st->impl_to_mod[p.unsafeGetTensorImpl()] = i;

            const std::string pname = label + "." + item.key();
            st->session->publish(pname, from_torch(p));
            st->published_names.push_back(pname);

            if (p.dim() >= 2 && opts.groups && weight_sources.size() < 64) {
                const int64_t out_d = p.size(0);
                const int64_t in_d = p.numel() / (std::max)(int64_t(1), out_d);
                OfferSource ws;
                ws.name = pname;
                ws.dims = {"out", "in"};
                ws.sizes = {out_d, in_d};
                ws.dtype = DType::F32;
                ws.getter = [p]() -> TensorView { return from_torch(flatten_weight_2d(p)); };
                weight_sources.push_back(std::move(ws));
                mi.weight_sources.push_back(pname);

                if (opts.gradients && p.requires_grad() && grad_sources.size() < 64) {
                    OfferSource gs;
                    gs.name = pname;
                    gs.dims = {"out", "in"};
                    gs.sizes = {out_d, in_d};
                    gs.dtype = DType::F32;
                    grad_sources.push_back(std::move(gs));
                }
            }
        }

        const auto buffers = mod->named_buffers(/*recurse=*/false);
        for (const auto& item : buffers) {
            const torch::Tensor& b = item.value();
            if (!b.defined()) continue;
            st->impl_to_mod[b.unsafeGetTensorImpl()] = i;
            const std::string bname = label + "." + item.key();
            st->session->publish(bname, from_torch(b));
            st->published_names.push_back(bname);
        }

        if (opts.activations) {
            st->view_names.push_back(label + ".act");
            if (opts.groups && act_sources.size() < 64) {
                OfferSource as;
                as.name = label;
                as.dims = {"batch", "feature"};
                as.sizes = {1, 1};
                as.dtype = DType::F32;
                act_sources.push_back(std::move(as));
            }
        }

        param_counts.push_back(mi.param_count);
        max_params = (std::max)(max_params, mi.param_count);
        st->module_names.push_back(label);
        st->mods.push_back(std::move(mi));
    }

    // Register grouped views (weights, activations, gradients).
    if (opts.groups) {
        const std::string prefix = opts.group_prefix.empty() ? std::string() : (opts.group_prefix + ".");
        if (!weight_sources.empty()) {
            OfferOptions oo;
            oo.kind = ViewKind::Heatmap;
            oo.cmap = "viridis";
            oo.rate_hz = opts.rate_hz;
            st->weights_group = prefix + "weights";
            st->session->offer(st->weights_group, weight_sources, oo);
            st->group_names.push_back(st->weights_group);
        }
        if (!act_sources.empty()) {
            OfferOptions oo;
            oo.kind = ViewKind::Heatmap;
            oo.cmap = "viridis";
            oo.rate_hz = opts.rate_hz;
            st->activations_group = prefix + "activations";
            st->session->offer(st->activations_group, act_sources, oo);
            st->group_names.push_back(st->activations_group);
        }
        if (!grad_sources.empty()) {
            OfferOptions oo;
            oo.kind = ViewKind::Heatmap;
            oo.cmap = "rdbu";
            oo.rate_hz = opts.rate_hz;
            st->gradients_group = prefix + "gradients";
            st->session->offer(st->gradients_group, grad_sources, oo);
            st->group_names.push_back(st->gradients_group);
        }
    }

    // Optimizer integration: serve(), lr param, pre-program MPS sync, and `model` 3-D scene.
    if (optimizer != nullptr) {
        st->session->enable_programs(true);
        st->session->enable_interventions(true);
#if defined(__APPLE__)
        st->session->set_pre_program_sync([]() {
            if (torch::mps::is_available()) torch::mps::commit();
        });
#endif
        if (!st->session->serving() && !st->session->connected()) {
            st->session->serve();
        }
        auto& pgroups = optimizer->param_groups();
        if (!pgroups.empty()) {
            const double start_lr = pgroups[0].options().get_lr();
            if (start_lr > 0.0 && std::isfinite(start_lr)) {
                ParamOptions po;
                po.min = start_lr / 1000.0;
                po.max = start_lr * 10.0;
                po.log = true;
                po.help = "The learning rate of parameter group 0. A new value applies at the next step and "
                          "moves every group by the same factor.";
                st->lr_param = st->session->param("lr", start_lr, po);
                st->seen_lr_version = st->lr_param.version();
            }
        }
        if (opts.scene && !st->mods.empty()) {
            SceneOptions so;
            so.is_3d = true;
            so.up = "+y";
            st->model_scene = st->session->scene("model", so);
            const size_t n = st->mods.size();
            st->scene_centers.resize(n * 3);
            st->scene_halves.resize(n * 3);
            st->scene_labels.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const float side = 0.25f + 0.75f * static_cast<float>(std::sqrt(
                                                       static_cast<double>(param_counts[i]) /
                                                       static_cast<double>(max_params)));
                st->scene_centers[i * 3 + 0] = 0.0f;
                st->scene_centers[i * 3 + 1] = 1.25f * static_cast<float>(i);
                st->scene_centers[i * 3 + 2] = 0.0f;
                st->scene_halves[i * 3 + 0] = side * 0.5f;
                st->scene_halves[i * 3 + 1] = side * 0.5f;
                st->scene_halves[i * 3 + 2] = side * 0.5f;
                st->scene_labels.push_back(st->mods[i].label);
            }
            st->publish_model_scene(/*with_colors=*/false);
            st->last_scene_emit = std::chrono::steady_clock::now();
        }
    }

    // Register gradient hooks on parameters requiring grad (both for gradient views
    // and for the post-backward step checkpoint when an optimizer is attached).
    std::weak_ptr<WatchState> weak_st = st;
    for (size_t i = 0; i < picked.size(); ++i) {
        const std::string& label = picked[i].first;
        const torch::nn::Module* mod = picked[i].second;
        auto params = mod->named_parameters(/*recurse=*/false);
        for (auto& item : params) {
            torch::Tensor p = item.value();
            if (!p.defined() || !p.requires_grad()) continue;
            const std::string pname = label + "." + item.key();
            const std::string gview = pname + ".grad";
            if (opts.gradients) st->view_names.push_back(gview);

            if (opts.gradients || optimizer != nullptr) {
                unsigned handle = p.register_hook(
                    [weak_st, pname, gview, want_grad = opts.gradients, has_opt = (optimizer != nullptr)](
                        const torch::Tensor& grad) -> torch::Tensor {
                        auto s = weak_st.lock();
                        if (!s || !s->active.load(std::memory_order_relaxed)) return grad;
                        at::DisableRecordFunctionGuard inner_no_rf;
                        if (want_grad && grad.defined() && grad.is_floating_point() && grad.numel() > 0) {
                            torch::Tensor flat = flatten_weight_2d(grad);
                            TensorView tv = from_torch(flat);
                            ShowOptions so;
                            so.cmap = "rdbu";
                            so.rate_hz = s->opts.rate_hz;
                            s->session->show(tv, gview, so);
                            if (!s->gradients_group.empty()) {
                                s->session->update_source(s->gradients_group, pname, tv);
                            }
                            s->session->publish(gview, tv);
                        }
                        if (has_opt && !s->post_backward_queued.exchange(true, std::memory_order_acq_rel)) {
                            torch::autograd::Engine::get_default_engine().queue_callback([weak_st]() {
                                if (auto sp = weak_st.lock()) sp->on_post_backward();
                            });
                        }
                        return grad;
                    });
                st->grad_hooks.push_back({p, handle});
            }
        }
    }

    WatchDispatcher::instance().add(st);
    return WatchHandle(std::move(st));
}

}  // namespace detail

inline WatchHandle watch(torch::nn::Module& model, const WatchOptions& opts = {}) {
    return detail::watch_impl(model, nullptr, opts);
}

inline WatchHandle watch(torch::nn::Module& model, torch::optim::Optimizer& optimizer,
                         const WatchOptions& opts = {}) {
    return detail::watch_impl(model, &optimizer, opts);
}

template <typename ModuleT, typename = std::enable_if_t<std::is_base_of_v<torch::nn::Module, ModuleT>>>
inline WatchHandle watch(const std::shared_ptr<ModuleT>& model, const WatchOptions& opts = {}) {
    if (!model) throw std::invalid_argument("watch: model pointer is null");
    return detail::watch_impl(*model, nullptr, opts);
}

template <typename ModuleT, typename = std::enable_if_t<std::is_base_of_v<torch::nn::Module, ModuleT>>>
inline WatchHandle watch(const std::shared_ptr<ModuleT>& model, torch::optim::Optimizer& optimizer,
                         const WatchOptions& opts = {}) {
    if (!model) throw std::invalid_argument("watch: model pointer is null");
    return detail::watch_impl(*model, &optimizer, opts);
}

}  // namespace caliper
