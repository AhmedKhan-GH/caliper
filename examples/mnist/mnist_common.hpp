#pragma once
// Shared MNIST CNN model, dataset cache lookup, and LibTorch training helpers.
//
// Used by both examples/mnist/mnist.cpp (the C++ instrument built against
// Caliper SDK) and examples/mnist/train.cpp (the standalone Caliper C++
// training program built against Caliper::Caliper and optional Caliper::Embed).
//
// Model, optimizer hyperparameters, loss, and dataset pipeline follow the
// official PyTorch C++ LibTorch MNIST example:
//   https://github.com/pytorch/examples/blob/main/cpp/mnist/mnist.cpp
//
// Sections marked with `// --8<-- [start:<name>]` are embedded verbatim in the
// documentation through pymdownx.snippets.
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mnist {

// Published hyperparameters from pytorch/examples/cpp/mnist/mnist.cpp.
inline constexpr int64_t kTrainBatchSize = 64;
inline constexpr int64_t kTestBatchSize  = 1000;
inline constexpr int64_t kNumberOfEpochs = 10;
inline constexpr double  kLearningRate   = 0.01;
inline constexpr double  kMomentum       = 0.5;
inline constexpr double  kMnistMean      = 0.1307;
inline constexpr double  kMnistStd       = 0.3081;

// Live visualization settings matching python -m caliper.examples.mnist.
inline constexpr int64_t kProbeSize  = 512;
inline constexpr int64_t kProbeEvery = 10;

// Mosaic dimensions: 10 conv1 filters (5x5 -> 40x40 tiles) and 10 conv1
// post-ReLU feature maps (24x24 -> 48x48 tiles), arranged 2 rows x 5 columns.
inline constexpr int kTileRows    = 2;
inline constexpr int kTileCols    = 5;
inline constexpr int kFilterScale = 8;
inline constexpr int kActScale    = 2;
inline constexpr int kTilePad     = 4;

inline std::string read_env(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    size_t len = 0;
    if (_dupenv_s(&value, &len, name) != 0 || !value) return {};
    std::string out(value);
    std::free(value);
    return out;
#else
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
#endif
}

inline std::filesystem::path expand_home(const std::string& raw) {
    namespace fs = std::filesystem;
    if (raw.empty() || raw[0] != '~') return fs::path(raw);
    std::string home = read_env("HOME");
#ifdef _WIN32
    if (home.empty()) home = read_env("USERPROFILE");
#endif
    if (home.empty()) return fs::path(raw);
    if (raw.size() == 1) return fs::path(home);
    if (raw[1] == '/' || raw[1] == '\\') return fs::path(home) / raw.substr(2);
    return fs::path(raw);
}

inline bool has_mnist_files(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    static constexpr const char* kRequired[4] = {
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    };
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    for (const char* file : kRequired) {
        if (!fs::is_regular_file(dir / file, ec)) return false;
    }
    return true;
}

// Look up the cached MNIST IDX files downloaded by python -m caliper.examples.mnist.
inline std::string find_mnist_dir(const std::string& explicit_dir = {}) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    auto push_root = [&](const fs::path& root) {
        candidates.push_back(root / "MNIST" / "raw");
        candidates.push_back(root);
    };

    if (!explicit_dir.empty()) {
        push_root(expand_home(explicit_dir));
    } else {
        if (std::string env_dir = read_env("CALIPER_MNIST_DATA_DIR"); !env_dir.empty()) {
            push_root(expand_home(env_dir));
        }
        if (std::string home = read_env("HOME"); !home.empty()) {
            push_root(fs::path(home) / ".cache" / "caliper" / "mnist");
        }
#ifdef _WIN32
        if (std::string profile = read_env("USERPROFILE"); !profile.empty()) {
            push_root(fs::path(profile) / ".cache" / "caliper" / "mnist");
        }
#endif
    }

    for (const fs::path& candidate : candidates) {
        if (has_mnist_files(candidate)) return candidate.string();
    }
    return {};
}

inline std::string expected_cache_path(const std::string& explicit_dir = {}) {
    namespace fs = std::filesystem;
    if (!explicit_dir.empty()) {
        return (expand_home(explicit_dir) / "MNIST" / "raw").string();
    }
    if (std::string env_dir = read_env("CALIPER_MNIST_DATA_DIR"); !env_dir.empty()) {
        return (expand_home(env_dir) / "MNIST" / "raw").string();
    }
    if (std::string home = read_env("HOME"); !home.empty()) {
        return (fs::path(home) / ".cache" / "caliper" / "mnist" / "MNIST" / "raw").string();
    }
#ifdef _WIN32
    if (std::string profile = read_env("USERPROFILE"); !profile.empty()) {
        return (fs::path(profile) / ".cache" / "caliper" / "mnist" / "MNIST" / "raw").string();
    }
#endif
    return "~/.cache/caliper/mnist/MNIST/raw";
}

// Fixed seeded orthonormal (in_dim, out_dim) projection built on CPU with
// modified Gram-Schmidt so it does not depend on LAPACK or MPS QR kernels.
inline torch::Tensor make_orthonormal_projection(int64_t in_dim, int64_t out_dim) {
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> mat(static_cast<size_t>(in_dim * out_dim), 0.0f);
    for (int64_t c = 0; c < out_dim; ++c) {
        for (int64_t r = 0; r < in_dim; ++r) {
            mat[static_cast<size_t>(r * out_dim + c)] = dist(rng);
        }
        for (int64_t prev = 0; prev < c; ++prev) {
            double dot = 0.0;
            for (int64_t r = 0; r < in_dim; ++r) {
                dot += static_cast<double>(mat[static_cast<size_t>(r * out_dim + c)]) *
                       static_cast<double>(mat[static_cast<size_t>(r * out_dim + prev)]);
            }
            for (int64_t r = 0; r < in_dim; ++r) {
                mat[static_cast<size_t>(r * out_dim + c)] -=
                    static_cast<float>(dot) * mat[static_cast<size_t>(r * out_dim + prev)];
            }
        }
        double norm2 = 0.0;
        for (int64_t r = 0; r < in_dim; ++r) {
            const double v = mat[static_cast<size_t>(r * out_dim + c)];
            norm2 += v * v;
        }
        const float inv = norm2 > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
        for (int64_t r = 0; r < in_dim; ++r) {
            mat[static_cast<size_t>(r * out_dim + c)] *= inv;
        }
    }
    return torch::from_blob(mat.data(), {in_dim, out_dim}, torch::kFloat32).clone();
}

// Tile (C, H, W) CPU float32 maps into a 2-D mosaic with integer block scaling
// and a fixed pad value between tiles.
inline torch::Tensor build_mosaic(const torch::Tensor& maps_cpu, int rows, int cols,
                                  int scale, int pad, float pad_val) {
    const int64_t count = maps_cpu.size(0);
    const int64_t h = maps_cpu.size(1);
    const int64_t w = maps_cpu.size(2);
    const int64_t tile_h = h * scale;
    const int64_t tile_w = w * scale;
    const int64_t out_h = rows * tile_h + (rows - 1) * pad;
    const int64_t out_w = cols * tile_w + (cols - 1) * pad;

    auto out = torch::full({out_h, out_w}, pad_val, torch::kFloat32);
    const float* src = maps_cpu.data_ptr<float>();
    float* dst = out.data_ptr<float>();

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int64_t idx = static_cast<int64_t>(r * cols + c);
            if (idx >= count) continue;
            const float* tile = src + idx * h * w;
            const int64_t y0 = static_cast<int64_t>(r) * (tile_h + pad);
            const int64_t x0 = static_cast<int64_t>(c) * (tile_w + pad);
            for (int64_t y = 0; y < h; ++y) {
                for (int64_t x = 0; x < w; ++x) {
                    const float val = tile[y * w + x];
                    for (int sy = 0; sy < scale; ++sy) {
                        float* row_ptr = dst + (y0 + y * scale + sy) * out_w + x0 + x * scale;
                        for (int sx = 0; sx < scale; ++sx) row_ptr[sx] = val;
                    }
                }
            }
        }
    }
    return out;
}

// --8<-- [start:model]
// Official PyTorch C++ LibTorch MNIST CNN:
// https://github.com/pytorch/examples/blob/main/cpp/mnist/mnist.cpp
struct NetImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::Dropout2d conv2_drop{nullptr};
    torch::nn::Linear fc1{nullptr};
    torch::nn::Linear fc2{nullptr};

    NetImpl() {
        conv1 = register_module(
            "conv1", torch::nn::Conv2d(torch::nn::Conv2dOptions(1, 10, /*kernel_size=*/5)));
        conv2 = register_module(
            "conv2", torch::nn::Conv2d(torch::nn::Conv2dOptions(10, 20, /*kernel_size=*/5)));
        conv2_drop = register_module("conv2_drop", torch::nn::Dropout2d());
        fc1 = register_module("fc1", torch::nn::Linear(320, 50));
        fc2 = register_module("fc2", torch::nn::Linear(50, 10));
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(torch::max_pool2d(conv1->forward(x), 2));
        x = torch::relu(
            torch::max_pool2d(conv2_drop->forward(conv2->forward(x)), 2));
        x = x.reshape({-1, 320});
        x = torch::relu(fc1->forward(x));
        x = torch::dropout(x, /*p=*/0.5, /*training=*/is_training());
        x = fc2->forward(x);
        return torch::log_softmax(x, /*dim=*/1);
    }

    // Post-ReLU conv1 feature maps for live activation inspection.
    torch::Tensor conv1_activations(const torch::Tensor& x) {
        return torch::relu(conv1->forward(x));
    }

    // Post-ReLU fc1 hidden representation (50-D) for 3-D embedding projection.
    torch::Tensor hidden(torch::Tensor x) {
        x = torch::relu(torch::max_pool2d(conv1->forward(x), 2));
        x = torch::relu(
            torch::max_pool2d(conv2_drop->forward(conv2->forward(x)), 2));
        x = x.reshape({-1, 320});
        return torch::relu(fc1->forward(x));
    }
};
TORCH_MODULE(Net);
// --8<-- [end:model]

inline void sync_device(const torch::Device& device) {
#if defined(__APPLE__)
    if (device.is_mps()) {
        torch::mps::synchronize();
        return;
    }
#endif
    if (device.is_cuda()) {
        torch::cuda::synchronize();
    }
}

// Verify that the installed LibTorch supports every op of Net on `candidate`.
inline bool verify_device_ops(const torch::Device& candidate, std::string* err_out = nullptr) {
    if (candidate.is_cpu()) return true;
    try {
        Net probe;
        probe->to(candidate);
        probe->train();
        torch::optim::SGD opt(
            probe->parameters(),
            torch::optim::SGDOptions(kLearningRate).momentum(kMomentum));
        auto x = torch::zeros({2, 1, 28, 28}, torch::TensorOptions(candidate).dtype(torch::kFloat32));
        auto y = torch::zeros({2}, torch::TensorOptions(candidate).dtype(torch::kInt64));
        opt.zero_grad();
        auto out = probe->forward(x);
        auto loss = torch::nn::functional::nll_loss(out, y);
        loss.backward();
        opt.step();
        sync_device(candidate);
        return true;
    } catch (const std::exception& e) {
        if (err_out) *err_out = e.what();
        return false;
    }
}

inline auto make_mapped_mnist(const std::string& data_dir,
                              torch::data::datasets::MNIST::Mode mode) {
    return torch::data::datasets::MNIST(data_dir, mode)
        .map(torch::data::transforms::Normalize<>(kMnistMean, kMnistStd))
        .map(torch::data::transforms::Stack<>());
}

using MappedMnistDataset = decltype(make_mapped_mnist(
    std::declval<const std::string&>(),
    torch::data::datasets::MNIST::Mode::kTrain));
using TrainLoaderPtr = decltype(torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
    std::declval<MappedMnistDataset>(), size_t{1}));
using TestLoaderPtr = decltype(torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
    std::declval<MappedMnistDataset>(), size_t{1}));

struct MnistBundle {
    TrainLoaderPtr train_loader;
    TestLoaderPtr  test_loader;
    size_t         train_size = 0;
    size_t         test_size = 0;
    torch::Tensor  probe_x;      // [N, 1, 28, 28] on dev
    torch::Tensor  probe_y;      // [N] int64 on dev
    torch::Tensor  probe_y_cpu;  // [N] int64 contiguous on CPU
};

inline MnistBundle load_mnist_bundle(const std::string& data_dir,
                                     torch::Device dev,
                                     int64_t batch_size = kTrainBatchSize,
                                     int64_t test_batch_size = kTestBatchSize,
                                     int64_t probe_size = kProbeSize) {
    MnistBundle bundle;
    auto train_dataset = make_mapped_mnist(data_dir, torch::data::datasets::MNIST::Mode::kTrain);
    bundle.train_size = train_dataset.size().value();
    bundle.train_loader =
        torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
            std::move(train_dataset),
            static_cast<size_t>((std::max)(int64_t{1}, batch_size)));

    auto test_dataset = make_mapped_mnist(data_dir, torch::data::datasets::MNIST::Mode::kTest);
    bundle.test_size = test_dataset.size().value();

    const size_t clamped_probe = (std::min)(
        static_cast<size_t>((std::max)(int64_t{1}, probe_size)),
        (std::max)(bundle.test_size, size_t{1}));
    auto probe_dataset = make_mapped_mnist(data_dir, torch::data::datasets::MNIST::Mode::kTest);
    auto probe_loader =
        torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
            std::move(probe_dataset), clamped_probe);
    for (auto& batch : *probe_loader) {
        bundle.probe_x = batch.data.to(dev);
        bundle.probe_y_cpu = batch.target.to(torch::kCPU).to(torch::kInt64).contiguous();
        bundle.probe_y = bundle.probe_y_cpu.to(dev);
        break;
    }

    bundle.test_loader =
        torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
            std::move(test_dataset),
            static_cast<size_t>((std::max)(int64_t{1}, test_batch_size)));
    return bundle;
}

struct BatchMetrics {
    float loss = 0.0f;
    float accuracy = 0.0f;  // fraction in [0.0, 1.0]
};

inline BatchMetrics train_batch(Net& model,
                                torch::optim::Optimizer& optimizer,
                                const torch::Tensor& data,
                                const torch::Tensor& targets) {
    optimizer.zero_grad();
    auto output = model->forward(data);
    auto loss = torch::nn::functional::nll_loss(output, targets);
    loss.backward();
    optimizer.step();

    const float loss_val = loss.item<float>();
    const float acc =
        output.argmax(1).eq(targets).to(torch::kFloat32).mean().item<float>();
    return {loss_val, acc};
}

struct ProbeOutput {
    torch::Tensor conv1_act0;  // [10, 24, 24] post-ReLU on fixed digit 0
    torch::Tensor hidden;      // [N, 50] post-ReLU fc1 hidden features
    torch::Tensor log_probs;   // [N, 10] log_softmax output
};

inline ProbeOutput run_probe(Net& model, const torch::Tensor& probe_x) {
    const bool was_training = model->is_training();
    model->eval();
    ProbeOutput out;
    {
        torch::NoGradGuard ng;
        auto c1 = torch::relu(model->conv1->forward(probe_x));
        out.conv1_act0 = c1[0].detach();
        auto x = torch::max_pool2d(c1, 2);
        x = torch::relu(torch::max_pool2d(model->conv2_drop->forward(model->conv2->forward(x)), 2));
        x = x.reshape({-1, 320});
        auto h = torch::relu(model->fc1->forward(x));
        out.hidden = h.detach();
        out.log_probs = torch::log_softmax(model->fc2->forward(h), /*dim=*/1).detach();
    }
    if (was_training) model->train();
    return out;
}

struct EvalMetrics {
    double loss = 0.0;
    double accuracy = 0.0;  // fraction in [0.0, 1.0]
    bool cancelled = false;
};

template <typename Loader>
inline EvalMetrics evaluate_dataset(Net& model,
                                    Loader& test_loader,
                                    size_t test_size,
                                    torch::Device dev,
                                    const std::function<bool()>& is_cancelled = {}) {
    const bool was_training = model->is_training();
    model->eval();
    double test_loss_sum = 0.0;
    int64_t correct = 0;
    int64_t seen = 0;
    bool cancelled = false;
    {
        torch::NoGradGuard ng;
        for (const auto& batch : test_loader) {
            if (is_cancelled && is_cancelled()) {
                cancelled = true;
                break;
            }
            auto data = batch.data.to(dev);
            auto targets = batch.target.to(dev);
            auto output = model->forward(data);
            test_loss_sum += torch::nn::functional::nll_loss(
                                 output, targets,
                                 torch::nn::functional::NLLLossFuncOptions().reduction(torch::kSum))
                                 .template item<double>();
            correct += output.argmax(1).eq(targets).sum().template item<int64_t>();
            seen += targets.size(0);
        }
    }
    if (was_training) model->train();
    const size_t total = seen > 0 ? static_cast<size_t>(seen) : test_size;
    const double denom = static_cast<double>((std::max)(total, size_t{1}));
    return {test_loss_sum / denom, static_cast<double>(correct) / denom, cancelled};
}

}  // namespace mnist
