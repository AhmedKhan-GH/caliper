// C++ Metal producer helper for tests/programmable_graphics/viewer_driver.py.
//
// Runs the shared LibTorch MNIST CNN on CPU while publishing probe.labels (i32)
// and probe.logits (f32) in fresh shared MTLBuffers through Caliper::Caliper.
// This lets Metal WGSL derive passes (digit_ring@1 and confusion_grid@1) run
// on machines with a Metal device where PyTorch MPS is unavailable.
#include "mnist_common.hpp"

#include <caliper/torch.hpp>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace {

struct Args {
    bool check_metal = false;
    bool watch_stdin = false;
    int64_t probe_every = 1;
    int64_t probe_size = 512;
    int64_t seed = 1;
    double pace = 0.015;
    int epochs = static_cast<int>(mnist::kNumberOfEpochs);
    std::optional<int64_t> steps;
    std::string data_dir;
    std::string script_path;
};

bool parse_args(int argc, char** argv, Args* args, int* exit_code) {
    auto need_value = [&](int& i, const char* flag) -> std::optional<std::string> {
        if (i + 1 >= argc) {
            std::cerr << "error: " << flag << " requires a value\n";
            *exit_code = 2;
            return std::nullopt;
        }
        return std::string(argv[++i]);
    };

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--check-metal") {
                args->check_metal = true;
            } else if (a == "--watch-stdin") {
                args->watch_stdin = true;
            } else if (a == "--probe-every") {
                auto v = need_value(i, "--probe-every");
                if (!v) return false;
                args->probe_every = std::stoll(*v);
            } else if (a == "--probe-size") {
                auto v = need_value(i, "--probe-size");
                if (!v) return false;
                args->probe_size = std::stoll(*v);
            } else if (a == "--seed") {
                auto v = need_value(i, "--seed");
                if (!v) return false;
                args->seed = std::stoll(*v);
            } else if (a == "--pace") {
                auto v = need_value(i, "--pace");
                if (!v) return false;
                args->pace = std::stod(*v);
            } else if (a == "--epochs") {
                auto v = need_value(i, "--epochs");
                if (!v) return false;
                args->epochs = std::stoi(*v);
            } else if (a == "--steps") {
                auto v = need_value(i, "--steps");
                if (!v) return false;
                args->steps = std::stoll(*v);
            } else if (a == "--data-dir") {
                auto v = need_value(i, "--data-dir");
                if (!v) return false;
                args->data_dir = *v;
            } else if (a == "--script-path") {
                auto v = need_value(i, "--script-path");
                if (!v) return false;
                args->script_path = *v;
            } else {
                std::cerr << "error: unknown option: " << a << "\n";
                *exit_code = 2;
                return false;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "error: invalid argument: " << e.what() << "\n";
        *exit_code = 2;
        return false;
    }

    if (args->probe_size < 1) {
        std::cerr << "error: --probe-size must be >= 1\n";
        *exit_code = 2;
        return false;
    }
    if (args->epochs < 1) {
        std::cerr << "error: --epochs must be >= 1\n";
        *exit_code = 2;
        return false;
    }
    if (args->steps.has_value() && *args->steps < 1) {
        std::cerr << "error: --steps must be >= 1\n";
        *exit_code = 2;
        return false;
    }
    return true;
}

void publish_metal_tensor(const char* name, id<MTLDevice> dev, const void* data, size_t bytes,
                          caliper::DType dt, std::vector<int64_t> shape) {
    @autoreleasepool {
        id<MTLBuffer> buf = [dev newBufferWithBytes:data
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
        if (buf == nil) {
            throw std::runtime_error(std::string("failed to allocate MTLBuffer for ") + name);
        }
        void* raw_buf = (__bridge_retained void*)buf;
        std::shared_ptr<const void> owner(raw_buf, [](const void* p) {
            if (p) {
                @autoreleasepool {
                    id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)const_cast<void*>(p);
                    (void)b;
                }
            }
        });
        std::vector<int64_t> cpu_shape = shape;
        auto to_cpu = [owner, raw_buf, dt, cpu_shape = std::move(cpu_shape)]() -> caliper::TensorView {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)raw_buf;
            return caliper::TensorView::from_cpu([b contents], dt, cpu_shape, {}, owner);
        };
        caliper::publish(
            name,
            caliper::TensorView::from_metal(raw_buf, 0, dt, std::move(shape), {},
                                            std::move(owner), std::move(to_cpu)));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    int parse_exit = 0;
    if (!parse_args(argc, argv, &args, &parse_exit)) {
        return parse_exit;
    }

    if (args.watch_stdin) {
        // The managed launcher holds the write end open without sending data.
        std::thread([] {
            char byte;
            while (::read(STDIN_FILENO, &byte, 1) < 0 && errno == EINTR) {}
            std::_Exit(EXIT_FAILURE);
        }).detach();
    }

    @autoreleasepool {
        id<MTLDevice> mtl = MTLCreateSystemDefaultDevice();
        if (args.check_metal) {
            return mtl != nil ? 0 : 3;
        }
        if (mtl == nil) {
            std::cerr << "caliper_dashboard_viewer_producer: no Metal device available\n";
            return 3;
        }

        try {
            torch::manual_seed(args.seed);

            const std::string data_dir = mnist::find_mnist_dir(args.data_dir);
            if (data_dir.empty()) {
                std::cerr << "MNIST dataset not found (expected IDX files under "
                          << mnist::expected_cache_path(args.data_dir) << ")\n";
                return 2;
            }

            auto bundle = mnist::load_mnist_bundle(
                data_dir, torch::kCPU, mnist::kTrainBatchSize, mnist::kTestBatchSize, args.probe_size);
            if (!bundle.probe_x.defined() || bundle.probe_x.size(0) == 0) {
                std::cerr << "error: MNIST test split is empty\n";
                return 1;
            }

            mnist::Net model;
            torch::optim::SGD optimizer(
                model->parameters(),
                torch::optim::SGDOptions(mnist::kLearningRate).momentum(mnist::kMomentum));

            const torch::Tensor probe_labels = bundle.probe_y_cpu.to(torch::kInt32).contiguous();
            publish_metal_tensor(
                "probe.labels",
                mtl,
                probe_labels.data_ptr<int32_t>(),
                static_cast<size_t>(probe_labels.numel()) * sizeof(int32_t),
                caliper::DType::I32,
                {probe_labels.size(0)});

            auto publish_probe_logits = [&]() {
                at::DisableRecordFunctionGuard no_rf;
                const mnist::ProbeOutput probe = mnist::run_probe(model, bundle.probe_x);
                const torch::Tensor lp = probe.log_probs.to(torch::kCPU).to(torch::kFloat32).contiguous();
                publish_metal_tensor(
                    "probe.logits",
                    mtl,
                    lp.data_ptr<float>(),
                    static_cast<size_t>(lp.numel()) * sizeof(float),
                    caliper::DType::F32,
                    {lp.size(0), lp.size(1)});
            };
            publish_probe_logits();

            caliper::WatchOptions watch_opts;
            watch_opts.activations = false;
            watch_opts.groups = false;
            caliper::ServeOptions sopts;
            sopts.port = 0;
            sopts.script = args.script_path.empty() ? std::string("train.py") : args.script_path;
            sopts.control = true;
            sopts.programs = true;
            watch_opts.serve_options = sopts;
            auto watch = caliper::watch(*model, optimizer, watch_opts);

            model->train();
            int64_t step = 0;
            bool stop_reached = false;
            for (int epoch = 0; epoch < args.epochs && !stop_reached; ++epoch) {
                for (const auto& batch : *bundle.train_loader) {
                    const mnist::BatchMetrics bm =
                        mnist::train_batch(model, optimizer, batch.data, batch.target);
                    ++step;
                    caliper::series(static_cast<double>(bm.accuracy), "accuracy");
                    if (step == 1 || (args.probe_every > 0 && step % args.probe_every == 0)) {
                        publish_probe_logits();
                    }
                    if (args.pace > 0.0) {
                        std::this_thread::sleep_for(std::chrono::duration<double>(args.pace));
                    }
                    if (args.steps.has_value() && step >= *args.steps) {
                        stop_reached = true;
                        break;
                    }
                }
            }

            if (!args.steps.has_value()) {
                // The final probe needs one more checkpoint. Keep that step fixed, as in train.cpp.
                const int64_t linger_step = step + 1;
                while (caliper::default_session().serving()) {
                    if (!caliper::paused()) {
                        caliper::step(linger_step);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }

            watch.remove();
            caliper::close();
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "caliper_dashboard_viewer_producer: " << e.what() << "\n";
            caliper::close();
            return 1;
        }
    }
}
