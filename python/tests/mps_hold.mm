// Test-only hold on PyTorch's current MPS stream. No device workload sets its duration.
#include <ATen/mps/MPSStream.h>

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string last_error;

struct Hold {
    at::mps::MPSStream* stream = nullptr;
    id<MTLSharedEvent> event = nil;

    ~Hold() { event.signaledValue = 1; }
};

void on_stream(at::mps::MPSStream* stream, void (^operation)()) {
    __block std::exception_ptr error;
    dispatch_sync(stream->queue(), ^{
        @autoreleasepool {
            try {
                operation();
            } catch (...) {
                error = std::current_exception();
            }
        }
    });
    if (error) std::rethrow_exception(error);
}
} // namespace

extern "C" const char* caliper_test_mps_hold_error() { return last_error.c_str(); }

extern "C" void* caliper_test_mps_hold_create() {
    try {
        @autoreleasepool {
            auto hold = std::make_unique<Hold>();
            Hold* state = hold.get();
            state->stream = at::mps::getCurrentMPSStream();
            state->event = [state->stream->device() newSharedEvent];
            if (!state->event) throw std::runtime_error("could not create the MPS hold event");
            on_stream(state->stream, ^{
                auto* stream = state->stream;
                stream->endKernelCoalescing();
                // The SDK identifies rootCommandBuffer as the buffer that commitAndContinue
                // commits. Borrow it only inside PyTorch's serial queue.
                [stream->commandBuffer().rootCommandBuffer encodeWaitForEvent:state->event value:1];
                stream->synchronize(at::mps::SyncType::COMMIT);
            });
            return hold.release();
        }
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

extern "C" void caliper_test_mps_hold_release(void* handle) {
    // CPU release needs neither PyTorch's serial queue nor the main dispatch queue.
    static_cast<Hold*>(handle)->event.signaledValue = 1;
}

extern "C" bool caliper_test_mps_hold_destroy(void* handle) {
    std::unique_ptr<Hold> hold(static_cast<Hold*>(handle));
    hold->event.signaledValue = 1;
    Hold* state = hold.get();
    try {
        on_stream(state->stream, ^{
            state->stream->synchronize(at::mps::SyncType::COMMIT_AND_WAIT);
        });
        return true;
    } catch (const std::exception& error) {
        last_error = error.what();
        return false;
    }
}
