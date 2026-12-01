"""Record the real Metal zero-copy frame trace from PyTorch MPS to Caliper's Metal renderer.

    CALIPER_METAL_STATS=1 PYTHONPATH=cmake-build-notorch/py \
        .venv/bin/python docs/assets/animations/zero-copy-handoff/record.py \
        --data-dir ~/.cache/caliper/mnist \
        --out docs/assets/animations/zero-copy-handoff/trace.json

The recorder runs two threads concurrently on Apple Silicon:

1. Training thread (worker thread): trains `caliper.examples.mnist.Net()` with Adadelta on MPS
   (batch size 64), recording exact `mach_absolute_time()` (`time.perf_counter_ns()`) spans for
   `forward`, `backward`, `step`, and `waits: loss` (`loss.item()`), plus `torch.mps.Event` GPU
   durations for every step.
2. Frame thread (main thread, 60 Hz): attaches `libcaliper_embed.dylib` (`CALIPER_METAL_STATS=1`)
   to a small, non-activating borderless `NSWindow`, hands `model.fc1.weight` (128 x 9216 float32,
   4,718,592 bytes) across the stream-ordered zero-copy contract (`CaliperTensor.stream =
   producer_queue`, no `torch.mps.synchronize()`), and renders frames through `caliper_core_frame`.

A small Objective-C++ helper dylib compiled into a temporary working directory swizzles the Metal
command queue, command buffer, `CAMetalLayer`, and ImGui Metal hooks to capture every sub-span on
the frame thread, every `GPUStartTime`/`GPUEndTime` on both Torch's and Caliper's `MTLCommandQueue`,
the `MTLSharedEvent` signal/wait counter values, and `MTLDrawable.presentedTime` at VSYNC. All
timestamps live on macOS's single `mach_absolute_time()` (`CACurrentMediaTime()`) clock.
"""
from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import caliper
try:
    from caliper.examples import mnist
except ModuleNotFoundError:
    _py_pkg = Path(__file__).resolve().parents[4] / "python" / "caliper"
    if _py_pkg.is_dir() and str(_py_pkg) not in caliper.__path__:
        caliper.__path__.append(str(_py_pkg))
    from caliper.examples import mnist

VIEW = "fc1.weight"
WINDOW_MS = 20.0

HELPER_MM_SRC = r"""
#import <Cocoa/Cocoa.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <dispatch/dispatch.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <os/signpost.h>
#import <pthread.h>
#import <fcntl.h>
#import <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <caliper/embed.h>
#include <caliper/services/tensor_bridge_v1_1.h>

namespace torch {
namespace mps {
void commit();
void* get_command_buffer();
void* get_dispatch_queue();
}  // namespace mps
}  // namespace torch

namespace {

// Standard DLPack 0.8 ABI layout (matches PyTorch tensor.__dlpack__()).
struct DLDevice {
    int32_t device_type;
    int32_t device_id;
};
struct DLDataType {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
};
struct DLTensor {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};
struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(DLManagedTensor* self);
};

constexpr int32_t kDLMetal = 8;
constexpr uint8_t kDLFloat = 2;

static uint64_t current_tid() {
    uint64_t tid = 0;
    pthread_threadid_np(nullptr, &tid);
    return tid;
}

static void* mtl_command_queue_of(void* command_buffer) {
    using Send = void* (*)(void*, SEL);
    return command_buffer
        ? ((Send)objc_msgSend)(command_buffer, sel_registerName("commandQueue"))
        : nullptr;
}

struct MpsProbeCtx {
    void* queue = nullptr;
    void* cb = nullptr;
};

static void mps_handoff_probe(void* raw) {
    auto* ctx = static_cast<MpsProbeCtx*>(raw);
    ctx->cb = torch::mps::get_command_buffer();
    ctx->queue = mtl_command_queue_of(ctx->cb);
    if (ctx->queue != nullptr) {
        torch::mps::commit();
    }
}

static void* mps_commit_and_get_queue(void** out_cb) {
    MpsProbeCtx ctx{};
    if (void* dq = torch::mps::get_dispatch_queue()) {
        dispatch_sync_f((__bridge dispatch_queue_t)dq, &ctx, &mps_handoff_probe);
    }
    if (out_cb) *out_cb = ctx.cb;
    return ctx.queue;
}

// Signpost log for Instruments / os_signpost tracing.
static os_log_t g_sp_log = nullptr;
static os_signpost_id_t g_sp_train_id = OS_SIGNPOST_ID_INVALID;
static os_signpost_id_t g_sp_frame_id = OS_SIGNPOST_ID_INVALID;

// Swizzle / recording state.
enum QueueKind : int { kQueueTorch = 0, kQueueCaliper = 1, kQueueOther = 2 };
enum CbRole : int { kRoleTorch = 0, kRoleSig = 1, kRoleCmap = 2, kRoleFrame = 3, kRoleOther = 4 };

struct CbTag {
    CbRole role = kRoleOther;
    int frame_idx = -1;
    uint64_t signal_val = 0;
    uint64_t wait_val = 0;
    bool has_present = false;
    double present_call_s = 0.0;
};

struct CbRec {
    uint64_t id = 0;
    int queue_kind = kQueueOther;
    int role = kRoleOther;
    int frame_idx = -1;
    uint64_t commit_tid = 0;
    bool from_frame_thread = false;
    bool in_mps_commit = false;
    double cpu_commit_s = 0.0;
    double gpu_start_s = 0.0;
    double gpu_end_s = 0.0;
    double kernel_start_s = 0.0;
    double kernel_end_s = 0.0;
    double completed_cpu_s = 0.0;
    uint64_t signal_val = 0;
    uint64_t wait_val = 0;
    bool has_present = false;
    double present_call_s = 0.0;
    double presented_s = 0.0;
    double presented_handler_cpu_s = 0.0;
    int status = 0;
    bool completed = false;
};

struct FrameRec {
    int frame_idx = -1;
    bool is_warmup = false;
    double t_tensor_start = 0.0;
    double t_tensor_end = 0.0;
    double t_commit_start = 0.0;
    double t_commit_end = 0.0;
    double t_view_start = 0.0;
    double t_order_start = 0.0;
    double t_sig_encode = 0.0;
    double t_sig_commit = 0.0;
    double t_order_end = 0.0;
    double t_cmap_commit = 0.0;
    double t_view_end = 0.0;
    double t_frame_start = 0.0;
    double t_drawable_start = 0.0;
    double t_drawable_end = 0.0;
    double t_new_frame_end = 0.0;
    double t_render_start = 0.0;
    double t_frame_commit = 0.0;
    double t_frame_end = 0.0;
    bool had_drawable = false;
    bool window_visible = false;
    uint64_t event_val = 0;
    uint64_t torch_commit_cb_id = 0;
    uint64_t sig_cb_id = 0;
    uint64_t cmap_cb_id = 0;
    uint64_t frame_cb_id = 0;
    double core_view_ms = 0.0;
    int imported = 0;
    int width = 0;
    int height = 0;
    uint64_t updates = 0;
    uint64_t creates = 0;
    std::string path;
};

static std::mutex g_mu;
static std::vector<CbRec> g_cbs;
static std::unordered_map<void*, CbTag> g_cb_tags;
static std::vector<FrameRec> g_frames;
static std::atomic<bool> g_recording{false};
static std::atomic<uint64_t> g_next_cb_id{1};

static void* g_producer_queue = nullptr;
static void* g_caliper_queue = nullptr;
static uint64_t g_frame_tid = 0;

static thread_local bool t_in_attach_canvas = false;
static thread_local bool t_in_mps_commit = false;
static thread_local bool t_in_view_tensor = false;
static thread_local bool t_in_frame = false;
static thread_local FrameRec* t_cur_frame = nullptr;

// Core + Window + Activity state.
static CaliperCore* g_core = nullptr;
static NSWindow* g_window = nil;
static id<NSObject> g_activity = nil;
static int g_fb_w = 0;
static int g_fb_h = 0;
static double g_backing_scale = 1.0;
static int g_screen_max_fps = 60;
static double g_nominal_refresh_ms = 1000.0 / 60.0;
static int g_display_asleep = 0;
static int g_display_active = 0;
static int g_display_online = 0;
static uint32_t g_bridge_caps = 0;
static std::string g_metal_stats_line;
static std::string g_diag_json;
static std::string g_torch_cb_class_name;
static std::string g_hw_cb_class_name;

// Original IMP pointers for swizzled selectors.
using ImpNewQueue = id<MTLCommandQueue> (*)(id, SEL);
using ImpNewCB = id<MTLCommandBuffer> (*)(id, SEL);
using ImpCommit = void (*)(id, SEL);
using ImpSigEvent = void (*)(id, SEL, id<MTLEvent>, uint64_t);
using ImpWaitEvent = void (*)(id, SEL, id<MTLEvent>, uint64_t);
using ImpPresent = void (*)(id, SEL, id<MTLDrawable>);
using ImpNextDrawable = id<CAMetalDrawable> (*)(id, SEL);
using ImpFbInit = id (*)(id, SEL, id);
using ImpDequeueBuf = id (*)(id, SEL, NSUInteger, id<MTLDevice>);

static ImpNewQueue orig_newCommandQueue = nullptr;
static ImpNewCB orig_commandBuffer = nullptr;
static ImpCommit orig_commit = nullptr;
static ImpSigEvent orig_encodeSignalEvent = nullptr;
static ImpWaitEvent orig_encodeWaitForEvent = nullptr;
static ImpPresent orig_presentDrawable = nullptr;
static ImpNextDrawable orig_nextDrawable = nullptr;
static ImpFbInit orig_fbInit = nullptr;
static ImpDequeueBuf orig_dequeueBuf = nullptr;
static bool g_swizzled = false;

static id<MTLCommandQueue> hooked_newCommandQueue(id self, SEL _cmd) {
    id<MTLCommandQueue> q = orig_newCommandQueue(self, _cmd);
    if (t_in_attach_canvas && q != nil && g_caliper_queue == nullptr) {
        g_caliper_queue = (__bridge void*)q;
    }
    return q;
}

static id<MTLCommandBuffer> hooked_commandBuffer(id self, SEL _cmd) {
    double t_before = 0.0;
    const bool is_sig_alloc = (t_in_view_tensor && g_producer_queue != nullptr &&
                               (__bridge void*)self == g_producer_queue);
    if (is_sig_alloc) {
        t_before = CACurrentMediaTime();
        if (t_cur_frame != nullptr && t_cur_frame->t_order_start == 0.0) {
            t_cur_frame->t_order_start = t_before;
        }
    }
    id<MTLCommandBuffer> cb = orig_commandBuffer(self, _cmd);
    if (cb != nil) {
        if (is_sig_alloc) {
            std::lock_guard<std::mutex> lk(g_mu);
            CbTag& tag = g_cb_tags[(__bridge void*)cb];
            tag.role = kRoleSig;
            tag.frame_idx = t_cur_frame ? t_cur_frame->frame_idx : -1;
        } else if (t_in_view_tensor && g_caliper_queue != nullptr &&
                   (__bridge void*)self == g_caliper_queue) {
            std::lock_guard<std::mutex> lk(g_mu);
            CbTag& tag = g_cb_tags[(__bridge void*)cb];
            tag.role = kRoleCmap;
            tag.frame_idx = t_cur_frame ? t_cur_frame->frame_idx : -1;
        } else if (t_in_frame && g_caliper_queue != nullptr &&
                   (__bridge void*)self == g_caliper_queue) {
            std::lock_guard<std::mutex> lk(g_mu);
            CbTag& tag = g_cb_tags[(__bridge void*)cb];
            tag.role = kRoleFrame;
            tag.frame_idx = t_cur_frame ? t_cur_frame->frame_idx : -1;
        }
    }
    return cb;
}

static void hooked_encodeSignalEvent(id self, SEL _cmd, id<MTLEvent> ev, uint64_t val) {
    if (t_in_view_tensor) {
        double now = CACurrentMediaTime();
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cb_tags.find((__bridge void*)self);
        if (it != g_cb_tags.end() && it->second.role == kRoleSig) {
            it->second.signal_val = val;
            if (t_cur_frame != nullptr) {
                t_cur_frame->event_val = val;
                t_cur_frame->t_sig_encode = now;
            }
        }
    }
    orig_encodeSignalEvent(self, _cmd, ev, val);
}

static void hooked_encodeWaitForEvent(id self, SEL _cmd, id<MTLEvent> ev, uint64_t val) {
    orig_encodeWaitForEvent(self, _cmd, ev, val);
    if (t_in_view_tensor) {
        double now = CACurrentMediaTime();
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cb_tags.find((__bridge void*)self);
        if (it != g_cb_tags.end() && it->second.role == kRoleCmap) {
            it->second.wait_val = val;
            if (t_cur_frame != nullptr && t_cur_frame->t_order_end == 0.0) {
                t_cur_frame->t_order_end = now;
            }
        }
    }
}

static void hooked_presentDrawable(id self, SEL _cmd, id<MTLDrawable> drawable) {
    if (drawable != nil && t_in_frame) {
        double now = CACurrentMediaTime();
        int fidx = t_cur_frame ? t_cur_frame->frame_idx : -1;
        void* cb_key = (__bridge void*)self;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            CbTag& tag = g_cb_tags[cb_key];
            tag.has_present = true;
            tag.present_call_s = now;
            if (tag.frame_idx < 0) tag.frame_idx = fidx;
        }
        [drawable addPresentedHandler:^(id<MTLDrawable> d) {
            double pt = d.presentedTime;
            double h_now = CACurrentMediaTime();
            std::lock_guard<std::mutex> lk(g_mu);
            // Match back to the frame's command buffer record.
            for (size_t i = g_cbs.size(); i > 0; --i) {
                CbRec& r = g_cbs[i - 1];
                if (r.role == kRoleFrame && r.frame_idx == fidx) {
                    r.presented_s = pt;
                    r.presented_handler_cpu_s = h_now;
                    break;
                }
            }
        }];
    }
    orig_presentDrawable(self, _cmd, drawable);
}

static void hooked_commit(id self, SEL _cmd) {
    id<MTLCommandQueue> q = [self commandQueue];
    void* qptr = (__bridge void*)q;
    int qkind = kQueueOther;
    if (g_producer_queue != nullptr && qptr == g_producer_queue) {
        qkind = kQueueTorch;
    } else if (g_caliper_queue != nullptr && qptr == g_caliper_queue) {
        qkind = kQueueCaliper;
    }

    CbTag tag{};
    bool had_tag = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cb_tags.find((__bridge void*)self);
        if (it != g_cb_tags.end()) {
            tag = it->second;
            had_tag = true;
            g_cb_tags.erase(it);
        }
    }

    if (g_recording.load(std::memory_order_acquire) &&
        (qkind == kQueueTorch || qkind == kQueueCaliper)) {
        const double commit_s = CACurrentMediaTime();
        const uint64_t tid = current_tid();
        const uint64_t cbid = g_next_cb_id.fetch_add(1, std::memory_order_relaxed);
        int role = had_tag ? static_cast<int>(tag.role)
                           : (qkind == kQueueTorch ? static_cast<int>(kRoleTorch)
                                                   : static_cast<int>(kRoleOther));

        size_t idx = 0;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            idx = g_cbs.size();
            CbRec rec{};
            rec.id = cbid;
            rec.queue_kind = qkind;
            rec.role = role;
            rec.frame_idx = had_tag ? tag.frame_idx : (t_cur_frame ? t_cur_frame->frame_idx : -1);
            rec.commit_tid = tid;
            rec.from_frame_thread = (tid == g_frame_tid);
            rec.in_mps_commit = t_in_mps_commit;
            rec.cpu_commit_s = commit_s;
            rec.signal_val = tag.signal_val;
            rec.wait_val = tag.wait_val;
            rec.has_present = tag.has_present;
            rec.present_call_s = tag.present_call_s;
            g_cbs.push_back(rec);
        }

        if (t_cur_frame != nullptr) {
            if (t_in_mps_commit && qkind == kQueueTorch) {
                t_cur_frame->torch_commit_cb_id = cbid;
            } else if (t_in_view_tensor && role == kRoleSig) {
                t_cur_frame->sig_cb_id = cbid;
                t_cur_frame->t_sig_commit = commit_s;
            } else if (t_in_view_tensor && role == kRoleCmap) {
                t_cur_frame->cmap_cb_id = cbid;
                t_cur_frame->t_cmap_commit = commit_s;
            } else if (t_in_frame && role == kRoleFrame) {
                t_cur_frame->frame_cb_id = cbid;
                t_cur_frame->t_frame_commit = commit_s;
            }
        }

        [self addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const double gs = done.GPUStartTime;
            const double ge = done.GPUEndTime;
            const double ks = done.kernelStartTime;
            const double ke = done.kernelEndTime;
            const double cpu_done = CACurrentMediaTime();
            const int st = (int)done.status;
            std::lock_guard<std::mutex> lk(g_mu);
            if (idx < g_cbs.size() && g_cbs[idx].id == cbid) {
                CbRec& r = g_cbs[idx];
                r.gpu_start_s = gs;
                r.gpu_end_s = ge;
                r.kernel_start_s = ks;
                r.kernel_end_s = ke;
                r.completed_cpu_s = cpu_done;
                r.status = st;
                r.completed = true;
            }
        }];
    }
    orig_commit(self, _cmd);
}

static id<CAMetalDrawable> hooked_nextDrawable(id self, SEL _cmd) {
    if (t_in_frame && t_cur_frame != nullptr) {
        double t0 = CACurrentMediaTime();
        id<CAMetalDrawable> d = orig_nextDrawable(self, _cmd);
        double t1 = CACurrentMediaTime();
        t_cur_frame->t_drawable_start = t0;
        t_cur_frame->t_drawable_end = t1;
        t_cur_frame->had_drawable = (d != nil);
        return d;
    }
    return orig_nextDrawable(self, _cmd);
}

static id hooked_fbInit(id self, SEL _cmd, id desc) {
    id r = orig_fbInit(self, _cmd, desc);
    if (t_in_frame && t_cur_frame != nullptr && t_cur_frame->t_new_frame_end == 0.0) {
        t_cur_frame->t_new_frame_end = CACurrentMediaTime();
    }
    return r;
}

static id hooked_dequeueBuf(id self, SEL _cmd, NSUInteger len, id<MTLDevice> dev) {
    if (t_in_frame && t_cur_frame != nullptr && t_cur_frame->t_render_start == 0.0) {
        t_cur_frame->t_render_start = CACurrentMediaTime();
    }
    return orig_dequeueBuf(self, _cmd, len, dev);
}

template <typename Fn>
static bool patch_method(Class cls, SEL sel, Fn replacement, Fn* out_orig) {
    if (!cls) return false;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return false;
    *out_orig = reinterpret_cast<Fn>(method_getImplementation(m));
    method_setImplementation(m, reinterpret_cast<IMP>(replacement));
    return true;
}

static void install_swizzles(id<MTLDevice> dev) {
    if (g_swizzled) return;
    id<MTLCommandQueue> tmp_q = [dev newCommandQueue];
    id<MTLCommandBuffer> tmp_cb = [tmp_q commandBuffer];
    Class dev_cls = object_getClass(dev);
    Class q_cls = object_getClass(tmp_q);
    Class cb_cls = object_getClass(tmp_cb);
    g_hw_cb_class_name = class_getName(cb_cls);

    patch_method(dev_cls, @selector(newCommandQueue), hooked_newCommandQueue, &orig_newCommandQueue);
    patch_method(q_cls, @selector(commandBuffer), hooked_commandBuffer, &orig_commandBuffer);
    patch_method(cb_cls, @selector(commit), hooked_commit, &orig_commit);
    patch_method(cb_cls, @selector(encodeSignalEvent:value:), hooked_encodeSignalEvent, &orig_encodeSignalEvent);
    patch_method(cb_cls, @selector(encodeWaitForEvent:value:), hooked_encodeWaitForEvent, &orig_encodeWaitForEvent);
    patch_method(cb_cls, @selector(presentDrawable:), hooked_presentDrawable, &orig_presentDrawable);
    patch_method([CAMetalLayer class], @selector(nextDrawable), hooked_nextDrawable, &orig_nextDrawable);

    Class fb_cls = NSClassFromString(@"FramebufferDescriptor");
    if (fb_cls) {
        patch_method(fb_cls, @selector(initWithRenderPassDescriptor:), hooked_fbInit, &orig_fbInit);
    }
    Class mc_cls = NSClassFromString(@"MetalContext");
    if (mc_cls) {
        patch_method(mc_cls, @selector(dequeueReusableBufferOfLength:device:), hooked_dequeueBuf, &orig_dequeueBuf);
    }
    g_swizzled = true;
}

static double query_nominal_refresh_ms() {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    CVDisplayLinkRef dl = nullptr;
    double refresh_ms = 1000.0 / 60.0;
    if (CVDisplayLinkCreateWithActiveCGDisplays(&dl) == kCVReturnSuccess && dl != nullptr) {
        CVTime t = CVDisplayLinkGetNominalOutputVideoRefreshPeriod(dl);
        if ((t.flags & kCVTimeIsIndefinite) == 0 && t.timeScale > 0 && t.timeValue > 0) {
            refresh_ms = (static_cast<double>(t.timeValue) / static_cast<double>(t.timeScale)) * 1000.0;
        }
        CVDisplayLinkRelease(dl);
    }
#pragma clang diagnostic pop
    return refresh_ms;
}

static void pump_events() {
    @autoreleasepool {
        while (NSEvent* ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                untilDate:nil
                                                   inMode:NSDefaultRunLoopMode
                                                  dequeue:YES]) {
            [NSApp sendEvent:ev];
        }
    }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

}  // namespace

extern "C" {

double trace_now_s(void) {
    return CACurrentMediaTime();
}

void trace_sp_begin(int kind) {
    if (!g_sp_log) return;
    switch (kind) {
        case 0: os_signpost_interval_begin(g_sp_log, g_sp_train_id, "train.forward"); break;
        case 1: os_signpost_interval_begin(g_sp_log, g_sp_train_id, "train.backward"); break;
        case 2: os_signpost_interval_begin(g_sp_log, g_sp_train_id, "train.step"); break;
        case 3: os_signpost_interval_begin(g_sp_log, g_sp_train_id, "train.wait_loss"); break;
        default: break;
    }
}

void trace_sp_end(int kind) {
    if (!g_sp_log) return;
    switch (kind) {
        case 0: os_signpost_interval_end(g_sp_log, g_sp_train_id, "train.forward"); break;
        case 1: os_signpost_interval_end(g_sp_log, g_sp_train_id, "train.backward"); break;
        case 2: os_signpost_interval_end(g_sp_log, g_sp_train_id, "train.step"); break;
        case 3: os_signpost_interval_end(g_sp_log, g_sp_train_id, "train.wait_loss"); break;
        default: break;
    }
}

int trace_init(const char* data_dir, int width_pt, int height_pt, double alpha) {
    @autoreleasepool {
        g_frame_tid = current_tid();
        g_sp_log = os_log_create("dev.caliper.zerocopy", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
        g_sp_train_id = os_signpost_id_generate(g_sp_log);
        g_sp_frame_id = os_signpost_id_generate(g_sp_log);

        {
            std::lock_guard<std::mutex> lk(g_mu);
            g_cbs.clear();
            g_cbs.reserve(16384);
            g_frames.clear();
            g_frames.reserve(1024);
            g_cb_tags.clear();
        }

        // Discover Torch's MPS command queue via the exact torch.hpp dispatch-serialized handoff.
        void* torch_cb = nullptr;
        g_producer_queue = mps_commit_and_get_queue(&torch_cb);
        if (torch_cb != nullptr) {
            id obj = (__bridge id)torch_cb;
            g_torch_cb_class_name = class_getName(object_getClass(obj));
        }
        if (g_producer_queue == nullptr) {
            std::fprintf(stderr, "[trace] failed to obtain PyTorch MPS command queue\n");
            return 0;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            std::fprintf(stderr, "[trace] no default Metal device\n");
            return 0;
        }
        install_swizzles(dev);

        // Set up non-activating AppKit window so macOS composites drawables and populates presentedTime.
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        [NSApp finishLaunching];

        g_activity = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep |
                                      NSActivityLatencyCritical)
                              reason:@"Caliper Metal zero-copy frame trace recording"];

        NSScreen* screen = [NSScreen mainScreen];
        if (screen == nil && [[NSScreen screens] count] > 0) {
            screen = [[NSScreen screens] objectAtIndex:0];
        }
        g_backing_scale = screen ? (double)screen.backingScaleFactor : 1.0;
        if (g_backing_scale <= 0.0) g_backing_scale = 1.0;
        if (@available(macOS 12.0, *)) {
            g_screen_max_fps = screen ? (int)screen.maximumFramesPerSecond : 60;
        } else {
            g_screen_max_fps = 60;
        }
        g_nominal_refresh_ms = query_nominal_refresh_ms();
        CGDirectDisplayID main_did = CGMainDisplayID();
        g_display_asleep = CGDisplayIsAsleep(main_did) ? 1 : 0;
        g_display_active = CGDisplayIsActive(main_did) ? 1 : 0;
        g_display_online = CGDisplayIsOnline(main_did) ? 1 : 0;

        NSRect vis = screen ? screen.visibleFrame : NSMakeRect(0, 0, 1280, 800);
        NSRect rect = NSMakeRect(vis.origin.x + 24.0, vis.origin.y + 24.0,
                                 (CGFloat)width_pt, (CGFloat)height_pt);
        g_window = [[NSWindow alloc] initWithContentRect:rect
                                               styleMask:NSWindowStyleMaskBorderless
                                                 backing:NSBackingStoreBuffered
                                                   defer:NO];
        [g_window setReleasedWhenClosed:NO];
        [g_window setOpaque:NO];
        [g_window setBackgroundColor:[NSColor colorWithCalibratedWhite:0.07 alpha:1.0]];
        [g_window setAlphaValue:(CGFloat)alpha];
        [g_window setIgnoresMouseEvents:YES];
        [g_window setHasShadow:NO];
        [g_window setLevel:NSFloatingWindowLevel];
        [g_window setCollectionBehavior:(NSWindowCollectionBehaviorCanJoinAllSpaces |
                                         NSWindowCollectionBehaviorStationary)];
        [g_window orderFrontRegardless];
        pump_events();

        g_fb_w = (int)std::lround((double)width_pt * g_backing_scale);
        g_fb_h = (int)std::lround((double)height_pt * g_backing_scale);

        CaliperCoreDesc cdesc{};
        cdesc.struct_size = sizeof(cdesc);
        cdesc.renderer = CALIPER_RENDERER_METAL;
        cdesc.data_dir = data_dir;
        g_core = caliper_core_create(&cdesc);
        if (!g_core) {
            std::fprintf(stderr, "[trace] caliper_core_create failed\n");
            return 0;
        }

        CaliperCanvasDesc cv{};
        cv.struct_size = sizeof(cv);
        cv.mode = CALIPER_CANVAS_WINDOW;
        cv.width = g_fb_w;
        cv.height = g_fb_h;
        cv.content_scale = (float)g_backing_scale;

        t_in_attach_canvas = true;
        int ok = caliper_core_attach_canvas(g_core, (__bridge void*)g_window.contentView, &cv);
        t_in_attach_canvas = false;
        if (!ok) {
            std::fprintf(stderr, "[trace] caliper_core_attach_canvas failed: %s\n",
                         caliper_core_last_error(g_core));
            return 0;
        }

        const auto* bridge = static_cast<const CaliperTensorBridgeV1_1*>(
            caliper_core_get_service(g_core, CALIPER_TENSOR_BRIDGE_V1_1));
        if (bridge && bridge->caps) {
            g_bridge_caps = bridge->caps();
        }
        return 1;
    }
}

void trace_set_recording(int enabled) {
    g_recording.store(enabled != 0, std::memory_order_release);
}

int trace_frame_step(int frame_idx, int is_warmup, const char* view_name,
                     void* dl_managed_ptr, int32_t colormap, float vmin, float vmax,
                     double t_tensor_start_s) {
    @autoreleasepool {
        if (!g_core || !dl_managed_ptr) return 0;
        pump_events();

        FrameRec fr{};
        fr.frame_idx = frame_idx;
        fr.is_warmup = (is_warmup != 0);
        fr.t_tensor_start = t_tensor_start_s;
        fr.window_visible = g_window && (([g_window occlusionState] & NSWindowOcclusionStateVisible) != 0);

        t_cur_frame = &fr;

        // 1. tensor: build CaliperTensor descriptor from PyTorch's DLPack capsule (zero-copy handle).
        os_signpost_interval_begin(g_sp_log, g_sp_frame_id, "frame.tensor");
        const auto* managed = static_cast<const DLManagedTensor*>(dl_managed_ptr);
        const DLTensor& dl = managed->dl_tensor;
        if (dl.device.device_type != kDLMetal || dl.dtype.code != kDLFloat ||
            dl.dtype.bits != 32 || dl.ndim != 2) {
            t_cur_frame = nullptr;
            return 0;
        }
        CaliperTensor ct{};
        ct.struct_size = sizeof(ct);
        ct.data = dl.data;  // id<MTLBuffer>
        ct.dtype = CALIPER_DT_F32;
        ct.ndim = dl.ndim;
        ct.shape[0] = dl.shape[0];
        ct.shape[1] = dl.shape[1];
        if (dl.strides) {
            ct.strides[0] = dl.strides[0];
            ct.strides[1] = dl.strides[1];
        } else {
            ct.strides[0] = dl.shape[1];
            ct.strides[1] = 1;
        }
        ct.device = CALIPER_DEV_METAL;
        ct.device_index = dl.device.device_id;
        ct.stream = nullptr;
        fr.t_tensor_end = CACurrentMediaTime();
        os_signpost_interval_end(g_sp_log, g_sp_frame_id, "frame.tensor");

        // 2. commit: stream_to_tensor equivalent (mps_commit_and_get_queue).
        os_signpost_interval_begin(g_sp_log, g_sp_frame_id, "frame.commit");
        fr.t_commit_start = CACurrentMediaTime();
        t_in_mps_commit = true;
        void* producer_q = mps_commit_and_get_queue(nullptr);
        t_in_mps_commit = false;
        ct.stream = producer_q;
        fr.t_commit_end = CACurrentMediaTime();
        os_signpost_interval_end(g_sp_log, g_sp_frame_id, "frame.commit");

        // 3. caliper_core_view_tensor: cast/import -> order -> encode (no CPU wait!).
        CaliperViewDesc vdesc{};
        vdesc.struct_size = sizeof(vdesc);
        vdesc.name = view_name;
        vdesc.tensor = &ct;
        vdesc.byte_offset = dl.byte_offset;
        vdesc.colormap = colormap;
        vdesc.vmin = vmin;
        vdesc.vmax = vmax;
        vdesc.flags = 0;  // stream-ordered, never CALIPER_VIEW_FLAG_WAIT_GPU

        os_signpost_interval_begin(g_sp_log, g_sp_frame_id, "frame.view_tensor");
        fr.t_view_start = CACurrentMediaTime();
        t_in_view_tensor = true;
        const int vok = caliper_core_view_tensor(g_core, &vdesc);
        t_in_view_tensor = false;
        fr.t_view_end = CACurrentMediaTime();
        os_signpost_interval_end(g_sp_log, g_sp_frame_id, "frame.view_tensor");
        if (!vok) {
            std::fprintf(stderr, "[trace] view_tensor failed: %s\n", caliper_core_last_error(g_core));
            t_cur_frame = nullptr;
            return 0;
        }

        // 4. caliper_core_frame: new_frame -> view UI -> render.
        os_signpost_interval_begin(g_sp_log, g_sp_frame_id, "frame.core_frame");
        fr.t_frame_start = CACurrentMediaTime();
        t_in_frame = true;
        caliper_core_frame(g_core);
        t_in_frame = false;
        fr.t_frame_end = CACurrentMediaTime();
        os_signpost_interval_end(g_sp_log, g_sp_frame_id, "frame.core_frame");

        CaliperViewInfo vi{};
        vi.struct_size = sizeof(vi);
        if (caliper_core_view_info(g_core, view_name, &vi)) {
            fr.core_view_ms = vi.last_update_ms;
            fr.imported = vi.imported;
            fr.width = vi.width;
            fr.height = vi.height;
            fr.updates = vi.updates;
            fr.creates = vi.creates;
            fr.path = vi.path ? vi.path : "";
        }

        t_cur_frame = nullptr;
        if (g_recording.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(g_mu);
            g_frames.push_back(std::move(fr));
        }
        return 1;
    }
}

void trace_drain_gpu(void) {
    @autoreleasepool {
        // Retire every command buffer on both queues so completion + present handlers finish.
        if (g_producer_queue) {
            id<MTLCommandQueue> pq = (__bridge id<MTLCommandQueue>)g_producer_queue;
            id<MTLCommandBuffer> cb = [pq commandBuffer];
            [cb commit];
            [cb waitUntilCompleted];
        }
        if (g_caliper_queue) {
            id<MTLCommandQueue> cq = (__bridge id<MTLCommandQueue>)g_caliper_queue;
            id<MTLCommandBuffer> cb = [cq commandBuffer];
            [cb commit];
            [cb waitUntilCompleted];
        }
        // Pump run loop briefly so WindowServer presentedHandlers deliver final presentedTime values.
        double until = CACurrentMediaTime() + 0.08;
        while (CACurrentMediaTime() < until) {
            pump_events();
            usleep(2000);
        }
    }
}

int trace_write_raw_json(const char* path) {
    std::FILE* f = std::fopen(path, "w");
    if (!f) return 0;

    std::lock_guard<std::mutex> lk(g_mu);
    std::fprintf(f, "{\n");
    std::fprintf(f, " \"meta\": {\n");
    std::fprintf(f, "  \"fb_w\": %d, \"fb_h\": %d, \"backing_scale\": %.3f,\n",
                 g_fb_w, g_fb_h, g_backing_scale);
    std::fprintf(f, "  \"screen_max_fps\": %d, \"nominal_refresh_ms\": %.6f,\n",
                 g_screen_max_fps, g_nominal_refresh_ms);
    std::fprintf(f, "  \"display_asleep\": %s, \"display_active\": %s, \"display_online\": %s,\n",
                 g_display_asleep ? "true" : "false",
                 g_display_active ? "true" : "false",
                 g_display_online ? "true" : "false");
    std::fprintf(f, "  \"bridge_caps\": %u,\n", g_bridge_caps);
    std::fprintf(f, "  \"hw_cb_class\": \"%s\", \"torch_cb_class\": \"%s\",\n",
                 json_escape(g_hw_cb_class_name).c_str(),
                 json_escape(g_torch_cb_class_name).c_str());
    std::fprintf(f, "  \"metal_stats_line\": \"%s\"\n", json_escape(g_metal_stats_line).c_str());
    std::fprintf(f, " },\n");

    std::fprintf(f, " \"frames\": [\n");
    for (size_t i = 0; i < g_frames.size(); ++i) {
        const FrameRec& r = g_frames[i];
        std::fprintf(
            f,
            "  {\"frame_idx\":%d,\"t_tensor_start\":%.9f,\"t_tensor_end\":%.9f,"
            "\"t_commit_start\":%.9f,\"t_commit_end\":%.9f,"
            "\"t_view_start\":%.9f,\"t_order_start\":%.9f,\"t_sig_encode\":%.9f,"
            "\"t_sig_commit\":%.9f,\"t_order_end\":%.9f,\"t_cmap_commit\":%.9f,\"t_view_end\":%.9f,"
            "\"t_frame_start\":%.9f,\"t_drawable_start\":%.9f,\"t_drawable_end\":%.9f,"
            "\"t_new_frame_end\":%.9f,\"t_render_start\":%.9f,\"t_frame_commit\":%.9f,\"t_frame_end\":%.9f,"
            "\"had_drawable\":%s,\"window_visible\":%s,\"event_val\":%llu,"
            "\"torch_commit_cb_id\":%llu,\"sig_cb_id\":%llu,\"cmap_cb_id\":%llu,\"frame_cb_id\":%llu,"
            "\"core_view_ms\":%.6f,\"imported\":%d,\"width\":%d,\"height\":%d,"
            "\"updates\":%llu,\"creates\":%llu,\"path\":\"%s\"}%s\n",
            r.frame_idx, r.t_tensor_start, r.t_tensor_end,
            r.t_commit_start, r.t_commit_end,
            r.t_view_start, r.t_order_start, r.t_sig_encode,
            r.t_sig_commit, r.t_order_end, r.t_cmap_commit, r.t_view_end,
            r.t_frame_start, r.t_drawable_start, r.t_drawable_end,
            r.t_new_frame_end, r.t_render_start, r.t_frame_commit, r.t_frame_end,
            r.had_drawable ? "true" : "false", r.window_visible ? "true" : "false",
            (unsigned long long)r.event_val,
            (unsigned long long)r.torch_commit_cb_id, (unsigned long long)r.sig_cb_id,
            (unsigned long long)r.cmap_cb_id, (unsigned long long)r.frame_cb_id,
            r.core_view_ms, r.imported, r.width, r.height,
            (unsigned long long)r.updates, (unsigned long long)r.creates,
            json_escape(r.path).c_str(),
            (i + 1 < g_frames.size()) ? "," : "");
    }
    std::fprintf(f, " ],\n");

    static const char* kQNames[] = {"torch", "caliper", "other"};
    static const char* kRNames[] = {"torch", "sig", "cmap", "frame", "other"};
    std::fprintf(f, " \"cbs\": [\n");
    for (size_t i = 0; i < g_cbs.size(); ++i) {
        const CbRec& c = g_cbs[i];
        std::fprintf(
            f,
            "  {\"id\":%llu,\"queue\":\"%s\",\"role\":\"%s\",\"frame_idx\":%d,"
            "\"commit_tid\":%llu,\"from_frame_thread\":%s,\"in_mps_commit\":%s,"
            "\"cpu_commit_s\":%.9f,\"gpu_start_s\":%.9f,\"gpu_end_s\":%.9f,"
            "\"kernel_start_s\":%.9f,\"kernel_end_s\":%.9f,\"completed_cpu_s\":%.9f,"
            "\"signal_val\":%llu,\"wait_val\":%llu,\"has_present\":%s,"
            "\"present_call_s\":%.9f,\"presented_s\":%.9f,\"presented_handler_cpu_s\":%.9f,"
            "\"status\":%d,\"completed\":%s}%s\n",
            (unsigned long long)c.id, kQNames[c.queue_kind], kRNames[c.role], c.frame_idx,
            (unsigned long long)c.commit_tid,
            c.from_frame_thread ? "true" : "false",
            c.in_mps_commit ? "true" : "false",
            c.cpu_commit_s, c.gpu_start_s, c.gpu_end_s,
            c.kernel_start_s, c.kernel_end_s, c.completed_cpu_s,
            (unsigned long long)c.signal_val, (unsigned long long)c.wait_val,
            c.has_present ? "true" : "false",
            c.present_call_s, c.presented_s, c.presented_handler_cpu_s,
            c.status, c.completed ? "true" : "false",
            (i + 1 < g_cbs.size()) ? "," : "");
    }
    std::fprintf(f, " ]\n}\n");
    std::fclose(f);
    return 1;
}

void trace_shutdown(void) {
    @autoreleasepool {
        g_recording.store(false, std::memory_order_release);

        if (g_core) {
            // Capture the CALIPER_METAL_STATS line printed to stderr by MetalRenderer::stats_print().
            std::fflush(stderr);
            int saved_err = dup(STDERR_FILENO);
            int pipefd[2] = {-1, -1};
            bool piped = (saved_err >= 0 && pipe(pipefd) == 0);
            if (piped) {
                dup2(pipefd[1], STDERR_FILENO);
                close(pipefd[1]);
                fcntl(pipefd[0], F_SETFL, O_NONBLOCK);
            }
            caliper_core_shutdown(g_core);
            g_core = nullptr;
            std::fflush(stderr);
            if (piped) {
                dup2(saved_err, STDERR_FILENO);
                close(saved_err);
                char buf[4096];
                std::string captured;
                ssize_t n;
                while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
                    captured.append(buf, (size_t)n);
                }
                close(pipefd[0]);
                if (!captured.empty()) {
                    std::fwrite(captured.data(), 1, captured.size(), stderr);
                    // Extract the "[metal] stats:" line.
                    size_t pos = captured.find("[metal] stats:");
                    if (pos != std::string::npos) {
                        size_t eol = captured.find('\n', pos);
                        g_metal_stats_line = captured.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
                    }
                }
            }
        }

        if (g_window) {
            [g_window orderOut:nil];
            [g_window close];
            g_window = nil;
            pump_events();
        }
        if (g_activity) {
            [[NSProcessInfo processInfo] endActivity:g_activity];
            g_activity = nil;
        }
    }
}

}  // extern "C"
"""


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def stat_summary(values: list[float]) -> dict:
    if not values:
        return {"median": None, "p95": None, "min": None, "max": None, "n": 0}
    return {
        "median": round(statistics.median(values), 6),
        "p95": round(pct(values, 0.95), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "n": len(values),
    }


def machine_info() -> dict:
    def sysctl(name: str) -> str:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def git_commit(repo_root: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--short=9", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip()


def compile_helper(work_dir: Path, repo_root: Path, build_dir: Path) -> Path:
    src_path = work_dir / "metal_trace_helper.mm"
    dylib_path = work_dir / "libmetal_trace_helper.dylib"
    src_path.write_text(HELPER_MM_SRC)

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    embed_dylib = build_dir / "libcaliper_embed.dylib"
    if not embed_dylib.exists():
        raise FileNotFoundError(f"missing {embed_dylib}")

    cmd = [
        "clang++", "-std=c++17", "-fobjc-arc", "-O2", "-dynamiclib",
        "-I", str(repo_root / "include"),
        "-I", str(repo_root / "sdk" / "include"),
        str(src_path),
        "-o", str(dylib_path),
        "-L", str(build_dir), f"-Wl,-rpath,{build_dir}", "-lcaliper_embed",
        "-L", str(torch_lib), f"-Wl,-rpath,{torch_lib}", "-ltorch_cpu",
        "-framework", "Cocoa",
        "-framework", "CoreVideo",
        "-framework", "Metal",
        "-framework", "QuartzCore",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"helper compile failed:\n{res.stderr}\n{res.stdout}")
    return dylib_path


def parse_metal_stats_line(line: str) -> dict:
    out: dict = {"raw": line}
    m = re.search(r"copies (\d+) \((\d+) bytes\)", line)
    if m:
        out["copies"] = int(m.group(1))
        out["copy_bytes"] = int(m.group(2))
    m = re.search(r"(\d+) frames, ms p50 ([\d.]+) p99 ([\d.]+) max ([\d.]+)", line)
    if m:
        out["frames"] = int(m.group(1))
        out["frame_ms_p50"] = float(m.group(2))
        out["frame_ms_p99"] = float(m.group(3))
        out["frame_ms_max"] = float(m.group(4))
    m = re.search(r"update p50 ([\d.]+) p99 ([\d.]+) max ([\d.]+) \((\d+)\)", line)
    if m:
        out["gpu_update_ms_p50"] = float(m.group(1))
        out["gpu_update_ms_p99"] = float(m.group(2))
        out["gpu_update_ms_max"] = float(m.group(3))
        out["gpu_update_n"] = int(m.group(4))
    m = re.search(r"frame p50 ([\d.]+) p99 ([\d.]+) max ([\d.]+) \((\d+)\)", line)
    if m:
        out["gpu_frame_ms_p50"] = float(m.group(1))
        out["gpu_frame_ms_p99"] = float(m.group(2))
        out["gpu_frame_ms_max"] = float(m.group(3))
        out["gpu_frame_n"] = int(m.group(4))
    m = re.search(r"updates ([^;]+);", line)
    if m:
        out["updates"] = m.group(1).strip()
    return out


def sleep_until(target_s: float) -> None:
    while True:
        rem = target_s - time.perf_counter_ns() * 1e-9
        if rem <= 0.0:
            return
        if rem > 0.002:
            time.sleep(rem - 0.0015)
        elif rem > 0.0002:
            time.sleep(0.0001)


def select_representative_window(
    frames: list[dict],
    cbs: list[dict],
    steps: list[dict],
    nominal_refresh_ms: float,
    display_asleep: bool = False,
    window_ms: float = WINDOW_MS,
) -> dict:
    """Pick one clean 20.0 ms window where all 5 lanes and causal arrows are real and verified."""
    cb_by_id = {c["id"]: c for c in cbs}
    caliper_cbs = sorted(
        [c for c in cbs if c["queue"] == "caliper" and c["gpu_start_s"] > 0 and c["gpu_end_s"] > 0],
        key=lambda c: c["gpu_start_s"],
    )
    torch_cbs = sorted(
        [c for c in cbs if c["queue"] == "torch" and c["gpu_start_s"] > 0 and c["gpu_end_s"] > 0],
        key=lambda c: c["gpu_start_s"],
    )
    presented_frames = sorted(
        [
            (f["frame_idx"], cb_by_id[f["frame_cb_id"]]["presented_s"])
            for f in frames
            if f["frame_cb_id"] in cb_by_id and cb_by_id[f["frame_cb_id"]].get("presented_s", 0.0) > 0.0
        ],
        key=lambda x: x[1],
    )

    best_score = -1e18
    best_payload: dict | None = None

    for idx_in_list, fr in enumerate(frames):
        # Skip edges so prior/next frame and training steps exist cleanly around this frame.
        if idx_in_list < 2 or idx_in_list >= len(frames) - 2:
            continue
        sig_cb = cb_by_id.get(fr["sig_cb_id"])
        cmap_cb = cb_by_id.get(fr["cmap_cb_id"])
        frame_cb = cb_by_id.get(fr["frame_cb_id"])
        torch_commit_cb = cb_by_id.get(fr["torch_commit_cb_id"])
        if not (sig_cb and cmap_cb and frame_cb):
            continue
        if not (cmap_cb["gpu_start_s"] > 0 and cmap_cb["gpu_end_s"] > cmap_cb["gpu_start_s"]):
            continue
        if not (frame_cb["gpu_start_s"] > 0 and frame_cb["gpu_end_s"] > frame_cb["gpu_start_s"]):
            continue
        if frame_cb["gpu_start_s"] < cmap_cb["gpu_end_s"] - 1e-6:
            continue

        # Determine effective signal completion time on Torch's queue.
        sig_has_gpu = sig_cb["gpu_start_s"] > 0.0 and sig_cb["gpu_end_s"] >= sig_cb["gpu_start_s"]
        if torch_commit_cb is None or not (torch_commit_cb["gpu_end_s"] > 0.0):
            prior_t = [
                c for c in torch_cbs
                if c["role"] == "torch" and c["cpu_commit_s"] <= sig_cb["cpu_commit_s"] + 1e-6
            ]
            if not prior_t:
                continue
            torch_commit_cb = prior_t[-1]

        sig_gpu_start_s = sig_cb["gpu_start_s"] if sig_has_gpu else torch_commit_cb["gpu_end_s"]
        sig_gpu_end_s = sig_cb["gpu_end_s"] if sig_has_gpu else min(cmap_cb["gpu_start_s"], sig_cb["completed_cpu_s"])
        if sig_gpu_end_s < sig_gpu_start_s:
            sig_gpu_end_s = sig_gpu_start_s

        # Verify GPU event ordering: cmap_f32 starts at or after signal completion.
        if cmap_cb["gpu_start_s"] < sig_gpu_end_s - 5e-6:
            continue
        if sig_gpu_start_s < fr["t_order_start"]:
            continue

        # Check if this frame cleanly split a training step mid-flight:
        # torch_commit_cb (before sig) AND a follow-up Torch kernel CB (after sig) in the same step!
        tc_dur_ms = (torch_commit_cb["gpu_end_s"] - torch_commit_cb["gpu_start_s"]) * 1000.0
        after_cbs = [
            c for c in torch_cbs
            if c["role"] == "torch"
            and c["cpu_commit_s"] > sig_cb["cpu_commit_s"]
            and c["cpu_commit_s"] <= sig_cb["cpu_commit_s"] + 0.0015
            and c["gpu_start_s"] >= sig_gpu_end_s - 5e-6
            and (c["gpu_end_s"] - c["gpu_start_s"]) * 1000.0 >= 0.10
        ]
        mid_step_split = bool(torch_commit_cb["in_mps_commit"] and tc_dur_ms >= 0.10 and after_cbs)

        # Previous Caliper GPU end before cmap_cb (to define the real `waits for v` interval).
        prev_cal = [c for c in caliper_cbs if c["id"] != cmap_cb["id"] and c["gpu_end_s"] <= cmap_cb["gpu_start_s"]]
        prev_cal_end = prev_cal[-1]["gpu_end_s"] if prev_cal else 0.0
        wait_start_s = max(cmap_cb["cpu_commit_s"], prev_cal_end)
        wait_end_s = cmap_cb["gpu_start_s"]
        wait_ms = (wait_end_s - wait_start_s) * 1000.0

        # Check presentedTime for this frame.
        presented_s = frame_cb.get("presented_s", 0.0)
        has_present_time = presented_s > frame_cb["gpu_end_s"]

        # Choose window start t0 so frame handoff sits comfortably around ~2.8 ms into the 20 ms window,
        # and the presented VSYNC (when measured) sits inside [0, 20] ms.
        t0 = fr["t_tensor_start"] - 0.0028
        if has_present_time:
            pres_rel_ms = (presented_s - t0) * 1000.0
            if pres_rel_ms > 18.2:
                t0 = presented_s - 0.0170
            elif pres_rel_ms < 5.0:
                t0 = fr["t_tensor_start"] - 0.0020
        t1 = t0 + window_ms * 1e-3

        # Ensure the entire Frame Thread burst for `fr` is inside (t0 + 0.4ms, t1 - 2.0ms).
        if fr["t_tensor_start"] < t0 + 0.0004 or fr["t_frame_end"] > t1 - 0.002:
            continue

        # Find the training step whose `waits: loss` unblocks AFTER the handoff (preferring the focus step
        # that overlaps this frame's handoff!), with a causal Torch GPU CB ending <= t_loss_end.
        win_steps = [
            s for s in steps
            if s["t_loss_end"] > t0 and s["t_fwd_start"] < t1
        ]
        arrow7_pair = None
        arrow7_on_focus_step = False
        for pass_focus in (True, False):
            for s in win_steps:
                if not (t0 + 0.001 <= s["t_loss_end"] <= t1 - 0.0005):
                    continue
                if (s["t_loss_end"] - s["t_loss_start"]) * 1000.0 < 0.05:
                    continue
                if pass_focus and s["t_loss_end"] < sig_gpu_end_s:
                    continue
                step_cbs = [
                    c for c in torch_cbs
                    if c["role"] == "torch"
                    and c["gpu_start_s"] >= s["t_fwd_start"] - 0.002
                    and c["gpu_end_s"] <= s["t_loss_end"]
                    and c["gpu_end_s"] >= s["t_loss_start"] - 0.002
                    and c["gpu_end_s"] >= t0
                ]
                if step_cbs:
                    # Prefer the main kernel CB if it finishes close to loss unblock, else the last CB of the step.
                    kernel_cbs = [c for c in step_cbs if (c["gpu_end_s"] - c["gpu_start_s"]) * 1000.0 >= 0.05]
                    last_step_cb = max(kernel_cbs or step_cbs, key=lambda c: c["gpu_end_s"])
                    gap_ms = (s["t_loss_end"] - last_step_cb["gpu_end_s"]) * 1000.0
                    if 0.0 <= gap_ms <= 2.5:
                        arrow7_pair = (last_step_cb, s)
                        arrow7_on_focus_step = pass_focus
                        break
            if arrow7_pair is not None:
                break

        if arrow7_pair is None:
            continue

        # Verify Arrow 1: frame commit -> torch_commit_cb.
        a1_from_s = fr["t_commit_start"] + 0.5 * (fr["t_commit_end"] - fr["t_commit_start"])
        if torch_commit_cb["in_mps_commit"] and torch_commit_cb["cpu_commit_s"] >= fr["t_commit_start"]:
            a1_from_s = torch_commit_cb["cpu_commit_s"]
        a1_to_s = max(a1_from_s, torch_commit_cb["gpu_start_s"])
        if not (torch_commit_cb["gpu_start_s"] <= a1_to_s <= torch_commit_cb["gpu_end_s"]):
            if torch_commit_cb["gpu_start_s"] <= a1_from_s <= torch_commit_cb["gpu_end_s"]:
                a1_to_s = a1_from_s
            else:
                continue

        # Verify Arrow 2: frame order (encodeSignalEvent) -> sig on Torch's queue.
        a2_from_s = fr["t_sig_encode"] if fr["t_sig_encode"] > 0 else fr["t_order_start"]
        a2_to_s = sig_gpu_start_s
        if a2_to_s < a2_from_s:
            continue

        # Verify Arrow 3: frame encode ([cb commit]) -> Caliper's queue (wait_start_s / cmap_cb).
        a3_from_s = fr["t_cmap_commit"] if fr["t_cmap_commit"] > 0 else fr["t_view_end"]
        a3_to_s = wait_start_s if wait_ms > 0.0 else cmap_cb["gpu_start_s"]
        if a3_to_s < a3_from_s - 1e-6:
            continue
        a3_to_s = max(a3_from_s, a3_to_s)

        # Verify Arrow 4: sig GPUEndTime -> cmap GPUStartTime.
        a4_from_s = sig_gpu_end_s
        a4_to_s = cmap_cb["gpu_start_s"]
        if a4_to_s < a4_from_s - 5e-6:
            continue
        a4_to_s = max(a4_from_s, a4_to_s)

        # Verify Arrow 5: frame render ([canvas_cmd_ commit]) -> ImGui draw GPUStartTime.
        a5_from_s = fr["t_frame_commit"] if fr["t_frame_commit"] > 0 else fr["t_frame_end"]
        a5_to_s = frame_cb["gpu_start_s"]
        if a5_to_s < a5_from_s - 5e-6:
            continue
        a5_to_s = max(a5_from_s, a5_to_s)

        # Verify Arrow 6: ImGui draw GPUEndTime -> DISPLAY VSYNC (presented_s).
        a6_from_s = frame_cb["gpu_end_s"]
        a6_to_s = presented_s if has_present_time else None
        if a6_to_s is not None and (a6_to_s < a6_from_s or a6_to_s > t1 - 0.0005):
            has_present_in_win = False
        else:
            has_present_in_win = has_present_time

        # Score candidate window:
        # Strongly prefer:
        #   - real presented_s inside window (+1000)
        #   - real mid-step split: torch kernels before sig AND after sig (+600)
        #   - real in_mps_commit Torch CB (+500)
        #   - arrow 7 on the focus step overlapping this handoff (+400)
        #   - real sig GPU timestamps (+300)
        #   - clean non-trivial GPU wait `waits for v` between 0.15 ms and 4.5 ms (+400)
        #   - next frame's start also visible inside the 20 ms window (+80)
        score = 0.0
        if has_present_in_win:
            score += 1000.0
        if mid_step_split:
            score += 600.0
        if torch_commit_cb["in_mps_commit"]:
            score += 500.0
        if arrow7_on_focus_step:
            score += 400.0
        if sig_has_gpu:
            score += 300.0
        if 0.15 <= wait_ms <= 4.5:
            score += 400.0 + min(wait_ms, 2.0) * 50.0
        elif wait_ms > 0.02:
            score += 150.0 + wait_ms * 20.0
        handoff_rel = (fr["t_tensor_start"] - t0) * 1000.0
        score -= abs(handoff_rel - 2.8) * 20.0
        if has_present_in_win:
            pres_rel = (presented_s - t0) * 1000.0
            score -= abs(pres_rel - 15.0) * 5.0
        next_fr = frames[idx_in_list + 1]
        if t0 < next_fr["t_tensor_start"] < t1 - 0.0005:
            score += 80.0

        if score > best_score:
            best_score = score
            best_payload = {
                "t0": t0,
                "t1": t1,
                "focus_frame": fr,
                "torch_commit_cb": torch_commit_cb,
                "sig_cb": sig_cb,
                "sig_has_gpu": sig_has_gpu,
                "sig_gpu_start_s": sig_gpu_start_s,
                "sig_gpu_end_s": sig_gpu_end_s,
                "cmap_cb": cmap_cb,
                "frame_cb": frame_cb,
                "wait_start_s": wait_start_s,
                "wait_end_s": wait_end_s,
                "wait_ms": wait_ms,
                "mid_step_split": mid_step_split,
                "has_present_in_win": has_present_in_win,
                "presented_s": presented_s if has_present_in_win else None,
                "arrow7_pair": arrow7_pair,
                "a1": (a1_from_s, a1_to_s),
                "a2": (a2_from_s, a2_to_s),
                "a3": (a3_from_s, a3_to_s),
                "a4": (a4_from_s, a4_to_s),
                "a5": (a5_from_s, a5_to_s),
                "a6": (a6_from_s, a6_to_s) if has_present_in_win else None,
                "score": score,
            }

    if best_payload is None:
        raise RuntimeError("Could not find a representative 20 ms window with all 5 lanes active")

    t0 = best_payload["t0"]
    t1 = best_payload["t1"]
    fr_focus = best_payload["focus_frame"]

    def rel(ts: float) -> float:
        return round((ts - t0) * 1000.0, 4)

    def clip_rel(a_s: float, b_s: float, allow_point: bool = False) -> tuple[float, float] | None:
        if allow_point and abs(b_s - a_s) < 1e-9:
            if a_s < t0 or a_s > t1:
                return None
            r = round((a_s - t0) * 1000.0, 4)
            return (r, r)
        a = max(a_s, t0)
        b = min(b_s, t1)
        if b < a or (not allow_point and b <= a):
            return None
        return (round((a - t0) * 1000.0, 4), round((b - t0) * 1000.0, 4))

    segs: list[dict] = []

    def add_seg(lane: int, a_s: float, b_s: float, kind: str, short: str, label: str,
                ref_key: str, event_val: int | None = None, extra: dict | None = None,
                allow_point: bool = False) -> None:
        cl = clip_rel(a_s, b_s, allow_point=allow_point)
        if cl is None:
            return
        item: dict = {
            "lane": lane,
            "start_ms": cl[0],
            "end_ms": cl[1],
            "kind": kind,
            "short": short,
            "label": label,
            "ref_key": ref_key,
        }
        if event_val is not None:
            item["event_val"] = int(event_val)
        if extra:
            item.update(extra)
        segs.append(item)

    # ---- Lane 0: TRAINING THREAD ----
    for s in steps:
        if s["t_loss_end"] <= t0 or s["t_fwd_start"] >= t1:
            continue
        step_n = s["step"]
        add_seg(0, s["t_fwd_start"], s["t_fwd_end"], "torch", "forward",
                f"step {step_n} forward: torch queues the kernels", "train_forward",
                extra={"step": step_n})
        add_seg(0, s["t_bwd_start"], s["t_bwd_end"], "torch", "backward",
                f"step {step_n} backward: torch queues the kernels", "train_backward",
                extra={"step": step_n})
        add_seg(0, s["t_opt_start"], s["t_opt_end"], "torch", "step",
                f"step {step_n} optimizer step: Adadelta updates weights", "train_step",
                extra={"step": step_n})
        add_seg(0, s["t_loss_start"], s["t_loss_end"], "wait", "waits: loss",
                f"step {step_n} blocks until GPU finishes: loss.item() = {s['loss']:.4f}",
                "train_wait_loss", extra={"step": step_n})

    # ---- Lane 1: FRAME THREAD ----
    for fr in frames:
        if fr["t_frame_end"] <= t0 or fr["t_tensor_start"] >= t1:
            continue
        ev = fr["event_val"] if fr["event_val"] > 0 else None
        add_seg(1, fr["t_tensor_start"], fr["t_tensor_end"], "caliper", "tensor",
                "DLPack export: MPS storage MTLBuffer into CaliperTensor", "handoff_tensor",
                extra={"frame": fr["frame_idx"]})
        add_seg(1, fr["t_commit_start"], fr["t_commit_end"], "caliper", "commit",
                "mps_commit_and_get_queue: commit torch's pending kernels and take its queue",
                "handoff_commit", extra={"frame": fr["frame_idx"]})
        t_order_s = fr["t_order_start"] if fr["t_order_start"] > fr["t_view_start"] else fr["t_view_start"]
        t_order_e = fr["t_order_end"] if fr["t_order_end"] > t_order_s else t_order_s
        add_seg(1, fr["t_view_start"], t_order_s, "caliper", "cast",
                "caliper_core_view_tensor: cached MTLBuffer import lookup and LUT setup",
                "view_import", extra={"frame": fr["frame_idx"]})
        add_seg(1, t_order_s, t_order_e, "caliper", "order",
                f"order_after_producer: signal v={ev} on torch's queue, wait v={ev} on Caliper's queue",
                "view_order", event_val=ev, extra={"frame": fr["frame_idx"]})
        add_seg(1, t_order_e, fr["t_view_end"], "caliper", "encode",
                "colormap_compute_from: encode cmap_f32 and commit without CPU wait",
                "view_encode", event_val=ev, extra={"frame": fr["frame_idx"]})
        t_nf_end = fr["t_new_frame_end"] if fr["t_new_frame_end"] > fr["t_frame_start"] else fr["t_drawable_end"]
        t_ren_start = fr["t_render_start"] if fr["t_render_start"] > t_nf_end else t_nf_end
        add_seg(1, fr["t_frame_start"], t_nf_end, "caliper", "new_frame",
                "canvas_new_frame: nextDrawable and frame command buffer",
                "frame_new_frame", extra={"frame": fr["frame_idx"]})
        add_seg(1, t_nf_end, t_ren_start, "caliper", "view UI",
                "views_draw: ImGui::Image places fc1.weight texture",
                "frame_view_ui", extra={"frame": fr["frame_idx"]})
        add_seg(1, t_ren_start, fr["t_frame_end"], "caliper", "render",
                "canvas_render: ImGui_ImplMetal_RenderDrawData, presentDrawable, commit",
                "frame_render", extra={"frame": fr["frame_idx"]})

    # ---- Lane 2: TORCH'S QUEUE ----
    for c in cbs:
        if c["queue"] != "torch":
            continue
        if c["role"] == "sig":
            ev = c["signal_val"] if c["signal_val"] > 0 else None
            if c["id"] == best_payload["sig_cb"]["id"]:
                gs, ge = best_payload["sig_gpu_start_s"], best_payload["sig_gpu_end_s"]
                sig_measured = best_payload["sig_has_gpu"]
            else:
                if c["gpu_start_s"] > 0 and c["gpu_end_s"] >= c["gpu_start_s"]:
                    gs, ge, sig_measured = c["gpu_start_s"], c["gpu_end_s"], True
                else:
                    continue
            if ge < t0 or gs > t1:
                continue
            add_seg(2, gs, ge, "caliper", "",
                    f"signal v={ev}: fires on torch's queue once prior committed kernels finish",
                    "gpu_signal", event_val=ev,
                    extra={"cb_id": c["id"], "subkind": "signal", "gpu_timestamps_direct": sig_measured},
                    allow_point=True)
        else:
            if not (c["gpu_start_s"] > 0 and c["gpu_end_s"] >= c["gpu_start_s"]):
                continue
            if c["gpu_end_s"] <= t0 or c["gpu_start_s"] >= t1:
                continue
            dur_ms = (c["gpu_end_s"] - c["gpu_start_s"]) * 1000.0
            if dur_ms >= 0.02:
                subkind, short = "kernels", "torch's kernels"
                lbl = "torch's MPS kernels executing on torch's MTLCommandQueue"
            elif dur_ms >= 0.001:
                subkind, short = "transfer", ""
                lbl = "torch MPS buffer copy (batch upload or loss readback)"
            else:
                subkind, short = "event", ""
                lbl = "torch.mps.Event timing marker on torch's MTLCommandQueue"
            add_seg(2, c["gpu_start_s"], c["gpu_end_s"], "torch", short, lbl, "gpu_torch",
                    extra={"cb_id": c["id"], "subkind": subkind, "in_mps_commit": c["in_mps_commit"]},
                    allow_point=(dur_ms == 0.0))

    # ---- Lane 3: CALIPER'S QUEUE ----
    prev_cal_end_s = 0.0
    for c in caliper_cbs:
        if c["gpu_end_s"] <= t0:
            prev_cal_end_s = max(prev_cal_end_s, c["gpu_end_s"])
            continue
        if c["gpu_start_s"] >= t1 and c["cpu_commit_s"] >= t1:
            break
        if c["role"] == "cmap":
            ev = c["wait_val"] if c["wait_val"] > 0 else None
            ws = max(c["cpu_commit_s"], prev_cal_end_s)
            we = c["gpu_start_s"]
            if we > ws + 5e-6:
                add_seg(3, ws, we, "wait", f"waits for {ev}" if ev else "waits for v",
                        f"colormap command buffer waits on GPU for MTLSharedEvent v={ev}",
                        "gpu_wait_event", event_val=ev, extra={"cb_id": c["id"]})
            add_seg(3, c["gpu_start_s"], c["gpu_end_s"], "caliper", "cmap_f32",
                    "cmap_f32 compute pass reads MTLBuffer in place and writes RGBA8 MTLTexture",
                    "gpu_cmap", event_val=ev, extra={"cb_id": c["id"]})
        elif c["role"] == "frame":
            add_seg(3, c["gpu_start_s"], c["gpu_end_s"], "caliper", "ImGui draw",
                    "ImGui render pass samples MTLTexture into CAMetalDrawable",
                    "gpu_imgui_draw", extra={"cb_id": c["id"]})
        prev_cal_end_s = max(prev_cal_end_s, c["gpu_end_s"])

    # ---- Lane 4: DISPLAY (scan-out & VSYNC) ----
    vsyncs_in_win: list[float] = []
    win_presents = [pt for _, pt in presented_frames if t0 < pt < t1]
    focus_pres = best_payload["presented_s"]
    present_status = "measured" if focus_pres is not None else ("display_asleep" if display_asleep else "presented_time_zero")
    if focus_pres is not None:
        vsyncs_in_win = [round((pt - t0) * 1000.0, 4) for pt in win_presents]
        add_seg(4, t0, focus_pres, "screen", "previous frame",
                "previous frame scanning out on display", "display_prev")
        add_seg(4, focus_pres, t1, "screen", "this frame",
                f"frame {fr_focus['frame_idx']} on screen from measured MTLDrawable.presentedTime",
                "display_present", extra={"frame": fr_focus["frame_idx"]})
    else:
        reason = (
            f"display asleep during capture (CGDisplayIsAsleep=1; nominal {nominal_refresh_ms:.2f} ms refresh, "
            "MTLDrawable.presentedTime=0)"
            if display_asleep
            else "MTLDrawable.presentedTime returned 0 (no VSYNC timestamp reported)"
        )
        add_seg(4, t0, t1, "screen", "display asleep (unmeasured)" if display_asleep else "display (unmeasured)",
                reason, "display_prev")

    # ---- Causal Arrows (every numeric arrow verified from_ms <= to_ms) ----
    a1_f, a1_t = best_payload["a1"]
    a2_f, a2_t = best_payload["a2"]
    a3_f, a3_t = best_payload["a3"]
    a4_f, a4_t = best_payload["a4"]
    a5_f, a5_t = best_payload["a5"]
    last_step_cb, step_unblock = best_payload["arrow7_pair"]

    ev_focus = fr_focus["event_val"]
    arrows: list[dict] = [
        {
            "from_lane": 1, "from_ms": rel(a1_f),
            "to_lane": 2, "to_ms": rel(a1_t),
            "label": "", "kind": "commit_torch",
            "note": "mps_commit_and_get_queue commits pending torch kernels",
        },
        {
            "from_lane": 1, "from_ms": rel(a2_f),
            "to_lane": 2, "to_ms": rel(a2_t),
            "label": "", "kind": "encode_signal",
            "note": f"order_after_producer commits signal v={ev_focus} on torch's queue",
        },
        {
            "from_lane": 1, "from_ms": rel(a3_f),
            "to_lane": 3, "to_ms": rel(a3_t),
            "label": "", "kind": "commit_cmap",
            "note": f"colormap_compute_from commits cmap_f32 waiting on v={ev_focus}",
        },
        {
            "from_lane": 2, "from_ms": rel(a4_f),
            "to_lane": 3, "to_ms": rel(a4_t),
            "label": "", "kind": "event_signal",
            "note": f"MTLSharedEvent v={ev_focus} signals cmap_f32 to begin on GPU",
        },
        {
            "from_lane": 1, "from_ms": rel(a5_f),
            "to_lane": 3, "to_ms": rel(a5_t),
            "label": "", "kind": "commit_frame",
            "note": "canvas_render commits ImGui draw command buffer",
        },
    ]
    present_arrow_unmeasured = None
    if best_payload["a6"] is not None:
        a6_f, a6_t = best_payload["a6"]
        arrows.append({
            "from_lane": 3, "from_ms": rel(a6_f),
            "to_lane": 4, "to_ms": rel(a6_t),
            "label": "present", "kind": "present_vsync",
            "note": "presentDrawable swaps frame at measured MTLDrawable.presentedTime",
        })
    else:
        present_arrow_unmeasured = {
            "from_lane": 3,
            "from_ms": rel(best_payload["frame_cb"]["gpu_end_s"]),
            "to_lane": 4,
            "to_ms": None,
            "label": "present",
            "kind": "present_vsync",
            "status": present_status,
            "nominal_refresh_ms": round(nominal_refresh_ms, 4),
            "note": (
                "presentDrawable encoded and addPresentedHandler fired, but physical display was asleep "
                "(CGDisplayIsAsleep=1) so MTLDrawable.presentedTime=0.0; VSYNC time is intentionally omitted"
                if display_asleep
                else "MTLDrawable.presentedTime=0.0; VSYNC time is intentionally omitted"
            ),
        }
    arrows.append({
        "from_lane": 2, "from_ms": rel(last_step_cb["gpu_end_s"]),
        "to_lane": 0, "to_ms": rel(step_unblock["t_loss_end"]),
        "label": "", "kind": "loss_readback_unblock",
        "note": f"step {step_unblock['step']} GPU kernels finish, unblocking loss.item() on CPU",
    })

    # Strict causality assertion.
    for ar in arrows:
        if ar["to_ms"] < ar["from_ms"] - 1e-4:
            raise AssertionError(f"Non-causal arrow: {ar}")

    # Zoom band bracketing the focus frame's tight CPU burst (`tensor` .. `render`).
    band_a = max(0.0, round(rel(fr_focus["t_tensor_start"]) - 0.05, 3))
    band_b = min(window_ms, round(rel(fr_focus["t_frame_end"]) + 0.05, 3))
    band_width = max(band_b - band_a, 0.25)
    zoom_factor = max(4, min(16, int(round(3.2 / band_width))))

    segs.sort(key=lambda s: (s["lane"], s["start_ms"], s["end_ms"]))

    return {
        "duration_ms": window_ms,
        "t0_mach_s": round(t0, 9),
        "focus_frame": fr_focus["frame_idx"],
        "focus_event_val": ev_focus,
        "focus_wait_ms": round(best_payload["wait_ms"], 4),
        "mid_step_split": best_payload["mid_step_split"],
        "sig_gpu_timestamps_direct": best_payload["sig_has_gpu"],
        "presented_time_measured": best_payload["has_present_in_win"],
        "present_status": present_status,
        "vsync_ms": rel(focus_pres) if focus_pres is not None else None,
        "vsyncs_in_window_ms": vsyncs_in_win,
        "present_arrow_unmeasured": present_arrow_unmeasured,
        "zoom_band": {"start_ms": band_a, "end_ms": band_b, "factor": zoom_factor},
        "lanes": [
            {"id": 0, "name": "TRAINING THREAD", "subtitle": "CPU · Python, torch on MPS"},
            {"id": 1, "name": "FRAME THREAD", "subtitle": "CPU · Caliper host"},
            {"id": 2, "name": "TORCH'S QUEUE", "subtitle": "GPU · MTLCommandQueue"},
            {"id": 3, "name": "CALIPER'S QUEUE", "subtitle": "GPU · MTLCommandQueue"},
            {"id": 4, "name": "DISPLAY", "subtitle": "scan-out"},
        ],
        "segs": segs,
        "arrows": arrows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=mnist.DEFAULT_DATA_DIR, help="MNIST cache folder")
    ap.add_argument("--build-dir", type=Path, default=None, help="CMake build folder holding libcaliper_embed.dylib")
    ap.add_argument("--work", type=Path, default=None, help="Working directory for compiled helper and raw dump")
    ap.add_argument("--warmup", type=int, default=40, help="Warmup frames before recording")
    ap.add_argument("--frames", type=int, default=180, help="Recorded frames at 60 Hz")
    ap.add_argument("--fps", type=float, default=60.0, help="Frame thread cadence in Hz")
    ap.add_argument("--width-pt", type=int, default=320, help="Borderless window width in points")
    ap.add_argument("--height-pt", type=int, default=200, help="Borderless window height in points")
    ap.add_argument("--alpha", type=float, default=0.05, help="Borderless window alpha (>0 for compositing)")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("trace.json"))
    args = ap.parse_args()

    if os.environ.get("CALIPER_METAL_STATS") is None:
        print("set CALIPER_METAL_STATS=1 so MetalRenderer records stats and copy counts", file=sys.stderr)
        return 2
    if not torch.backends.mps.is_available():
        print("this trace needs an Apple Silicon MPS device", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parents[4]
    build_dir = args.build_dir or (repo_root / "cmake-build-notorch")

    tmp_ctx = None
    if args.work is not None:
        work_dir = args.work
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="caliper-zerocopy-")
        work_dir = Path(tmp_ctx.name)

    try:
        # 1. Compile and load ObjC++ Metal tracer helper.
        dylib_path = compile_helper(work_dir, repo_root, build_dir)
        lib = ctypes.CDLL(str(dylib_path))
        lib.trace_now_s.restype = ctypes.c_double
        lib.trace_sp_begin.argtypes = [ctypes.c_int]
        lib.trace_sp_end.argtypes = [ctypes.c_int]
        lib.trace_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_double]
        lib.trace_init.restype = ctypes.c_int
        lib.trace_set_recording.argtypes = [ctypes.c_int]
        lib.trace_frame_step.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_double,
        ]
        lib.trace_frame_step.restype = ctypes.c_int
        lib.trace_drain_gpu.argtypes = []
        lib.trace_write_raw_json.argtypes = [ctypes.c_char_p]
        lib.trace_write_raw_json.restype = ctypes.c_int
        lib.trace_shutdown.argtypes = []

        # Verify zero clock offset between Python perf_counter_ns() and ObjC CACurrentMediaTime().
        py_a = time.perf_counter_ns() * 1e-9
        objc_t = lib.trace_now_s()
        py_b = time.perf_counter_ns() * 1e-9
        clock_offset_us = (objc_t - 0.5 * (py_a + py_b)) * 1e6
        if abs(clock_offset_us) > 500.0:
            raise RuntimeError(f"Clock mismatch between perf_counter_ns and CACurrentMediaTime: {clock_offset_us:.1f} us")

        # PyCapsule_GetPointer for zero-copy DLPack extraction.
        pycapsule_get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
        pycapsule_get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
        pycapsule_get_ptr.restype = ctypes.c_void_p

        # 2. Initialize MNIST model & preload batches so DataLoader never stalls training mid-window.
        torch.manual_seed(1)
        dev = torch.device("mps")
        train_loader, _, _ = mnist.load_mnist(args.data_dir, batch_size=64, test_batch_size=1000)
        cached_batches = list(itertools.islice(train_loader, 512))
        model = mnist.Net().to(dev)
        opt = torch.optim.Adadelta(model.parameters(), lr=1.0)
        w = model.fc1.weight
        # Touch MPS once so PyTorch creates MPSStream + MTLCommandQueue before trace_init().
        lo, hi = (float(x) for x in torch.aminmax(w.detach()))
        torch.mps.synchronize()

        core_data_dir = work_dir / "caliper-data"
        core_data_dir.mkdir(parents=True, exist_ok=True)
        if not lib.trace_init(str(core_data_dir).encode(), args.width_pt, args.height_pt, args.alpha):
            return 1

        cmap = int(caliper.CMAPS["greys"])
        load_start = os.getloadavg()

        # 3. Start concurrent Training Thread (Lane 0).
        stop_train = threading.Event()
        train_ready = threading.Event()
        train_record = threading.Event()
        train_steps: list[dict] = []
        train_err: list[BaseException] = []

        def train_worker() -> None:
            try:
                ev_start = torch.mps.Event(enable_timing=True)
                ev_stop = torch.mps.Event(enable_timing=True)
                step_num = 0
                batch_cycle = itertools.cycle(cached_batches)
                for data_cpu, target_cpu in batch_cycle:
                    if stop_train.is_set():
                        break
                    step_num += 1
                    data = data_cpu.to(dev, non_blocking=False)
                    target = target_cpu.to(dev, non_blocking=False)

                    rec_this = train_record.is_set()
                    t_fwd_start = time.perf_counter_ns() * 1e-9
                    ev_start.record()
                    lib.trace_sp_begin(0)
                    output = model(data)
                    loss = F.nll_loss(output, target)
                    lib.trace_sp_end(0)
                    t_fwd_end = time.perf_counter_ns() * 1e-9

                    t_bwd_start = t_fwd_end
                    lib.trace_sp_begin(1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    lib.trace_sp_end(1)
                    t_bwd_end = time.perf_counter_ns() * 1e-9

                    t_opt_start = t_bwd_end
                    lib.trace_sp_begin(2)
                    opt.step()
                    lib.trace_sp_end(2)
                    ev_stop.record()
                    t_opt_end = time.perf_counter_ns() * 1e-9

                    t_loss_start = t_opt_end
                    lib.trace_sp_begin(3)
                    loss_val = float(loss.item())
                    lib.trace_sp_end(3)
                    t_loss_end = time.perf_counter_ns() * 1e-9
                    step_gpu_ms = float(ev_start.elapsed_time(ev_stop))

                    if step_num == 5:
                        train_ready.set()
                    if rec_this:
                        train_steps.append({
                            "step": step_num,
                            "t_fwd_start": t_fwd_start,
                            "t_fwd_end": t_fwd_end,
                            "t_bwd_start": t_bwd_start,
                            "t_bwd_end": t_bwd_end,
                            "t_opt_start": t_opt_start,
                            "t_opt_end": t_opt_end,
                            "t_loss_start": t_loss_start,
                            "t_loss_end": t_loss_end,
                            "step_gpu_ms": step_gpu_ms,
                            "loss": loss_val,
                        })
            except BaseException as exc:
                train_err.append(exc)
                train_ready.set()

        th = threading.Thread(target=train_worker, name="mnist.train", daemon=True)
        th.start()
        train_ready.wait(timeout=30.0)
        if train_err:
            raise train_err[0]

        # 4. Run Frame Thread (main thread, 60 Hz) concurrently with Training Thread.
        period_s = 1.0 / args.fps
        total_frames = args.warmup + args.frames
        view_b = VIEW.encode()
        next_tick = time.perf_counter_ns() * 1e-9

        try:
            for i in range(total_frames):
                if train_err:
                    raise train_err[0]
                is_warmup = i < args.warmup
                if i == args.warmup:
                    train_record.set()
                    lib.trace_set_recording(1)

                t_tensor_start = time.perf_counter_ns() * 1e-9
                cap = w.detach().__dlpack__()
                dl_ptr = pycapsule_get_ptr(cap, b"dltensor")
                ok = lib.trace_frame_step(
                    i - args.warmup, 1 if is_warmup else 0,
                    view_b, dl_ptr, cmap, lo, hi, t_tensor_start,
                )
                del cap
                if not ok:
                    raise RuntimeError(f"trace_frame_step failed at frame {i}")

                next_tick += period_s
                now_s = time.perf_counter_ns() * 1e-9
                if next_tick < now_s - period_s:
                    next_tick = now_s
                sleep_until(next_tick)
        finally:
            stop_train.set()
            th.join(timeout=10.0)
            lib.trace_set_recording(0)
            lib.trace_drain_gpu()
            lib.trace_shutdown()

        if train_err:
            raise train_err[0]

        load_end = os.getloadavg()

        raw_path_final = work_dir / "raw_trace.json"
        lib.trace_write_raw_json(str(raw_path_final).encode())
        raw = json.loads(raw_path_final.read_text())

        meta = raw["meta"]
        frames = raw["frames"]
        cbs = raw["cbs"]
        cb_by_id = {c["id"]: c for c in cbs}
        metal_stats = parse_metal_stats_line(meta.get("metal_stats_line", ""))

        # Compute per-frame summary metrics across all recorded frames.
        per_frame_rows: list[dict] = []
        vsync_intervals_ms: list[float] = []
        last_pres_s: float | None = None

        for fr in frames:
            cmap_cb = cb_by_id.get(fr["cmap_cb_id"])
            frame_cb = cb_by_id.get(fr["frame_cb_id"])
            sig_cb = cb_by_id.get(fr["sig_cb_id"])

            gpu_update_ms = (
                (cmap_cb["gpu_end_s"] - cmap_cb["gpu_start_s"]) * 1000.0
                if cmap_cb and cmap_cb["gpu_start_s"] > 0 and cmap_cb["gpu_end_s"] >= cmap_cb["gpu_start_s"]
                else None
            )
            gpu_frame_ms = (
                (frame_cb["gpu_end_s"] - frame_cb["gpu_start_s"]) * 1000.0
                if frame_cb and frame_cb["gpu_start_s"] > 0 and frame_cb["gpu_end_s"] >= frame_cb["gpu_start_s"]
                else None
            )
            gpu_wait_ms = (
                max(0.0, (cmap_cb["gpu_start_s"] - cmap_cb["cpu_commit_s"]) * 1000.0)
                if cmap_cb and cmap_cb["gpu_start_s"] > 0
                else None
            )
            pres_s = frame_cb["presented_s"] if frame_cb else 0.0
            commit_to_present_ms = (
                (pres_s - frame_cb["cpu_commit_s"]) * 1000.0
                if frame_cb and pres_s > frame_cb["cpu_commit_s"]
                else None
            )
            if pres_s > 0.0:
                if last_pres_s is not None and pres_s > last_pres_s:
                    vsync_intervals_ms.append((pres_s - last_pres_s) * 1000.0)
                last_pres_s = pres_s

            t_ord_s = fr["t_order_start"] if fr["t_order_start"] > fr["t_view_start"] else fr["t_view_start"]
            t_ord_e = fr["t_order_end"] if fr["t_order_end"] > t_ord_s else t_ord_s
            t_nf_e = fr["t_new_frame_end"] if fr["t_new_frame_end"] > fr["t_frame_start"] else fr["t_drawable_end"]
            t_ren_s = fr["t_render_start"] if fr["t_render_start"] > t_nf_e else t_nf_e

            per_frame_rows.append({
                "frame": fr["frame_idx"],
                "tensor_ms": round((fr["t_tensor_end"] - fr["t_tensor_start"]) * 1000.0, 4),
                "commit_ms": round((fr["t_commit_end"] - fr["t_commit_start"]) * 1000.0, 4),
                "cast_ms": round((t_ord_s - fr["t_view_start"]) * 1000.0, 4),
                "order_ms": round((t_ord_e - t_ord_s) * 1000.0, 4),
                "encode_ms": round((fr["t_view_end"] - t_ord_e) * 1000.0, 4),
                "handoff_ms": round((fr["t_view_end"] - fr["t_tensor_start"]) * 1000.0, 4),
                "core_view_ms": round(fr["core_view_ms"], 4),
                "new_frame_ms": round((t_nf_e - fr["t_frame_start"]) * 1000.0, 4),
                "drawable_wait_ms": round((fr["t_drawable_end"] - fr["t_drawable_start"]) * 1000.0, 4),
                "view_ui_ms": round((t_ren_s - t_nf_e) * 1000.0, 4),
                "render_ms": round((fr["t_frame_end"] - t_ren_s) * 1000.0, 4),
                "frame_cpu_ms": round((fr["t_frame_end"] - fr["t_frame_start"]) * 1000.0, 4),
                "gpu_wait_ms": round(gpu_wait_ms, 4) if gpu_wait_ms is not None else None,
                "gpu_update_ms": round(gpu_update_ms, 4) if gpu_update_ms is not None else None,
                "gpu_frame_ms": round(gpu_frame_ms, 4) if gpu_frame_ms is not None else None,
                "commit_to_present_ms": round(commit_to_present_ms, 4) if commit_to_present_ms is not None else None,
                "event_val": fr["event_val"],
                "had_drawable": fr["had_drawable"],
                "presented": pres_s > 0.0,
                "sig_gpu_ms": (
                    round((sig_cb["gpu_end_s"] - sig_cb["gpu_start_s"]) * 1000.0, 4)
                    if sig_cb and sig_cb["gpu_start_s"] > 0 and sig_cb["gpu_end_s"] >= sig_cb["gpu_start_s"]
                    else None
                ),
            })

        # Training step summaries.
        train_fwd_ms = [(s["t_fwd_end"] - s["t_fwd_start"]) * 1000.0 for s in train_steps]
        train_bwd_ms = [(s["t_bwd_end"] - s["t_bwd_start"]) * 1000.0 for s in train_steps]
        train_opt_ms = [(s["t_opt_end"] - s["t_opt_start"]) * 1000.0 for s in train_steps]
        train_wait_ms = [(s["t_loss_end"] - s["t_loss_start"]) * 1000.0 for s in train_steps]
        train_total_ms = [(s["t_loss_end"] - s["t_fwd_start"]) * 1000.0 for s in train_steps]
        train_gpu_ms = [s["step_gpu_ms"] for s in train_steps]

        # Select the representative 20 ms window.
        window = select_representative_window(
            frames, cbs, train_steps, meta["nominal_refresh_ms"],
            display_asleep=bool(meta.get("display_asleep", False)),
            window_ms=WINDOW_MS,
        )

        # Verify zero-copy invariants from real renderer counters.
        copies_total = metal_stats.get("copies", None)
        copy_bytes_total = metal_stats.get("copy_bytes", None)
        last_fr = frames[-1]
        if copies_total != 0 or copy_bytes_total != 0:
            raise RuntimeError(f"Expected 0 copies from CALIPER_METAL_STATS, got {metal_stats}")
        if last_fr["path"] != "compute-imported" or last_fr["imported"] != 1:
            raise RuntimeError(f"Expected compute-imported path, got {last_fr['path']} imported={last_fr['imported']}")

        tensor_bytes = int(w.numel() * w.element_size())
        texture_w, texture_h = int(last_fr["width"]), int(last_fr["height"])
        texture_bytes = texture_w * texture_h * 4
        fb_w, fb_h = int(meta["fb_w"]), int(meta["fb_h"])
        drawable_bytes = fb_w * fb_h * 4

        frame_metric_keys = [
            "tensor_ms", "commit_ms", "cast_ms", "order_ms", "encode_ms",
            "handoff_ms", "core_view_ms", "new_frame_ms", "drawable_wait_ms",
            "view_ui_ms", "render_ms", "frame_cpu_ms", "gpu_wait_ms",
            "gpu_update_ms", "gpu_frame_ms", "commit_to_present_ms",
        ]
        summary_dict = {
            k: stat_summary([r[k] for r in per_frame_rows if r[k] is not None])
            for k in frame_metric_keys
        }
        summary_dict["step_forward_ms"] = stat_summary(train_fwd_ms)
        summary_dict["step_backward_ms"] = stat_summary(train_bwd_ms)
        summary_dict["step_opt_ms"] = stat_summary(train_opt_ms)
        summary_dict["step_wait_loss_ms"] = stat_summary(train_wait_ms)
        summary_dict["step_total_ms"] = stat_summary(train_total_ms)
        summary_dict["step_gpu_ms"] = stat_summary(train_gpu_ms)
        summary_dict["vsync_interval_ms"] = stat_summary(vsync_intervals_ms)

        presented_count = sum(1 for r in per_frame_rows if r["presented"])
        measured_hz = (1000.0 / statistics.median(vsync_intervals_ms)) if vsync_intervals_ms else None

        trace = {
            "what": "Real 5-lane Metal zero-copy frame trace: concurrent PyTorch MPS MNIST training and 60 Hz Caliper Embed Metal host using stream-ordered MTLSharedEvent handoff",
            "recorded": time.strftime("%Y-%m-%d"),
            "machine": machine_info(),
            "commit": git_commit(repo_root),
            "clock": {
                "domain": "mach_absolute_time (CACurrentMediaTime == time.perf_counter_ns * 1e-9)",
                "py_objc_offset_us": round(clock_offset_us, 3),
            },
            "load_avg_start": [round(x, 2) for x in load_start],
            "load_avg_end": [round(x, 2) for x in load_end],
            "tensor": {
                "name": VIEW,
                "shape": list(w.shape),
                "dtype": "float32",
                "bytes": tensor_bytes,
                "device": "mps",
                "colormap": "greys",
                "vmin": round(lo, 6),
                "vmax": round(hi, 6),
                "texture": [texture_w, texture_h],
                "texture_bytes": texture_bytes,
            },
            "display": {
                "window_pt": [args.width_pt, args.height_pt],
                "window_alpha": args.alpha,
                "backing_scale": meta["backing_scale"],
                "drawable_size": [fb_w, fb_h],
                "drawable_bytes": drawable_bytes,
                "screen_max_fps": meta["screen_max_fps"],
                "nominal_refresh_ms": round(meta["nominal_refresh_ms"], 4),
                "display_asleep": bool(meta.get("display_asleep", False)),
                "display_active": bool(meta.get("display_active", False)),
                "display_online": bool(meta.get("display_online", False)),
                "target_frame_hz": args.fps,
                "presented_frames": presented_count,
                "recorded_frames": len(per_frame_rows),
                "present_status": window["present_status"],
                "measured_present_interval_median_ms": (
                    round(statistics.median(vsync_intervals_ms), 4) if vsync_intervals_ms else None
                ),
                "measured_present_hz": round(measured_hz, 2) if measured_hz is not None else None,
            },
            "totals": {
                "tensor_bytes": tensor_bytes,
                "texture_bytes": texture_bytes,
                "drawable_size": [fb_w, fb_h],
                "drawable_bytes": drawable_bytes,
                "gpu_reads_bytes": tensor_bytes,
                "gpu_writes_bytes": texture_bytes,
                "copies_total": copies_total,
                "copy_bytes_total": copy_bytes_total,
                "cpu_touches_bytes": 0,
            },
            "route": {
                "call": "Caliper Embed view call (caliper_core_view_tensor) + caliper_core_frame",
                "path": last_fr["path"],
                "imported": bool(last_fr["imported"]),
                "updates": last_fr["updates"],
                "creates": last_fr["creates"],
                "bridge_caps": meta["bridge_caps"],
                "stream_ordered": bool(meta["bridge_caps"] & 1),
                "sync": "stream-ordered MTLSharedEvent (mps_commit_and_get_queue + order_after_producer, no torch.mps.synchronize)",
                "canvas": f"windowed CAMetalLayer {fb_w} x {fb_h} (non-activating borderless NSWindow)",
                "hw_cb_class": meta["hw_cb_class"],
                "torch_cb_class": meta["torch_cb_class"],
                "metal_stats": metal_stats,
            },
            "warmup": args.warmup,
            "copies_total": copies_total,
            "copy_bytes_total": copy_bytes_total,
            "counts": {
                "recorded_frames": len(per_frame_rows),
                "recorded_train_steps": len(train_steps),
                "torch_cbs": sum(1 for c in cbs if c["queue"] == "torch" and c["role"] == "torch"),
                "sig_cbs": sum(1 for c in cbs if c["role"] == "sig"),
                "cmap_cbs": sum(1 for c in cbs if c["role"] == "cmap"),
                "frame_cbs": sum(1 for c in cbs if c["role"] == "frame"),
            },
            "summary": summary_dict,
            "window": window,
            "frames": per_frame_rows,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps(trace, indent=1) + "\n"
        args.out.write_text(payload_text)

        # Print concise verification report.
        size_kb = len(payload_text.encode("utf-8")) / 1024.0
        print(
            f"Recorded {len(per_frame_rows)} frames, {len(train_steps)} MNIST steps  "
            f"path={last_fr['path']}  copies={copies_total}  bytes={copy_bytes_total}  "
            f"presented={presented_count}/{len(per_frame_rows)}  "
            f"screen_max_fps={meta['screen_max_fps']}  nominal_refresh={meta['nominal_refresh_ms']:.3f} ms  "
            f"clock_offset={clock_offset_us:+.2f} us  trace={size_kb:.1f} KiB"
        )
        print(f"Metal CB classes: hw={meta['hw_cb_class']}  torch={meta['torch_cb_class']}")
        print(f"CB counts: {trace['counts']}")
        for k in [
            "step_forward_ms", "step_backward_ms", "step_opt_ms", "step_wait_loss_ms", "step_gpu_ms",
            "tensor_ms", "commit_ms", "cast_ms", "order_ms", "encode_ms",
            "new_frame_ms", "view_ui_ms", "render_ms",
            "gpu_wait_ms", "gpu_update_ms", "gpu_frame_ms", "vsync_interval_ms",
        ]:
            sv = summary_dict[k]
            if sv["median"] is not None:
                print(f"  {k:20s} median {sv['median']:.4f} ms  p95 {sv['p95']:.4f} ms  (n={sv['n']})")
        print(
            f"Selected 20 ms window: focus_frame={window['focus_frame']}  event_val={window['focus_event_val']}  "
            f"wait={window['focus_wait_ms']:.4f} ms  sig_direct_gpu={window['sig_gpu_timestamps_direct']}  "
            f"vsync_ms={window['vsync_ms']}  segs={len(window['segs'])}  arrows={len(window['arrows'])}"
        )
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
