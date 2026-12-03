#pragma once
// Opt-in hidden-window measurement. The window backend calls sample after
// the ImGui pass. GPU completion records the pixel against its submitted
// frame number even when the callback runs several app frames later.
#include <GLFW/glfw3.h>
#include <Metal/Metal.h>
#include <imgui.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace caliper_surface {

class Probe {
public:
    bool open() {
        const char* mode = getenv("CALIPER_S1_PROBE");
        const char* hidden = getenv("CALIPER_HIDDEN");
        if (!mode || !hidden || strcmp(hidden, "1")) return false;
        measure_ = !strcmp(mode, "latency");
        events_ = !strcmp(mode, "events");
        const char* points = getenv("CALIPER_S1_POINTS");
        return (measure_ || events_) && points &&
               sscanf(points, "%d,%d,%d,%d", &click_x_, &click_y_, &sample_x_, &sample_y_) == 4;
    }

    void input(GLFWwindow* window) {
        ++frame_;
        auto& io = ImGui::GetIO();
        if (measure_) {
            // 120 trials, with room for the label to settle between clicks.
            if (frame_ == 80) io.AddMousePosEvent(click_x_, click_y_);
            const int elapsed = frame_ - 120;
            if (elapsed >= 0 && elapsed < 120 * 20) {
                if (elapsed % 20 == 0) {
                    io.AddMousePosEvent(click_x_, click_y_);
                    io.AddMouseButtonEvent(0, true);
                } else if (elapsed % 20 == 2) {
                    io.AddMouseButtonEvent(0, false);
                    fprintf(stderr, "[release] %d\n", frame_);
                }
            }
            if (elapsed == 120 * 20) glfwSetWindowShouldClose(window, GLFW_TRUE);
        } else if (events_) {
            switch (frame_) {
            case 60: io.AddFocusEvent(true); io.AddInputCharacter(0x03bb); break;
            case 90: io.AddMousePosEvent(click_x_, click_y_); io.AddMouseButtonEvent(0, true); break;
            case 93: io.AddMouseButtonEvent(0, false); break;
            case 140: io.AddKeyEvent(ImGuiKey_Tab, true); break;
            case 143: io.AddKeyEvent(ImGuiKey_Tab, false); break;
            case 162: io.AddKeyEvent(ImGuiKey_Space, true); break;
            case 165: io.AddKeyEvent(ImGuiKey_Space, false); break;
            case 225: glfwSetWindowSize(window, 700, 460); break;
            case 240: io.AddFocusEvent(false); break;
            case 245:
                // ImGui retains a loss/gain pair from a single platform poll.
                io.AddFocusEvent(false);
                io.AddFocusEvent(true);
                break;
            }
        }
    }

    void sample(id<MTLCommandBuffer> cmd, id<MTLTexture> texture) {
        if (!measure_ || texture.framebufferOnly) return;
        const auto scale = ImGui::GetIO().DisplayFramebufferScale;
        const auto x = static_cast<NSUInteger>(sample_x_ * scale.x);
        const auto y = static_cast<NSUInteger>(sample_y_ * scale.y);
        if (x >= texture.width || y >= texture.height) return;
        auto buffer = [texture.device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        auto blit = [cmd blitCommandEncoder];
        [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(x, y, 0)
                   sourceSize:MTLSizeMake(1, 1, 1) toBuffer:buffer destinationOffset:0
          destinationBytesPerRow:256 destinationBytesPerImage:256];
        [blit endEncoding];
        const int frame = frame_;
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> finished) {
            if (finished.status == MTLCommandBufferStatusCompleted)
                fprintf(stderr, "[pixel] %d %08x\n", frame, *static_cast<const uint32_t*>(buffer.contents));
        }];
    }

private:
    int frame_ = 0;
    int click_x_{}, click_y_{}, sample_x_{}, sample_y_{};
    bool measure_ = false, events_ = false;
};
} // namespace caliper_surface
