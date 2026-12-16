#pragma once

#include "ui_piece/ui_vm.h"

#include <cstddef>
#include <vector>

struct lua_State;

namespace caliper_ui {

inline constexpr std::size_t kAudioActionsPerFrameMax = 16;

// Registers the read-only global `audio` library table into the Luau VM state.
// Call only when caliper_audio::enabled() is true, before luaL_sandbox().
void register_ui_audio_library(lua_State* L);

// Scoped per-frame audio mirror and outbound action collector for UiVm::frame().
class ScopedUiAudioFrame {
public:
    // The VM keeps the mirror and pending actions while another panel runs.
    struct State {
        UiVm::Impl* owner = nullptr;
        UiAudioInfo working_audio;
        std::vector<UiAudioAction> actions;
    };

    explicit ScopedUiAudioFrame(State& state);
    ~ScopedUiAudioFrame();

    ScopedUiAudioFrame(const ScopedUiAudioFrame&) = delete;
    ScopedUiAudioFrame& operator=(const ScopedUiAudioFrame&) = delete;

    std::vector<UiAudioAction> take_actions();

private:
    State* prev_ = nullptr;
    State* state_ = nullptr;
};

}  // namespace caliper_ui
