#include "ui_piece/ui_audio_vm.h"
#include "ui_piece/ui_vm_internal.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace caliper_ui {

struct ScopedUiAudioFrame::State {
    UiVm::Impl* owner = nullptr;
    UiAudioInfo working_audio;
    std::vector<UiAudioAction> actions;
    std::size_t max_actions = kAudioActionsPerFrameMax;
};

namespace {

thread_local ScopedUiAudioFrame::State* t_active_audio_frame = nullptr;

ScopedUiAudioFrame::State* require_audio_frame(lua_State* state, UiVm::Impl* self) {
    self->require_frame(state);
    ScopedUiAudioFrame::State* af = t_active_audio_frame;
    if (!af || af->owner != self) {
        luaL_error(state, "UI piece host API may only be called inside draw(ctx)");
    }
    return af;
}

std::optional<std::string> read_optional_source(lua_State* state, int idx) {
    if (lua_isnoneornil(state, idx)) {
        return std::nullopt;
    }
    if (lua_type(state, idx) != LUA_TSTRING) {
        luaL_argerror(state, idx, "expected string or nil");
    }
    std::size_t len = 0;
    const char* s = lua_tolstring(state, idx, &len);
    return std::string(s, len);
}

const std::pair<const std::string, UiAudioClipMeta>* resolve_clip(
    const UiAudioInfo& audio,
    const std::optional<std::string>& requested) {
    if (requested.has_value()) {
        const auto it = audio.clips.find(*requested);
        return it != audio.clips.end() ? &(*it) : nullptr;
    }
    if (!audio.active_source.empty()) {
        const auto it = audio.clips.find(audio.active_source);
        if (it != audio.clips.end()) {
            return &(*it);
        }
    }
    if (audio.clips.size() == 1) {
        return &(*audio.clips.begin());
    }
    return nullptr;
}

void push_audio_action(lua_State* state,
                       UiVm::Impl* self,
                       ScopedUiAudioFrame::State* af,
                       UiAudioAction action) {
    if (af->actions.size() >= af->max_actions) {
        self->fail_guard(
            state,
            "UI piece exceeded maximum audio actions per frame (" +
                std::to_string(af->max_actions) + ")");
    }
    af->actions.push_back(std::move(action));
}

int l_audio_play(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    const std::optional<std::string> req = read_optional_source(state, 1);
    const auto* entry = resolve_clip(af->working_audio, req);
    if (!entry) {
        return 0;
    }

    const std::string& slot = entry->first;
    const UiAudioClipMeta& meta = entry->second;

    UiAudioAction act;
    act.kind = UiAudioAction::Kind::play;
    act.source = slot;
    act.seconds = 0.0;
    push_audio_action(state, self, af, std::move(act));

    if (af->working_audio.active_source != slot) {
        af->working_audio.active_source = slot;
        af->working_audio.position_s = 0.0;
    } else if (meta.duration_s > 0.0 && af->working_audio.position_s >= meta.duration_s) {
        af->working_audio.position_s = 0.0;
    }
    af->working_audio.playing = true;
    return 0;
}

int l_audio_pause(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    UiAudioAction act;
    act.kind = UiAudioAction::Kind::pause;
    act.source = af->working_audio.active_source;
    act.seconds = 0.0;
    push_audio_action(state, self, af, std::move(act));

    af->working_audio.playing = false;
    return 0;
}

int l_audio_seek(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    if (lua_type(state, 1) != LUA_TNUMBER) {
        luaL_argerror(state, 1, "expected finite number");
    }
    const double raw = lua_tonumber(state, 1);
    if (!std::isfinite(raw)) {
        luaL_argerror(state, 1, "expected finite number");
    }

    const auto* entry = resolve_clip(af->working_audio, std::nullopt);
    if (!entry) {
        return 0;
    }

    const std::string& slot = entry->first;
    const double clamped = std::clamp(raw, 0.0, std::max(0.0, entry->second.duration_s));

    // Coalesce consecutive seeks on the same clip before enforcing kAudioActionsPerFrameMax.
    if (!af->actions.empty() &&
        af->actions.back().kind == UiAudioAction::Kind::seek &&
        af->actions.back().source == slot) {
        af->actions.back().seconds = clamped;
    } else {
        UiAudioAction act;
        act.kind = UiAudioAction::Kind::seek;
        act.source = slot;
        act.seconds = clamped;
        push_audio_action(state, self, af, std::move(act));
    }

    af->working_audio.active_source = slot;
    af->working_audio.position_s = clamped;
    return 0;
}

int l_audio_position(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    const auto* entry = resolve_clip(af->working_audio, std::nullopt);
    if (!entry || entry->second.duration_s <= 0.0) {
        lua_pushnumber(state, 0.0);
        return 1;
    }
    const double pos = std::isfinite(af->working_audio.position_s)
                           ? std::clamp(af->working_audio.position_s, 0.0, entry->second.duration_s)
                           : 0.0;
    lua_pushnumber(state, pos);
    return 1;
}

int l_audio_playing(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    lua_pushboolean(state, af->working_audio.playing ? 1 : 0);
    return 1;
}

int l_audio_duration(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    const std::optional<std::string> req = read_optional_source(state, 1);
    const auto* entry = resolve_clip(af->working_audio, req);
    lua_pushnumber(state, entry ? entry->second.duration_s : 0.0);
    return 1;
}

int l_audio_sample_rate(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    const std::optional<std::string> req = read_optional_source(state, 1);
    const auto* entry = resolve_clip(af->working_audio, req);
    lua_pushnumber(state, entry ? static_cast<double>(entry->second.sample_rate) : 0.0);
    return 1;
}

int l_audio_channels(lua_State* state) {
    UiVm::Impl* self = UiVm::Impl::from_state(state);
    ScopedUiAudioFrame::State* af = require_audio_frame(state, self);

    const std::optional<std::string> req = read_optional_source(state, 1);
    const auto* entry = resolve_clip(af->working_audio, req);
    lua_pushnumber(state, entry ? static_cast<double>(entry->second.channels) : 0.0);
    return 1;
}

}  // namespace

void register_ui_audio_library(lua_State* L) {
    static const luaL_Reg kAudioFuncs[] = {
        {"play", &l_audio_play},
        {"pause", &l_audio_pause},
        {"seek", &l_audio_seek},
        {"position", &l_audio_position},
        {"playing", &l_audio_playing},
        {"duration", &l_audio_duration},
        {"sample_rate", &l_audio_sample_rate},
        {"channels", &l_audio_channels},
        {nullptr, nullptr},
    };
    register_table_funcs(L, "audio", kAudioFuncs);
}

ScopedUiAudioFrame::ScopedUiAudioFrame(UiVm::Impl* owner,
                                       const UiAudioInfo& input_audio,
                                       std::size_t max_actions)
    : prev_(t_active_audio_frame), state_(new State()) {
    state_->owner = owner;
    state_->working_audio = input_audio;
    state_->max_actions = max_actions;
    t_active_audio_frame = state_;
}

ScopedUiAudioFrame::~ScopedUiAudioFrame() {
    t_active_audio_frame = prev_;
    delete state_;
}

std::vector<UiAudioAction> ScopedUiAudioFrame::take_actions() {
    return state_ ? std::move(state_->actions) : std::vector<UiAudioAction>{};
}

}  // namespace caliper_ui
