#pragma once

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#else
#include <cstdlib>
#include <cstring>
#include "../env_gen.h"
#endif

namespace caliper_audio {

inline bool enabled() noexcept {
#if defined(__EMSCRIPTEN__)
    return EM_ASM_INT({
        return !!(Module["caliperConfig"] && Module["caliperConfig"]["audio"] === true) ? 1 : 0;
    }) != 0;
#else
    const char* v = std::getenv(caliper_env::kAudio);
    return v != nullptr && std::strcmp(v, "1") == 0;
#endif
}

inline const char* backend_override() noexcept {
#if defined(__EMSCRIPTEN__)
    return "";
#else
    const char* v = std::getenv(caliper_env::kAudioBackend);
    return v != nullptr ? v : "";
#endif
}

}  // namespace caliper_audio
