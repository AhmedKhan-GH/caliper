# miniaudio Vendored Single-File Header

This directory holds a vendored copy of `miniaudio.h` and is not a git submodule.

- Upstream: https://github.com/mackron/miniaudio
- Pinned release: `0.11.26` (2026-10-31)
- Pinned commit: `877ea4a7c2601c7b0f2a44e83dfac42e6470fea6`
- Git blob SHA-1: `b8f61372d97c88b54b97227a5d1d60902726b8e4`
- SHA-256: `6b376c7fbb1352ba1e0e432ab66069b335ea9405e45cb6c30b97ef0f3c9c3e0e`
- `miniaudio.h` (**v0.11.26**): Drives desktop audio playback in `src/host/audio/audio_engine.cpp`. That single translation unit defines `MINIAUDIO_IMPLEMENTATION` with `MA_NO_DECODING`, `MA_NO_ENCODING`, `MA_NO_RESOURCE_MANAGER`, `MA_NO_NODE_GRAPH`, and `MA_NO_GENERATION`. Desktop targets link `CoreAudio` on macOS and `WASAPI` on Windows, and load `PipeWire`, `PulseAudio`, or `ALSA` at runtime on Linux. Headless CI runs on `ma_backend_null`.

Upstream distributes `miniaudio.h` under Public Domain (Unlicense) or MIT No Attribution (MIT-0). To update this file, change the pinned tag and commit above and fetch `miniaudio.h` at that SHA. Then record the new SHA-256 digest and run `test_audio_engine` with `CALIPER_AUDIO_BACKEND=null`.
