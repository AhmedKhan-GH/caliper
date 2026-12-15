# The pinned draw implementation has three process-wide writers without
# configuration hooks. Specialize the build input only. The SDK compiles
# the identical translation unit, whose digest is part of the stack hash.
set(_draw_src "${IMGUI_SRC_DIR}/imgui_draw.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_draw_src}")
file(READ "${_draw_src}" _draw)

# The loader can outlive the thread that initialized an atlas. Publish one
# immutable table. Initialize both text classifier tables before first use.
string(REPLACE "static ImFontLoader loader;"
    "static const ImFontLoader table = [] { ImFontLoader loader;" _draw "${_draw}")
string(REPLACE "return &loader;" "return loader; }(); return &table;" _draw "${_draw}")
string(REPLACE "    ImTextInitClassifiers();"
    "    static const bool classifiers = (ImTextInitClassifiers(), true); (void)classifiers;"
    _draw "${_draw}")

# The fallback font decoder uses four scratch pointers for a single call.
string(REGEX REPLACE "static ((const )?unsigned char \\*stb__)"
    "static thread_local \\1" _draw "${_draw}")
set(CALIPER_IMGUI_DRAW "${CMAKE_CURRENT_BINARY_DIR}/caliper_imgui_draw.cpp")
file(CONFIGURE OUTPUT "${CALIPER_IMGUI_DRAW}" CONTENT "@_draw@" @ONLY)
set(CALIPER_IMGUI_DRAW "${CALIPER_IMGUI_DRAW}" PARENT_SCOPE)
unset(_draw)
