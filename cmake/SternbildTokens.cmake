# ============================================================================
# Sternbild design tokens
# ============================================================================
#
# The colours, type sizes, spacing, metrics and house fonts of the app's theme
# come from the organization's shared design package. The package generates
# sternbild_tokens.h and ships the fonts and icons. The FetchContent declaration
# lives in cmake/Dependencies.cmake; STERNBILD_TOKENS_TAG and
# STERNBILD_TOKENS_COMMIT are kept here as well for scripts/shared_colors.py and
# web/build.mjs. Update both files together when bumping the release.
#
# STERNBILD_TOKENS_TAG names the release and is the line that a bump tool
# rewrites, and STERNBILD_TOKENS_COMMIT is the commit whose archive the download
# takes. A tag can be moved and the package runs CMake code at configure time,
# so the build takes the commit, and STERNBILD_TOKENS_SHA256 in
# cmake/Dependencies.cmake is the hash of that archive. A bump changes all
# three lines.
#
# The first configure of a build folder downloads the archive and later
# configures use the unpacked copy. With CALIPER_SOURCE_CACHE_DIR set, the
# archive stays in that folder and every build folder unpacks it from there. A
# configure without network can use a local checkout of the organization
# repository at the same commit instead:
#   -DFETCHCONTENT_SOURCE_DIR_STERNBILD_TOKENS=<checkout>
#
# After include(), the INTERFACE target sternbild::tokens carries the header,
# and its properties hold the font paths (STERNBILD_FONTS_DIR, STERNBILD_FONT_UI,
# STERNBILD_FONT_MONO, STERNBILD_FONT_DISPLAY_OTF, STERNBILD_FONT_CALIPER_OTF,
# STERNBILD_FONT_CALIPER_COPYRIGHT, and STERNBILD_FONT_FILES).

include_guard(GLOBAL)

set(STERNBILD_TOKENS_REPOSITORY https://github.com/AhmedKhan-GH/organization)
set(STERNBILD_TOKENS_TAG design-v2.1.0)
set(STERNBILD_TOKENS_COMMIT 2ee7639ff8fb3cd0e0d7a846826f92e58e90fb99)

if(NOT COMMAND caliper_fetch_sternbild_tokens)
    set(_caliper_saved_decl_only "${CALIPER_DEPENDENCIES_DECLARATIONS_ONLY}")
    set(_caliper_had_decl_only FALSE)
    if(DEFINED CALIPER_DEPENDENCIES_DECLARATIONS_ONLY)
        set(_caliper_had_decl_only TRUE)
    endif()
    set(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY ON)
    include("${CMAKE_CURRENT_LIST_DIR}/Dependencies.cmake")
    if(_caliper_had_decl_only)
        set(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY "${_caliper_saved_decl_only}")
    else()
        unset(CALIPER_DEPENDENCIES_DECLARATIONS_ONLY)
    endif()
endif()

caliper_fetch_sternbild_tokens()
