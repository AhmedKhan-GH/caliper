#pragma once
// ============================================================================
// blueprint_page.h: the browser viewer of blueprint-based instruments, the page that
// GET /v0/blueprint answers (api_server.h, Options::blueprint_page_html). It is the web
// package's blueprint page (web/src/blueprint/, built by web/build.mjs) as the checked-in
// copy python/caliper/_web/blueprint.html holds it, embedded at build time by
// cmake/embed_blueprint_page.cmake, so the app serves it without Node and without
// reading a file. Empty in a tree without that copy.
// ============================================================================
#include <string>

namespace caliper_api {

const std::string& blueprint_page_html();

}  // namespace caliper_api
