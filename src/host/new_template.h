#pragma once
// ============================================================================
// new_template.h: the template files that `caliper new` writes, embedded at
// build time from examples/hello_world/ by cmake/embed_new_template.cmake.
// ============================================================================
#include <string_view>

namespace caliper_host {

std::string_view new_template_cmake();
std::string_view new_template_manifest();
std::string_view new_template_source();
std::string_view new_template_test();

}  // namespace caliper_host
