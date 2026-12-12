// Apple buffer ownership for the POSIX live session.
#pragma once

#include <cstddef>
#include <memory>

namespace caliper_live {

#ifdef __APPLE__
// The handle points to an Objective-C object with a strong reference.
std::shared_ptr<void> retain_metal_device(void* device);
std::shared_ptr<void> wrap_metal_mapping(void* device, const std::shared_ptr<void>& mapping,
                                        size_t length);
#endif

}  // namespace caliper_live
