#pragma once

#include "service_channel.h"
#include <caliper/arrow_c.h>

namespace caliper_surface::service {
// Consumes the input on every path. The returned bytes own the IPC stream.
Message encode_table(ArrowArrayStream& input, size_t* remaining = nullptr);
// On success the caller owns the stream, including the bytes behind its reader.
bool decode_table(Message result, ArrowArrayStream* out, std::string& error);
}
