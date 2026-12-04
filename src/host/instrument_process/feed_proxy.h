#pragma once
#include "service_channel.h"

namespace caliper_surface::service {
Message serve_feed(const Message& request);
void refresh_feed();
const void* feed_table(const char* id);
}
