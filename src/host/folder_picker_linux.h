#pragma once

#include "host/folder_picker.h"

#include <gio/gio.h>

namespace caliper_host::folder_picker_linux {

GMainContext* event_context();
void choose(const std::string& parent, const FolderRequest& request,
            std::function<void(const std::string&)> done);

}  // namespace caliper_host::folder_picker_linux
