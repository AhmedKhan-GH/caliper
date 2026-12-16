#pragma once

#include "ui/sternbild_theme.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace caliper_net { class Json; }

namespace caliper_host {

class DesktopSettings {
public:
    void start(const std::filesystem::path& folder);
    void refresh();
    void set_zoom(sternbild::DesktopZoom zoom);

    sternbild::DesktopZoom zoom() const { return zoom_; }
    bool zoom_editable() const { return readable_; }
    const std::string& note() const { return note_; }

private:
    struct File;
    struct Revision {
        std::error_code error;
        std::array<uint64_t, 7> metadata{};
        bool operator==(const Revision& other) const { return error == other.error && metadata == other.metadata; }
        bool missing() const { return error == std::errc::no_such_file_or_directory; }
    };

    static Revision inspect(const std::filesystem::path& path);
    void load(const Revision& revision);
    void write(const caliper_net::Json& object, bool migrate);

    std::filesystem::path folder_, path_;
    Revision revision_;
    std::string text_, note_;
    sternbild::DesktopZoom zoom_;
    bool readable_ = true;
    bool retry_read_ = false;
};

}  // namespace caliper_host
