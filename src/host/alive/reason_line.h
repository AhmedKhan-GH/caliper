#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_alive {

struct ReasonLineInput {
    int total_pieces = 0;
    int compiled_pieces = 0;
    int compiling_gpu_programs = 0;
    int installing_gpu_programs = 0;
    std::vector<std::string> pending_sources;
    std::optional<std::int64_t> target_step;
    bool starting_python = false;
    bool uploading_gpu = false;
    bool rendering_first_frame = false;
};

struct ViewGateStatus {
    bool covered = false;
    std::string reason_line;
};

std::string humanize_source_name(std::string_view key);
ViewGateStatus evaluate_view_reason(const ReasonLineInput& in);

inline std::string format_reason_line(const ReasonLineInput& in) {
    return evaluate_view_reason(in).reason_line;
}

}  // namespace caliper_alive
