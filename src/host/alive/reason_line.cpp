#include "alive/reason_line.h"

#include <algorithm>

namespace caliper_alive {

namespace {

std::string_view strip_known_prefix(std::string_view key) {
    constexpr std::string_view kPrefixes[] = {"live:", "metric:", "program."};
    for (std::string_view prefix : kPrefixes) {
        if (key.size() >= prefix.size() && key.substr(0, prefix.size()) == prefix) {
            key.remove_prefix(prefix.size());
            break;
        }
    }
    return key;
}

}  // namespace

std::string humanize_source_name(std::string_view key) {
    key = strip_known_prefix(key);
    std::string out;
    out.reserve(key.size());
    bool last_space = true;
    for (char ch : key) {
        const char mapped = (ch == '_' || ch == '-') ? ' ' : ch;
        if (mapped == ' ') {
            if (!last_space) {
                out.push_back(' ');
                last_space = true;
            }
        } else {
            out.push_back(mapped);
            last_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    if (out.empty()) return "data";
    return out;
}

ViewGateStatus evaluate_view_reason(const ReasonLineInput& in) {
    if (in.starting_python) {
        return {true, "starting Python"};
    }

    if (in.total_pieces > 0) {
        const int compiled = std::max(0, in.compiled_pieces);
        const int uncompiled = in.total_pieces - compiled;
        if (uncompiled > 0) {
            if (uncompiled == 1) {
                return {true, "compiling 1 piece"};
            }
            return {true, "compiling " + std::to_string(uncompiled) + " pieces"};
        }
    }

    if (in.installing_gpu_programs > 0) {
        return {true, "installing GPU programs"};
    }

    if (in.compiling_gpu_programs > 0) {
        return {true, "compiling GPU programs"};
    }

    if (!in.pending_sources.empty()) {
        std::string line = "waiting for " + humanize_source_name(in.pending_sources[0]);
        if (in.pending_sources.size() > 1) {
            line += " and " + std::to_string(in.pending_sources.size() - 1) + " more";
        }
        if (in.target_step.has_value()) {
            line += ", step " + std::to_string(*in.target_step);
        }
        return {true, std::move(line)};
    }

    if (in.uploading_gpu) {
        return {true, "uploading GPU buffers"};
    }

    if (in.rendering_first_frame) {
        return {true, "rendering first frame"};
    }

    return {false, ""};
}

}  // namespace caliper_alive
