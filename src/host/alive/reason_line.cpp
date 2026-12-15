#include "alive/reason_line.h"

#include <algorithm>
#include <cmath>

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

std::optional<float> compute_gpu_program_progress(int installed, int total) {
    if (total <= 0) return std::nullopt;
    const int clamped = std::clamp(installed, 0, total);
    return std::clamp(static_cast<float>(clamped) / static_cast<float>(total), 0.0f, 1.0f);
}

std::optional<float> compute_step_progress(std::optional<std::int64_t> current_step,
                                           std::int64_t wait_start_step,
                                           std::optional<std::int64_t> target_step) {
    if (!target_step.has_value() || !current_step.has_value()) return std::nullopt;
    if (*target_step <= wait_start_step) return std::nullopt;
    const double denom = static_cast<double>(*target_step) - static_cast<double>(wait_start_step);
    const double num = static_cast<double>(*current_step) - static_cast<double>(wait_start_step);
    if (!std::isfinite(denom) || denom <= 0.0 || !std::isfinite(num)) return std::nullopt;
    return std::clamp(static_cast<float>(num / denom), 0.0f, 1.0f);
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
        return {true, "starting Python", std::nullopt};
    }

    if (in.total_pieces > 0) {
        const int compiled = std::clamp(in.compiled_pieces, 0, in.total_pieces);
        const int uncompiled = in.total_pieces - compiled;
        if (uncompiled > 0) {
            const float frac = std::clamp(
                static_cast<float>(compiled) / static_cast<float>(in.total_pieces), 0.0f, 1.0f);
            if (uncompiled == 1) {
                return {true, "compiling 1 piece", frac};
            }
            return {true, "compiling " + std::to_string(uncompiled) + " pieces", frac};
        }
    }

    const std::optional<float> gpu_progress =
        compute_gpu_program_progress(in.gpu_programs_installed, in.gpu_programs_total);

    if (in.installing_gpu_programs > 0) {
        return {true, "installing GPU programs", gpu_progress};
    }

    if (in.compiling_gpu_programs > 0) {
        return {true, "compiling GPU programs", gpu_progress};
    }

    if (in.gpu_programs_total > 0 && in.gpu_programs_installed < in.gpu_programs_total) {
        return {true, "installing GPU programs", gpu_progress};
    }

    const std::optional<float> step_progress =
        compute_step_progress(in.current_step, in.wait_start_step, in.target_step);

    if (!in.pending_sources.empty()) {
        std::string line = "waiting for " + humanize_source_name(in.pending_sources[0]);
        if (in.pending_sources.size() > 1) {
            line += " and " + std::to_string(in.pending_sources.size() - 1) + " more";
        }
        if (in.target_step.has_value()) {
            line += ", step " + std::to_string(*in.target_step);
        }
        return {true, std::move(line), step_progress};
    }

    if (in.target_step.has_value() &&
        (!in.current_step.has_value() || *in.current_step < *in.target_step)) {
        return {true, "waiting for step " + std::to_string(*in.target_step), step_progress};
    }

    if (in.uploading_gpu) {
        return {true, "uploading GPU buffers", std::nullopt};
    }

    if (in.rendering_first_frame) {
        return {true, "rendering first frame", std::nullopt};
    }

    return {false, "", std::nullopt};
}

}  // namespace caliper_alive
