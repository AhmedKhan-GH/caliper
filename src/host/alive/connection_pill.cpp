#include "alive/connection_pill.h"

#include "device_query.h"

#include <cctype>
#include <string_view>
#include <vector>

namespace caliper_alive {

namespace {

constexpr const char* kDotSep = " \xC2\xB7 ";
constexpr const char* kReconnectingLabel = "reconnecting\xE2\x80\xA6";

std::string trim_copy(std::string_view text) {
    std::size_t start = 0;
    std::size_t end = text.size();
    while (start < end && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return std::string(text.substr(start, end - start));
}

std::string to_lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool starts_with_icase(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool contains_icase(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return true;
    const std::string h = to_lower_ascii(haystack);
    const std::string n = to_lower_ascii(needle);
    return h.find(n) != std::string::npos;
}

bool is_vram_token(std::string_view lower_tok) {
    if (lower_tok.size() < 3) return false;
    const bool ends_gb = lower_tok.size() >= 3 &&
                         lower_tok.substr(lower_tok.size() - 2) == "gb";
    const bool ends_mb = lower_tok.size() >= 3 &&
                         lower_tok.substr(lower_tok.size() - 2) == "mb";
    if (!ends_gb && !ends_mb) return false;
    for (std::size_t i = 0; i + 2 < lower_tok.size(); ++i) {
        if (lower_tok[i] < '0' || lower_tok[i] > '9') return false;
    }
    return true;
}

bool is_nvidia_suffix_token(std::string_view token) {
    const std::string lower = to_lower_ascii(token);
    if (is_vram_token(lower)) return true;
    return lower == "pcie" || lower == "sxm" || lower == "sxm2" || lower == "sxm4" ||
           lower == "sxm5" || lower == "sxm6" || lower == "nvl" || lower == "hbm3" ||
           lower == "hbm3e" || lower == "laptop" || lower == "gpu" || lower == "max-q";
}

std::string strip_nvidia_hyphen_suffix(std::string_view token) {
    const std::size_t dash = token.find('-');
    if (dash == std::string_view::npos || dash == 0) return std::string(token);
    const std::string_view tail = token.substr(dash + 1);
    if (contains_icase(tail, "sxm") || contains_icase(tail, "pcie") ||
        contains_icase(tail, "nvl") || contains_icase(tail, "gb")) {
        return std::string(token.substr(0, dash));
    }
    return std::string(token);
}

std::string normalize_backend(std::string_view raw_backend,
                              std::string_view raw_device,
                              bool is_remote,
                              bool on_apple_host) {
    const std::string trimmed = trim_copy(raw_backend);
    if (!trimmed.empty()) {
        const std::string lower = to_lower_ascii(trimmed);
        if (lower == "metal" || lower == "mps") return "Metal";
        if (lower == "cuda") return "CUDA";
        if (lower == "vulkan") return "Vulkan";
        if (lower == "webgpu" || lower == "wgpu") return "WebGPU";
        if (lower == "cpu") return "CPU";
        if (lower == "rocm" || lower == "hip") return "ROCm";
        return trimmed;
    }
    if (contains_icase(raw_device, "nvidia") || contains_icase(raw_device, "gb10")) {
        return "CUDA";
    }
    if (starts_with_icase(raw_device, "apple ") || to_lower_ascii(raw_device) == "apple") {
        return "Metal";
    }
    if (on_apple_host && !is_remote) {
        return "Metal";
    }
    return "CPU";
}

std::string shorten_device(std::string_view raw_device,
                           std::string_view backend_short,
                           bool is_remote,
                           bool on_apple_host) {
    const std::string trimmed = trim_copy(raw_device);

    if (starts_with_icase(trimmed, "apple ") || to_lower_ascii(trimmed) == "apple" ||
        to_lower_ascii(trimmed) == "mac") {
        return "Mac";
    }
    if (on_apple_host && !is_remote && (trimmed.empty() || backend_short == "Metal")) {
        return "Mac";
    }
    if (contains_icase(trimmed, "gb10")) {
        return "GB10";
    }

    if (starts_with_icase(trimmed, "nvidia ")) {
        std::string_view rest = std::string_view(trimmed).substr(7);
        while (!rest.empty() && std::isspace(static_cast<unsigned char>(rest.front()))) {
            rest.remove_prefix(1);
        }
        if (starts_with_icase(rest, "geforce ")) {
            rest.remove_prefix(8);
        } else if (starts_with_icase(rest, "tesla ")) {
            rest.remove_prefix(6);
        } else if (starts_with_icase(rest, "quadro ")) {
            rest.remove_prefix(7);
        }
        const std::string cleaned = trim_copy(rest);
        if (cleaned.empty()) return "NVIDIA";

        std::vector<std::string> tokens;
        std::size_t i = 0;
        while (i < cleaned.size()) {
            while (i < cleaned.size() && std::isspace(static_cast<unsigned char>(cleaned[i]))) ++i;
            const std::size_t tok_start = i;
            while (i < cleaned.size() && !std::isspace(static_cast<unsigned char>(cleaned[i]))) ++i;
            if (i > tok_start) {
                tokens.push_back(strip_nvidia_hyphen_suffix(std::string_view(cleaned).substr(tok_start, i - tok_start)));
            }
        }
        while (tokens.size() > 1 && is_nvidia_suffix_token(tokens.back())) {
            tokens.pop_back();
        }
        std::string joined;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            if (t > 0) joined += ' ';
            joined += tokens[t];
        }
        return joined.empty() ? "NVIDIA" : joined;
    }

    if (trimmed.empty()) {
        return "Host";
    }
    return trimmed;
}

const char* backend_from_device_kind(CaliperDeviceKind kind) {
    switch (kind) {
        case CALIPER_DEV_METAL: return "Metal";
        case CALIPER_DEV_CUDA:  return "CUDA";
        case CALIPER_DEV_CPU:
        default:                return "CPU";
    }
}

}  // namespace

ConnectionInput connection_from_host_device(const caliper_host::DeviceInfo& info,
                                            bool attached,
                                            bool is_network_stream,
                                            bool is_local_managed_run,
                                            bool producer_alive,
                                            bool pending,
                                            bool ended,
                                            std::string problem) {
    ConnectionInput in;
    in.device_name = info.name;
    in.backend_name = backend_from_device_kind(info.kind);
    in.attached = attached;
    in.is_network_stream = is_network_stream;
    in.is_local_managed_run = is_local_managed_run;
    in.producer_alive = producer_alive;
    in.pending = pending;
    in.ended = ended;
    in.problem = std::move(problem);
    return in;
}

ConnectionPillModel evaluate_connection_pill(const ConnectionInput& in) {
    const bool is_remote = in.is_network_stream && !in.is_local_managed_run;
    const std::string full_device = trim_copy(in.device_name);
    const std::string problem = trim_copy(in.problem);

    ConnectionPillModel out;
    out.backend_short = normalize_backend(in.backend_name, full_device, is_remote, in.on_apple_host);
    out.device_short = shorten_device(full_device, out.backend_short, is_remote, in.on_apple_host);

    const std::string tooltip_device = full_device.empty() ? out.device_short : full_device;

    const bool is_reconnecting =
        in.is_network_stream && !in.ended && !in.producer_alive &&
        (contains_icase(problem, "reconnect") || (in.attached && in.pending));

    if (is_reconnecting) {
        out.state = ConnectionRouteState::reconnecting;
        out.route_short = kReconnectingLabel;
        out.text = kReconnectingLabel;
        if (!problem.empty()) {
            out.tooltip = "Reconnecting to live stream: " + problem;
        } else {
            out.tooltip = "Reconnecting to live stream (" + tooltip_device + kDotSep + out.backend_short + ")";
        }
        return out;
    }

    if (in.ended && !in.producer_alive) {
        out.state = ConnectionRouteState::ended;
        out.route_short = "ended";
        out.text = out.device_short + kDotSep + out.backend_short + kDotSep + out.route_short;
        out.tooltip = tooltip_device + kDotSep + out.backend_short + kDotSep +
                      (is_remote ? "remote stream ended" : "local process ended");
        if (!problem.empty()) {
            out.tooltip += ": " + problem;
        }
        return out;
    }

    if (in.attached || in.producer_alive) {
        if (!in.is_network_stream || in.is_local_managed_run) {
            out.state = ConnectionRouteState::local;
            out.route_short = "local";
            out.text = out.device_short + kDotSep + out.backend_short + kDotSep + out.route_short;
            out.tooltip = tooltip_device + kDotSep + out.backend_short + kDotSep + "local process";
        } else {
            out.state = ConnectionRouteState::live;
            out.route_short = "live";
            out.text = out.device_short + kDotSep + out.backend_short + kDotSep + out.route_short;
            out.tooltip = tooltip_device + kDotSep + out.backend_short + kDotSep + "remote live stream";
        }
        return out;
    }

    out.state = ConnectionRouteState::disconnected;
    out.route_short = "offline";
    out.text = out.device_short + kDotSep + out.backend_short + kDotSep + out.route_short;
    out.tooltip = tooltip_device + kDotSep + out.backend_short + kDotSep + "disconnected";
    if (!problem.empty()) {
        out.tooltip += ": " + problem;
    }
    return out;
}

}  // namespace caliper_alive
