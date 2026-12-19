#include <caliper_builder/session/evaluation_scope.h>
#include "../../../include/caliper/live_net.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>

namespace caliper_builder {

namespace {

bool valid_id(std::string_view id) {
    return id.size() == 32 && std::all_of(id.begin(), id.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

}  // namespace

void scope_evaluation_sources(blueprint::Blueprint& bp, std::string_view workspace,
                              std::string_view instrument, std::uint64_t document_id) {
    bp.evaluation_owner = workspace;
    bp.evaluation_owner += '\0';
    bp.evaluation_owner += instrument.empty() ? "draft:" + std::to_string(document_id)
                                              : "saved:" + std::string(instrument);
    for (auto& source : bp.sources) {
        if (!source.catalog) continue;
        if (auto owned = owned_evaluation_source(bp.evaluation_owner, *source.catalog)) {
            source.evaluation_catalog = std::move(owned->catalog);
            source.evaluation_role = std::move(owned->role);
        }
    }
}

namespace {

// The producer encodes the header as byte values in the float32 transport.
nlohmann::json read_header(const TensorData& frame, std::uint64_t& offset) {
    const auto header_length = frame.element_at(0);
    if (frame.dtype() != DType::f32 || !header_length || !std::isfinite(*header_length) ||
        *header_length < 1 || *header_length > CALIPER_NET_MAX_META_BYTES ||
        *header_length >= double(frame.numel()) || *header_length != std::floor(*header_length))
        return {};

    const auto length = static_cast<std::size_t>(*header_length);
    std::string bytes(length, '\0');
    for (std::size_t i = 0; i < length; ++i) {
        const double value = frame.element(i + 1);
        if (!std::isfinite(value) || value < 0 || value > 255 || value != std::floor(value)) return {};
        bytes[i] = static_cast<char>(static_cast<unsigned char>(value));
    }
    auto header = nlohmann::json::parse(bytes, nullptr, false);
    if (!header.is_object() || header["format"] != "instrument_eval/1" ||
        !header["id"].is_string() || !valid_id(header["id"].get_ref<const std::string&>()) ||
        !header["step"].is_number_integer() || !header["views"].is_array()) return {};
    offset = length + 1;
    return header;
}

}  // namespace

std::optional<std::int64_t> evaluation_frame_step(const TensorData& frame) {
    std::uint64_t offset = 0;
    const auto header = read_header(frame, offset);
    if (!header.is_object()) return std::nullopt;
    return header.at("step").get<std::int64_t>();
}

std::string evaluation_frame_id(const TensorData& frame) {
    std::uint64_t offset = 0;
    auto header = read_header(frame, offset);
    return header.is_object() ? header.at("id").get<std::string>() : std::string();
}

EvaluationTensor read_evaluation_tensor(const TensorData& frame, std::string_view role) {
    std::uint64_t offset = 0;
    auto header = read_header(frame, offset);
    if (header.is_null()) return {};
    const std::string& id = header["id"].get_ref<const std::string&>();
    std::string parent;
    if (const auto it = header.find("parent"); it != header.end()) {
        if (!it->is_string() || !valid_id(it->get_ref<const std::string&>())) return {};
        parent = it->get<std::string>();
    }
    std::optional<std::int64_t> step;
    if (header["step"].is_number_integer()) step = header["step"].get<std::int64_t>();
    if (role.rfind("single.", 0) == 0) {
        if (header["single"] != true) return {};
        role.remove_prefix(7);
    }

    std::optional<std::pair<std::uint64_t, std::vector<std::int64_t>>> selected;
    std::uint64_t selected_bytes = 0;
    for (const auto& item : header["views"]) {
        if (!item.is_array() || item.size() != 2 || !item[0].is_string() || !item[1].is_array()) return {};
        std::vector<std::int64_t> shape;
        for (const auto& dimension : item[1]) {
            if (!dimension.is_number_integer()) return {};
            shape.push_back(dimension.get<std::int64_t>());
        }
        std::uint64_t elements = 0, size = 0;
        if (check_shape(shape, DType::f32, &elements, &size) ||
            elements > frame.numel() - offset) return {};
        if (role == item[0].get_ref<const std::string&>()) {
            if (selected) return {};
            selected = {offset, std::move(shape)};
            selected_bytes = size;
        }
        offset += elements;
    }
    if (!selected) return {};
    const auto* begin = frame.data() + selected->first * sizeof(float);
    TensorResult tensor = TensorData::from_bytes(
        DType::f32, std::move(selected->second), std::vector<std::uint8_t>(begin, begin + selected_bytes));
    if (tensor.error) return {};
    return {std::move(tensor.tensor), id, std::move(parent), step};
}

}  // namespace caliper_builder
