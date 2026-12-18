#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_host {
class MetricsStore;
}  // namespace caliper_host

namespace caliper_alive {

struct LossSample {
    std::int64_t step = 0;
    float value = 0.0f;
};

struct SparklineVertex {
    float norm_x = 0.0f;
    float norm_y = 0.0f;
    std::int64_t step = 0;
    float value = 0.0f;
    bool segment_break = false;
};

struct SparklineModel {
    std::string tag;
    bool has_data = false;
    std::size_t finite_count = 0;
    std::int64_t min_step = 0;
    std::int64_t latest_step = 0;
    float min_value = 0.0f;
    float max_value = 0.0f;
    float latest_value = 0.0f;
    std::vector<SparklineVertex> vertices;
    std::string readout_text;
    std::string tooltip_text;
};

std::optional<std::string> select_loss_tag(const std::vector<std::string>& tags);

SparklineModel build_run_sparkline(std::string_view tag,
                                   const float* values,
                                   const std::int64_t* steps_or_null,
                                   std::size_t count,
                                   std::size_t max_columns = 96);

SparklineModel build_run_sparkline(std::string_view tag,
                                   const std::vector<LossSample>& samples,
                                   std::size_t max_columns = 96);

SparklineModel build_run_sparkline_from_store(caliper_host::MetricsStore& store,
                                              std::uint64_t run_id,
                                              std::size_t max_columns = 96);

SparklineModel build_run_sparkline_from_store(caliper_host::MetricsStore& store,
                                              std::string_view run_id,
                                              std::size_t max_columns = 96);

}  // namespace caliper_alive
