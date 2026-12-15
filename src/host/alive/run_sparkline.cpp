#include "alive/run_sparkline.h"

#include "metrics_store.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>

namespace caliper_alive {

namespace {

constexpr const char* kDotSep = " \xC2\xB7 ";

std::string to_lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

std::string_view strip_live_prefix(std::string_view tag) {
    if (starts_with(tag, "live:")) return tag.substr(5);
    return tag;
}

bool is_eval_or_val_tag(std::string_view lower) {
    static constexpr std::string_view kEvalPrefixes[] = {
        "val/", "val_", "valid/", "valid_", "validation/", "validation_",
        "eval/", "eval_", "test/", "test_",
    };
    for (std::string_view prefix : kEvalPrefixes) {
        if (starts_with(lower, prefix)) return true;
    }
    static constexpr std::string_view kEvalSegments[] = {
        "/val/", "/val_", "/valid/", "/valid_", "/validation/", "/validation_",
        "/eval/", "/eval_", "/test/", "/test_",
    };
    for (std::string_view seg : kEvalSegments) {
        if (lower.find(seg) != std::string_view::npos) return true;
    }
    return false;
}

// Lower rank means higher preference; -1 means not a loss tag.
int loss_tag_rank(std::string_view raw_tag) {
    const std::string_view stripped = strip_live_prefix(raw_tag);
    if (stripped.empty()) return -1;

    if (stripped == "loss") return 0;
    if (stripped == "train/loss") return 1;
    if (stripped == "train_loss") return 2;
    if (stripped == "training_loss") return 3;

    const std::string lower = to_lower_ascii(stripped);
    if (lower == "loss") return 4;
    if (lower == "train/loss") return 5;
    if (lower == "train_loss") return 6;
    if (lower == "training_loss" || lower == "training/loss") return 7;

    const bool has_delim_suffix = ends_with(lower, "/loss") || ends_with(lower, "_loss");
    const bool has_plain_suffix = ends_with(lower, "loss");
    if (!has_delim_suffix && !has_plain_suffix) return -1;

    if (!is_eval_or_val_tag(lower)) {
        return has_delim_suffix ? 8 : 9;
    }
    return has_delim_suffix ? 10 : 11;
}

std::string format_loss_value(float v) {
    char buf[64];
    const double av = std::fabs(static_cast<double>(v));
    if (av == 0.0) {
        return "0.000";
    }
    if (av < 1e-3 || av >= 1e5) {
        std::snprintf(buf, sizeof(buf), "%.2e", static_cast<double>(v));
    } else if (av < 10.0) {
        std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(v));
    } else if (av < 100.0) {
        std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(v));
    }
    return buf;
}

std::int64_t step_at(const std::int64_t* steps_or_null, std::size_t index) {
    if (!steps_or_null) return static_cast<std::int64_t>(index);
    const std::int64_t raw = steps_or_null[index];
    if (raw == std::numeric_limits<std::int64_t>::min()) {
        return static_cast<std::int64_t>(index);
    }
    return raw;
}

std::optional<std::uint64_t> parse_positive_u64(std::string_view text) {
    if (text.empty()) return std::nullopt;
    std::uint64_t out = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return std::nullopt;
        const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
        if (out > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
            return std::nullopt;
        }
        out = out * 10ULL + digit;
    }
    return out > 0 ? std::optional<std::uint64_t>(out) : std::nullopt;
}

}  // namespace

std::optional<std::string> select_loss_tag(const std::vector<std::string>& tags) {
    int best_rank = std::numeric_limits<int>::max();
    std::size_t best_index = tags.size();

    for (std::size_t i = 0; i < tags.size(); ++i) {
        const int rank = loss_tag_rank(tags[i]);
        if (rank < 0) continue;
        if (rank < best_rank ||
            (rank == best_rank && best_index < tags.size() && tags[i].size() < tags[best_index].size())) {
            best_rank = rank;
            best_index = i;
        }
    }

    if (best_index >= tags.size()) return std::nullopt;
    return tags[best_index];
}

SparklineModel build_run_sparkline(std::string_view tag,
                                   const float* values,
                                   const std::int64_t* steps_or_null,
                                   std::size_t count,
                                   std::size_t max_columns) {
    SparklineModel model;
    model.tag = std::string(tag);
    if (!values || count == 0) return model;
    if (max_columns == 0) max_columns = 1;

    std::size_t finite_count = 0;
    std::size_t last_finite_idx = 0;
    float min_value = std::numeric_limits<float>::infinity();
    float max_value = -std::numeric_limits<float>::infinity();
    float latest_value = 0.0f;
    std::int64_t min_step = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_step = std::numeric_limits<std::int64_t>::min();
    std::int64_t latest_step = 0;

    for (std::size_t i = 0; i < count; ++i) {
        const float v = values[i];
        if (!std::isfinite(v)) continue;
        const std::int64_t s = step_at(steps_or_null, i);
        if (finite_count == 0) {
            min_value = v;
            max_value = v;
            min_step = s;
            max_step = s;
        } else {
            if (v < min_value) min_value = v;
            if (v > max_value) max_value = v;
            if (s < min_step) min_step = s;
            if (s > max_step) max_step = s;
        }
        last_finite_idx = i;
        latest_step = s;
        latest_value = v;
        ++finite_count;
    }

    if (finite_count == 0) return model;

    model.has_data = true;
    model.finite_count = finite_count;
    model.min_step = min_step;
    model.latest_step = latest_step;
    model.min_value = min_value;
    model.max_value = max_value;
    model.latest_value = latest_value;

    const double step_span = static_cast<double>(max_step) - static_cast<double>(min_step);
    const double val_span = static_cast<double>(max_value) - static_cast<double>(min_value);
    const bool has_step_span = std::isfinite(step_span) && step_span > 0.0;
    const bool has_val_span = std::isfinite(val_span) && val_span > 0.0;

    auto make_vertex = [&](std::size_t idx, bool segment_break) -> SparklineVertex {
        const std::int64_t s = step_at(steps_or_null, idx);
        const float v = values[idx];
        SparklineVertex vtx;
        if (has_step_span) {
            const double nx = (static_cast<double>(s) - static_cast<double>(min_step)) / step_span;
            vtx.norm_x = std::clamp(static_cast<float>(nx), 0.0f, 1.0f);
        } else if (count > 1) {
            const double nx = static_cast<double>(idx) / static_cast<double>(count - 1);
            vtx.norm_x = std::clamp(static_cast<float>(nx), 0.0f, 1.0f);
        } else {
            vtx.norm_x = 0.5f;
        }
        if (has_val_span) {
            const double ny = (static_cast<double>(v) - static_cast<double>(min_value)) / val_span;
            vtx.norm_y = std::clamp(static_cast<float>(ny), 0.0f, 1.0f);
        } else {
            vtx.norm_y = 0.5f;
        }
        vtx.step = s;
        vtx.value = v;
        vtx.segment_break = segment_break;
        return vtx;
    };

    if (count <= max_columns) {
        model.vertices.reserve(finite_count);
        bool pending_break = false;
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(values[i])) {
                if (!model.vertices.empty()) pending_break = true;
                continue;
            }
            model.vertices.push_back(make_vertex(i, !model.vertices.empty() && pending_break));
            pending_break = false;
        }
    } else {
        model.vertices.reserve(max_columns * 2 + 1);
        bool pending_break = false;
        bool has_emitted = false;
        std::size_t last_emitted_idx = 0;
        const double denom = static_cast<double>(max_columns);
        for (std::size_t b = 0; b < max_columns; ++b) {
            const std::size_t start = std::min(
                count, static_cast<std::size_t>((static_cast<double>(b) * static_cast<double>(count)) / denom));
            const std::size_t end = std::min(
                count, static_cast<std::size_t>((static_cast<double>(b + 1) * static_cast<double>(count)) / denom));
            if (start >= end) continue;

            bool found_finite = false;
            bool nonfinite_before_first = false;
            std::size_t min_idx = start;
            std::size_t max_idx = start;
            for (std::size_t i = start; i < end; ++i) {
                const float v = values[i];
                if (!std::isfinite(v)) {
                    if (!found_finite) nonfinite_before_first = true;
                    continue;
                }
                if (!found_finite) {
                    found_finite = true;
                    min_idx = i;
                    max_idx = i;
                } else {
                    if (v < values[min_idx]) min_idx = i;
                    if (v > values[max_idx]) max_idx = i;
                }
            }

            if (!found_finite) {
                if (!model.vertices.empty()) pending_break = true;
                continue;
            }

            const std::size_t first_idx = std::min(min_idx, max_idx);
            const std::size_t second_idx = std::max(min_idx, max_idx);

            bool nonfinite_before_emit = nonfinite_before_first;
            for (std::size_t i = start; i < first_idx && !nonfinite_before_emit; ++i) {
                if (!std::isfinite(values[i])) nonfinite_before_emit = true;
            }
            const bool first_break = !model.vertices.empty() && (pending_break || nonfinite_before_emit);
            model.vertices.push_back(make_vertex(first_idx, first_break));
            has_emitted = true;
            last_emitted_idx = first_idx;
            pending_break = false;

            if (second_idx != first_idx) {
                bool nonfinite_between = false;
                for (std::size_t i = first_idx + 1; i < second_idx; ++i) {
                    if (!std::isfinite(values[i])) {
                        nonfinite_between = true;
                        break;
                    }
                }
                model.vertices.push_back(make_vertex(second_idx, nonfinite_between));
                last_emitted_idx = second_idx;
            }

            for (std::size_t i = second_idx + 1; i < end; ++i) {
                if (!std::isfinite(values[i])) {
                    pending_break = true;
                    break;
                }
            }
        }

        if (!has_emitted || last_emitted_idx < last_finite_idx) {
            bool break_before_last = false;
            if (has_emitted) {
                for (std::size_t i = last_emitted_idx + 1; i < last_finite_idx; ++i) {
                    if (!std::isfinite(values[i])) {
                        break_before_last = true;
                        break;
                    }
                }
            }
            model.vertices.push_back(make_vertex(last_finite_idx, break_before_last));
        }
    }

    const std::string latest_str = format_loss_value(model.latest_value);
    const std::string min_str = format_loss_value(model.min_value);
    model.readout_text = "Loss " + latest_str;
    if (!model.tag.empty()) {
        model.tooltip_text = "Loss (" + model.tag + ")" + kDotSep + "step " +
                             std::to_string(model.latest_step) + kDotSep + "current " + latest_str +
                             kDotSep + "min " + min_str;
    } else {
        model.tooltip_text = "Loss" + std::string(kDotSep) + "step " +
                             std::to_string(model.latest_step) + kDotSep + "current " + latest_str +
                             kDotSep + "min " + min_str;
    }

    return model;
}

SparklineModel build_run_sparkline(std::string_view tag,
                                   const std::vector<LossSample>& samples,
                                   std::size_t max_columns) {
    if (samples.empty()) {
        SparklineModel model;
        model.tag = std::string(tag);
        return model;
    }
    std::vector<float> values;
    std::vector<std::int64_t> steps;
    values.reserve(samples.size());
    steps.reserve(samples.size());
    for (const LossSample& sample : samples) {
        values.push_back(sample.value);
        steps.push_back(sample.step);
    }
    return build_run_sparkline(tag, values.data(), steps.data(), samples.size(), max_columns);
}

SparklineModel build_run_sparkline_from_store(caliper_host::MetricsStore& store,
                                              std::uint64_t run_id,
                                              std::size_t max_columns) {
    if (run_id == 0) return {};
    const std::vector<std::string> tags = store.scalar_tags(run_id);
    const std::optional<std::string> chosen = select_loss_tag(tags);
    if (!chosen) return {};

    const std::vector<std::pair<std::int64_t, double>> rows = store.scalars(run_id, *chosen);
    if (rows.empty()) {
        SparklineModel model;
        model.tag = *chosen;
        return model;
    }

    std::vector<float> values;
    std::vector<std::int64_t> steps;
    values.reserve(rows.size());
    steps.reserve(rows.size());
    for (const auto& row : rows) {
        steps.push_back(row.first);
        values.push_back(static_cast<float>(row.second));
    }
    return build_run_sparkline(*chosen, values.data(), steps.data(), rows.size(), max_columns);
}

SparklineModel build_run_sparkline_from_store(caliper_host::MetricsStore& store,
                                              std::string_view run_id,
                                              std::size_t max_columns) {
    if (run_id.empty()) return {};

    const std::vector<caliper_host::RunInfo> runs = store.runs();
    for (auto it = runs.rbegin(); it != runs.rend(); ++it) {
        if (it->name == run_id) {
            return build_run_sparkline_from_store(store, it->id, max_columns);
        }
    }

    const std::optional<std::uint64_t> parsed = parse_positive_u64(run_id);
    if (parsed) {
        return build_run_sparkline_from_store(store, *parsed, max_columns);
    }
    return {};
}

}  // namespace caliper_alive
