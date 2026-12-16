#pragma once

#include <caliper_builder/session/history.h>

namespace caliper_builder {

// The native pair owner validates packed frames outside the history lock.
// A scores ring with an empty list still requires a receipt for every new pair.
struct AcceptedEvaluations {
    struct Lane {
        std::string catalog;
        std::size_t depth = 0;
    };
    struct Record {
        std::int64_t full_step, scores_step;
        std::string full_id, scores_id;
        TensorData full, scores;
        // Combined roles share one publication and one raw retention limit.
        bool combined() const { return full_id == scores_id; }
    };
    Lane full, scores;
    std::vector<Record> records;

    void replace(Record record);
    const Record* at(std::int64_t cursor) const;

    bool claim(StepHistorySource& history, const std::string& run);
    void accept(StepHistorySource& history, const std::string& run, Record record) const;

    struct Selection {
        std::string full, scores;
        std::optional<Record> pair;
    };
    // No selection means that this catalog still uses raw history.
    static std::optional<Selection> select(const StepHistorySource& history, const std::string& catalog,
                                           std::int64_t cursor);
};

}  // namespace caliper_builder
