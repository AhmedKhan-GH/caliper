#pragma once

#include "audio/audio_gate.h"
#include "ui_piece/ui_vm.h"

#include <array>
#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace caliper_ui {

// Like V8's in-memory code cache, match the full source after the hash lookup.
// A load keeps the bytecode alive even if another worker evicts the entry.
class UiBytecodeCache {
public:
    std::shared_ptr<const std::string> load(
        std::string_view source,
        std::size_t max_source_bytes,
        std::string_view piece,
        UiDiagnostic& diagnostic) {
        const bool cacheable = source.size() <= limits::kSourceBytesMax &&
            (max_source_bytes == 0 || source.size() <= max_source_bytes);
        const bool audio = cacheable && caliper_audio::enabled();
        if (cacheable) {
            const std::lock_guard lock(mutex_);
            auto& index = indexes_[audio];
            const auto found = index.find(source);
            if (found != index.end()) {
                lru_.splice(lru_.begin(), lru_, found->second);
                diagnostic = {};
                return found->second->bytecode;
            }
        }

        // The frontend has its own lock. A miss must not block unrelated hits.
        auto checked = check_and_compile_ui_piece(source, max_source_bytes, piece);
        if (!checked.ok()) {
            diagnostic = std::move(checked.diagnostic);
            return {};
        }

        auto bytecode = std::make_shared<const std::string>(std::move(checked.bytecode));
        if (cacheable && audio == caliper_audio::enabled())
            bytecode = remember(source, audio, std::move(bytecode));
        diagnostic = {};
        return bytecode;
    }

private:
    static constexpr std::size_t kCapacity = 128;  // Python functools.lru_cache default.

    struct Entry {
        std::string source;
        bool audio;
        std::shared_ptr<const std::string> bytecode;
    };

    using EntryList = std::list<Entry>;
    using Index = std::unordered_map<std::string_view, EntryList::iterator>;

    std::shared_ptr<const std::string> remember(
        std::string_view source, bool audio, std::shared_ptr<const std::string> bytecode) {
        // Splice the new node into the LRU only after the index accepts it.
        EntryList pending;
        pending.push_front({std::string(source), audio, std::move(bytecode)});

        const std::lock_guard lock(mutex_);
        const auto [it, inserted] = indexes_[audio].try_emplace(pending.front().source, pending.begin());
        lru_.splice(lru_.begin(), inserted ? pending : lru_, it->second);

        if (lru_.size() > kCapacity) {
            const auto& oldest = lru_.back();
            indexes_[oldest.audio].erase(oldest.source);
            lru_.pop_back();
        }
        return it->second->bytecode;
    }

    std::mutex mutex_;
    EntryList lru_;
    // Each audio mode has its own index. Erase views before their list nodes.
    std::array<Index, 2> indexes_;
};

}  // namespace caliper_ui
