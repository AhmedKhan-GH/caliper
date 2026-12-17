// frame_log.h: CALIPER_FRAME_LOG=<file>, an opt-in log of the app's frames, for a person who
// sees the visible app stall and wants to record it. Each frame appends one tab-separated line
// (the header line names the columns); the log stops after kMaxLines lines, and a buffered stream
// is flushed every kFlushLines lines and at the end. Unset, the app opens no file and measures
// nothing for it. Frame thread only.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace caliper_host {

class FrameLog {
public:
    static constexpr int kMaxLines = 20000;
    static constexpr int kFlushLines = 60;

    FrameLog() = default;
    FrameLog(const FrameLog&) = delete;
    FrameLog& operator=(const FrameLog&) = delete;
    ~FrameLog() { close(); }

    // Opens the file that `path` names, for appending, and writes the header; false when it
    // cannot. An empty path leaves the log off.
    bool open(const std::string& path, const char* header) {
        close();
        if (path.empty()) return false;
        file_ = std::fopen(path.c_str(), "a");
        if (!file_) return false;
        t0_ = std::chrono::steady_clock::now();
        std::fprintf(file_, "%s\n", header);
        return true;
    }
    bool on() const { return file_ != nullptr; }
    // Milliseconds of the monotonic clock since open().
    double now_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
    }
    // Appends one line (without its newline); after kMaxLines lines the log says so and closes.
    void line(const std::string& text, bool flush = false) {
        if (!file_) return;
        std::fputs(text.c_str(), file_);
        std::fputc('\n', file_);
        if (++lines_ % kFlushLines == 0 || flush) std::fflush(file_);
        if (lines_ >= kMaxLines) {
            std::fprintf(file_, "# the log stops after %d frames\n", kMaxLines);
            close();
        }
    }

    // The hidden pen log references the exact float32 bytes it read from
    // each replay. Reuse a slot's last offset only for byte-identical data.
    std::optional<long> sample(const std::string& path, const std::string& slot,
                               const std::uint8_t* data, std::size_t bytes) {
        if (!file_ || !data || !bytes || bytes % sizeof(float)) return {};
        auto& last = samples_[slot];
        if (last.bytes.size() == bytes && std::memcmp(last.bytes.data(), data, bytes) == 0)
            return last.offset;
        if (!values_) values_ = std::fopen(path.c_str(), "wbx");
        if (!values_) return {};
        const auto offset = std::ftell(values_);
        if (offset < 0 || std::fwrite(data, 1, bytes, values_) != bytes || std::fflush(values_)) return {};
        last.bytes.assign(data, data + bytes);
        last.offset = offset;
        return offset;
    }

    void close() {
        if (file_) std::fclose(file_);
        if (values_) std::fclose(values_);
        values_ = nullptr;
        samples_.clear();
        file_ = nullptr;
    }

private:
    std::FILE* file_ = nullptr;
    std::FILE* values_ = nullptr;
    struct Sample {
        std::vector<std::uint8_t> bytes;
        long offset = 0;
    };
    std::map<std::string, Sample> samples_;
    std::chrono::steady_clock::time_point t0_{};
    int lines_ = 0;
};

}  // namespace caliper_host
