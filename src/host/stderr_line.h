// stderr_line.h: one standard error line per call, for the app and its session worker.
//
// The app's main thread, the session worker and the API threads all write log lines to standard error.
// A std::cerr statement with several << calls writes the stream state and the pieces one at a time, which
// is a data race on the stream and lets one line cut into another. write_stderr_line() sends the whole line
// (with its newline) in one fwrite under one mutex, and touches no std::cerr state. StderrLine builds a
// line from << pieces as std::cerr would and writes it when the statement ends:
//   caliper_host::StderrLine() << "[live] " << what << ": " << path;
#pragma once

#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>

namespace caliper_host {

inline void write_stderr_line(const std::string& line) {
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    const std::string out = line + "\n";
    std::fwrite(out.data(), 1, out.size(), stderr);
    std::fflush(stderr);
}

class StderrLine {
public:
    StderrLine() = default;
    StderrLine(const StderrLine&) = delete;
    StderrLine& operator=(const StderrLine&) = delete;
    template <class T>
    StderrLine& operator<<(const T& value) {
        text_ << value;
        return *this;
    }
    ~StderrLine() { write_stderr_line(text_.str()); }

private:
    std::ostringstream text_;
};

}  // namespace caliper_host
