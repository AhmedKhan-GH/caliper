// The long-test notice of every doctest binary. Include it in one source file of each
// test binary, next to its doctest main. tests/gpu_skip.h includes it for the GPU mains.
// After 60 seconds in one test case, the listener prints the name of the case and the
// stacks of its threads. The test continues.
#pragma once

#include <doctest/doctest.h>

#include "test_thread_stacks.h"

#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <string>
#include <thread>

namespace {

// Rust libtest, library/test/src/time.rs, TEST_WARN_TIMEOUT_S.
constexpr auto kNoticeInterval = std::chrono::seconds(60);

class LongTestNotice final : public doctest::IReporter {
public:
    explicit LongTestNotice(const doctest::ContextOptions&) {}
    ~LongTestNotice() override { disarm(); }

    void test_case_start(const doctest::TestCaseData& test) override {
        const auto notice_at = std::chrono::steady_clock::now() + kNoticeInterval;
        try {
            pending_ = true;
            observer_ = std::thread([this, notice_at, name = std::string(test.m_name)] {
                {
                    std::unique_lock lock(mutex_);
                    if (changed_.wait_until(lock, notice_at, [this] { return !pending_; })) return;
                    pending_ = false;
                }
                // The observer owns the name and has no more access to the listener.
                caliper_test::report_thread_stacks(name);
            });
        } catch (const std::exception&) {
            // The test still runs if the observer cannot start.
        }
    }

    void test_case_end(const doctest::CurrentTestCaseStats& stats) override {
        // Doctest also calls this hook from its fatal signal handler.
        if (!(stats.failure_flags & doctest::TestCaseFailureReason::Crash)) disarm();
    }

    void test_case_reenter(const doctest::TestCaseData&) override {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}

private:
    void disarm() {
        if (!observer_.joinable()) return;

        bool canceled;
        {
            std::lock_guard lock(mutex_);
            canceled = pending_;
            pending_ = false;
        }
        if (canceled) {
            changed_.notify_one();
            observer_.join();
        } else {
            // Case completion does not wait for diagnostic output or tool exit.
            observer_.detach();
        }
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    bool pending_ = false;
    std::thread observer_;
};

DOCTEST_REGISTER_LISTENER("long_test_notice", 0, LongTestNotice);

} // namespace
