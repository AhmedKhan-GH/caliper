// The live session protocol through the real client and reader, without an app.
#define DOCTEST_CONFIG_IMPLEMENT
#include "gpu_skip.h"
#include "test_long_notice.h"

#include "live/live_metal.h"
#include "live/live_shm.h"
#include "live/live_source.h"
#ifdef __linux__
#include "live/live_cuda.h"
#endif

#ifdef CALIPER_TEST_LIVE_CUDA
#include "renderer/cuda_driver.h"

#include <cuda_runtime_api.h>
#include <chrono>
#include <deque>
#include <map>
#include <optional>
#include <string_view>

bool prepare_digest();
bool launch_digest(cudaStream_t, const void*, size_t, uint64_t*);
#endif

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <thread>
#include <utility>

#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <crt_externs.h>
#else
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

using namespace caliper_live;

#ifdef __linux__
static bool fail_reservation = false;
enum class Interrupt { None, BeforeControl, AfterView };
static Interrupt interrupt = Interrupt::None;
extern "C" int __real_posix_fallocate(int, off_t, off_t);
extern "C" int __wrap_posix_fallocate(int fd, off_t offset, off_t len) {
    if (std::exchange(fail_reservation, false)) return ENOSPC;
    if (interrupt == Interrupt::BeforeControl) raise(SIGKILL);
    const int result = __real_posix_fallocate(fd, offset, len);
    if (!result && interrupt == Interrupt::AfterView) raise(SIGKILL);
    return result;
}
#endif

namespace {

const char* test_program = nullptr;
using Client = std::unique_ptr<CaliperLiveClient, decltype(&caliper_live_client_close)>;

struct Session {
    std::string root;
    std::string token;

    Session() {
        std::string path = (std::filesystem::temp_directory_path() / "caliper-live-posix-XXXXXX").string();
        REQUIRE(mkdtemp(path.data()) != nullptr);
        root = path;
        token = "a2-" + std::to_string(getpid()) + "-" + path.substr(path.size() - 6);
    }

    ~Session() {
        caliper_live_list_sessions_in(root.c_str(), nullptr, 0);
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};

Client open_client(const char* root, const char* token) {
    CaliperLiveClientDesc desc{};
    desc.struct_size = sizeof desc;
    desc.data_dir = root;
    desc.session = token;
    return Client(caliper_live_client_open(&desc), caliper_live_client_close);
}

CaliperLiveViewDesc points(int64_t count) {
    CaliperLiveViewDesc d{};
    d.struct_size = sizeof d;
    d.name = "points";
    d.kind = CALIPER_LIVE_KIND_POINTS;
    d.dtype = CALIPER_DT_F32;
    d.ndim = 2;
    d.shape[0] = count;
    d.shape[1] = 3;
    d.aux_count = count;
    return d;
}

CaliperLiveSegmentInfo info(CaliperLiveSegment* segment) {
    CaliperLiveSegmentInfo i{};
    i.struct_size = sizeof i;
    caliper_live_segment_info(segment, &i);
    return i;
}

float* region(void* base, uint64_t offset) {
    return reinterpret_cast<float*>(static_cast<char*>(base) + offset);
}

bool publish(CaliperLiveSegment* segment, float value, uint64_t series_total = 0) {
    const int slot = caliper_live_segment_acquire(segment, nullptr);
    if (slot < 0) return false;
    const auto i = info(segment);
    if (i.viewer_reading_slot == (uint32_t)slot || i.viewer_prev_slot == (uint32_t)slot) return false;
    std::fill_n(region(i.host_ptr, i.slot_offset[slot]), i.payload_bytes / sizeof(float), value);
    if (i.aux_bytes)
        std::fill_n(region(i.host_ptr, i.aux_offset[slot]), i.aux_bytes / sizeof(float), value + 1);
    auto* stats = region(i.host_ptr, i.stats_offset[slot]);
    stats[0] = stats[1] = value;
    CaliperLivePublish p{};
    p.struct_size = sizeof p;
    p.stamp_ns = caliper_live_now_ns();
    p.series_total = series_total;
    if (i.kind == CALIPER_LIVE_KIND_POINTS) p.points_dims = 3;
    return caliper_live_segment_publish(segment, slot, &p) == 1;
}

bool transfer(int fd, char* byte, bool send) {
    ssize_t n;
    do { n = send ? write(fd, byte, 1) : read(fd, byte, 1); } while (n < 0 && errno == EINTR);
    return n == 1;
}

int producer(const char* root, const char* token) {
#ifdef __linux__
    if (prctl(PR_SET_NAME, "train ) ( test", 0, 0, 0)) return 1;
#endif
    auto client = open_client(root, token);
    if (!client) return 1;
    auto d = points(2);
    auto* view = caliper_live_client_add_view(client.get(), &d);
    d.name = "series";
    d.kind = CALIPER_LIVE_KIND_SERIES;
    d.ndim = 1;
    d.shape[0] = 4;
    d.aux_count = 0;
    auto* series = caliper_live_client_add_view(client.get(), &d);
    if (!view || !series || !publish(view, 11) || !publish(series, 3, 4)) return 1;
    char reply = '!';
    char command;
    if (!transfer(STDOUT_FILENO, &reply, true)) return 1;
    while (transfer(STDIN_FILENO, &command, false)) {
#ifdef __linux__
        if (command == 'f' || command == 'c') {
            // 'c' makes a child without the fork handlers, so it keeps the
            // producer's open file descriptions and their locks.
            const pid_t worker = command == 'f' ? fork() : (pid_t)syscall(SYS_clone, SIGCHLD, 0, 0, 0, 0);
            if (worker < 0) return 1;
            if (worker > 0) _exit(0);
            // Keep the inherited descriptors open until the test releases us.
            if (!transfer(STDOUT_FILENO, &reply, true)) _exit(1);
            transfer(STDIN_FILENO, &command, false);
            client.reset();
            _exit(0);
        }
#endif
        if (command == 'q') return caliper_live_client_attached(client.get()) ? 1 : 0;
#ifdef __linux__
        if (command == 'v') {   // a second process must not be admitted as a reader
            std::string error;
            if (open_shm_source(token, nullptr, &error, nullptr)) return 1;
        }
#endif
        if (command == 'p' && (!caliper_live_client_attached(client.get()) || !publish(view, 22))) return 1;
        if (command == 'r') {
            caliper_live_segment_retain(view);
            const auto old = info(view);
            const bool ok = caliper_live_client_remove_view(client.get(), view) &&
                            *region(old.host_ptr, old.slot_offset[old.published_slot]) == 22;
            caliper_live_segment_release(view);
            if (!ok) return 1;
            d = points(3);
            view = caliper_live_client_add_view(client.get(), &d);
            if (!view || !publish(view, 33)) return 1;
        }
        if (!transfer(STDOUT_FILENO, &reply, true)) return 1;
    }
    return 1;
}

struct Producer {
    explicit Producer(const Session& session) {
        int channels[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, channels) == 0);
        fd = channels[0];
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addclose(&actions, channels[0]);
        posix_spawn_file_actions_adddup2(&actions, channels[1], STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&actions, channels[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, channels[1]);
        const char* args[] = {test_program, "--produce", session.root.c_str(), session.token.c_str(), nullptr};
#ifdef __APPLE__
        char** environment = *_NSGetEnviron();
#else
        char** environment = environ;
#endif
        const int rc = posix_spawnp(&pid, test_program, &actions, nullptr,
                                    const_cast<char* const*>(args), environment);
        posix_spawn_file_actions_destroy(&actions);
        close(channels[1]);
        if (rc != 0) close(fd);
        REQUIRE(rc == 0);
    }

    ~Producer() {
        if (pid > 0) {
            kill(pid, SIGKILL);
            finish();
        }
        close(fd);
    }

    void expect_reply() {
        char reply = 0;
        REQUIRE(transfer(fd, &reply, false));
        REQUIRE(reply == '!');
    }

    void send(char command) { REQUIRE(transfer(fd, &command, true)); }

    int finish() {
        int status = 0;
        pid_t reaped;
        do { reaped = waitpid(pid, &status, 0); } while (reaped < 0 && errno == EINTR);
        pid = -1;
        return reaped < 0 ? -1 : status;
    }

    int fd = -1;
    pid_t pid = -1;
};

std::shared_ptr<void> reader_device() {
#ifdef __APPLE__
    if (!caliper_test::force_no_gpu()) return retain_metal_device(nullptr);
#endif
    return {};
}

std::unique_ptr<Source> open_reader(const Session& test, void* device) {
    std::string error;
    auto reader = open_shm_source(test.token, device, &error, nullptr);
    REQUIRE_MESSAGE(reader, error);
    return reader;
}

std::string published_record(const Session& test) {
    CaliperLiveSessionInfo entry{};
    entry.struct_size = sizeof entry;
    REQUIRE(caliper_live_list_sessions_in(test.root.c_str(), &entry, 1) == 1);
    REQUIRE(entry.session == test.token);
    return entry.path;
}

bool shm_exists(const std::string& name) {
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) return false;
    close(fd);
    return true;
}

#ifdef CALIPER_TEST_LIVE_CUDA
// The same hang guard as READER_GUARD_S of python/tests/test_live_session.py.
constexpr auto kHangGuard = std::chrono::seconds(10);

uint64_t fnv1a(const void* data, size_t bytes) {
    uint64_t hash = 14695981039346656037ULL;  // FNV-1a 64-bit offset basis, as in the kernel
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 1099511628211ULL;
    return hash;
}

// One CUDA read held behind a host function on the reader stream. The producer
// and other readers can act before the kernels read the slot. The gate opens
// on release(), on destruction, or at the hang guard, so no failure blocks the
// stream. Each kernel returns the address it read and the digest of its span.
struct HeldRead {
    CudaSlot slot;
    uint64_t results[3][2] = {};
    uint64_t cpu[3] = {};
    std::promise<void> gate;
    std::shared_future<void> opened = gate.get_future().share();
    std::atomic<bool> expired{false};
    bool released = false;
    std::unique_ptr<CudaRead> work;   // the last member: it drains before the gate goes

    ~HeldRead() { release(); }

    void release() {
        if (!std::exchange(released, true)) gate.set_value();
    }

    bool submit(const CudaSlot& input, void* stream) {
        slot = input;
        auto queue = static_cast<cudaStream_t>(stream);
        // The host function only waits for the gate. No CUDA call or timed
        // kernel decides when the read can start.
        auto hold = [](void* p) {
            auto* read = static_cast<HeldRead*>(p);
            if (read->opened.wait_for(kHangGuard) != std::future_status::ready) read->expired = true;
        };
        if (cudaLaunchHostFunc(queue, hold, this) != cudaSuccess) return false;
        size_t i = 0;
        for (auto span : {slot.payload, slot.aux, slot.stats}) {
            if (!launch_digest(queue, span.data, span.bytes, results[i++])) {
                release();
                return false;
            }
        }
        return true;
    }

    // Open the gate and wait for the kernels. Each kernel must have read the
    // reader's own address. The digests stay for the caller to compare.
    bool finish() {
        if (work->poll() != ReadStatus::Pending) return false;
        release();
        if (!work->wait() || work->poll() != ReadStatus::Complete || expired) return false;
        size_t i = 0;
        for (auto span : {slot.payload, slot.aux, slot.stats}) {
            if (results[i][0] != reinterpret_cast<uintptr_t>(span.data)) return false;
            cpu[i++] = fnv1a(span.data, span.bytes);
        }
        return true;
    }
};

// Use the same session and request pipe as the CPU fixture. Each view request
// holds a read. The producer can now turn the ring or unlink the view before
// "finish" lets the GPU access the pages. Only digests cross the pipe.
int cuda_session(const char* token, const char* file, int ordinal) {
    cudaStream_t stream = nullptr;
    int device = -1;
    if (cudaSetDevice(ordinal) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess ||
        device != ordinal || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        !prepare_digest()) return 1;
    std::string error;
    auto reader = open_cuda_source(token, file, &error);
    if (!reader) return 1;
    std::vector<SourceView> views;
    std::map<uint64_t, uint64_t> last;
    std::deque<HeldRead> held;
    reader->heartbeat();
    std::cout << "ready " << getpid() << ' ' << device << std::endl;
    std::string name;
    while (std::getline(std::cin, name) && !name.empty()) {
        if (name == "finish") {
            if (held.empty() || !held.front().finish()) std::_Exit(1);
            const auto& done = held.front();
            std::cout << done.slot.key << ' ' << done.slot.snapshot.seq;
            for (size_t i = 0; i < 3; ++i) std::cout << ' ' << done.cpu[i] << ' ' << done.results[i][1];
            held.pop_front();  // release the claim before the producer checks
            std::cout << std::endl;
        } else if (name == "detach") {
            reader.reset();
            views.clear();
            last.clear();
            std::cout << "detached" << std::endl;
        } else if (name == "attach") {
            reader = open_cuda_source(token, file, &error);
            std::cout << (reader ? "attached" : "refused") << std::endl;
        } else if (name == "alive") {
            reader->heartbeat();
            std::cout << reader->producer_alive() << std::endl;
        } else {
            reader->heartbeat();
            reader->sync(&views);
            std::optional<uint64_t> after;
            constexpr std::string_view prefix = "after ";
            if (name.rfind(prefix, 0) == 0) {
                const auto end = name.find(' ', prefix.size());
                after = std::stoull(name.substr(prefix.size(), end - prefix.size()));
                name.erase(0, end + 1);
            }
            const auto view = std::find_if(views.begin(), views.end(), [&](const auto& v) { return v.name == name; });
            if (view == views.end()) {
                std::cout << "missing" << std::endl;
                continue;
            }
            auto& next = held.emplace_back();
            next.work = read_cuda(*reader, view->key, after.value_or(last[view->key]), stream,
                [&](const CudaSlot& slot, void* queue) {
                    return slot.device == device && queue == stream && next.submit(slot, queue);
                });
            if (!next.work) {
                if (next.slot.key) std::_Exit(1);  // a launch or event failed
                held.pop_back();
                std::cout << "pending" << std::endl;
                continue;
            }
            if (next.work->poll() != ReadStatus::Pending) std::_Exit(1);
            const auto& slot = next.slot;
            const auto& snap = slot.snapshot;
            last[view->key] = snap.seq;
            std::cout << "held " << slot.key << ' ' << snap.seq << ' ' << snap.slot << ' '
                      << (uintptr_t)slot.context << ' ' << (uintptr_t)snap.host_base << ' ' << slot.segment_bytes;
            for (auto span : {slot.payload, slot.aux, slot.stats})
                std::cout << ' ' << (uintptr_t)span.data << ' ' << span.bytes;
            std::cout << std::endl;
        }
    }
    if (!held.empty()) std::_Exit(1);
    return cudaStreamDestroy(stream) == cudaSuccess ? 0 : 1;
}
#endif

#ifdef __linux__
// Drive the regular CPU reader from a separate Python producer. A line names
// a view. The reply is "pending", or metadata followed by the claimed bytes.
int read_session(const char* token) {
    std::string error;
    auto reader = open_shm_source(token, nullptr, &error, nullptr);
    if (!reader) {
        std::cerr << error << '\n';
        return 1;
    }
    std::vector<SourceView> views;
    std::string name;
    for (std::cout << "ready" << std::endl; std::getline(std::cin, name);) {
        if (name.empty()) return 0;
        reader->heartbeat();
        reader->sync(&views);
        const auto view = std::find_if(views.begin(), views.end(), [&](const auto& v) { return v.name == name; });
        Snapshot snap;
        if (view == views.end() || !reader->take(view->key, 0, &snap)) {
            std::cout << "pending" << std::endl;
            continue;
        }
        const auto* base = static_cast<const char*>(snap.host_base);
        size_t payload_bytes = dtype_bytes(snap.dtype);
        for (int d = 0; d < snap.ndim; ++d) payload_bytes *= static_cast<size_t>(snap.shape[d]);
        const auto aux_bytes = snap.aux_count * sizeof(float);
        const auto stats_bytes = snap.stats_count * sizeof(float);
        std::cout << snap.seq << ' ' << snap.slot << ' ' << payload_bytes << ' ' << aux_bytes << ' '
                  << stats_bytes << ' ' << snap.points_dims << ' ' << snap.label_count << ' '
                  << snap.series_total << ' ' << snap.copied_bytes << '\n';
        std::cout.write(base + snap.byte_offset, payload_bytes);
        if (aux_bytes) std::cout.write(base + snap.aux_offset, aux_bytes);
        if (stats_bytes) std::cout.write(reinterpret_cast<const char*>(snap.stats), stats_bytes);
        std::cout.flush();
        reader->release_prev(view->key);
    }
    return std::cout ? 0 : 1;
}
#endif

}  // namespace

TEST_CASE("live/posix: discovery, snapshots and claims across processes") {
    auto device = reader_device();
#ifdef __APPLE__
    if (!device) CALIPER_SKIP_NO_GPU("no Metal device for the live session reader");
#endif
    Session test;
    Producer child(test);
    child.expect_reply();
    CaliperLiveSessionInfo found{};
    found.struct_size = sizeof found;
    REQUIRE(caliper_live_list_sessions_in(test.root.c_str(), &found, 1) == 1);
    CHECK(found.pid == child.pid);
    CHECK(found.alive == 1);
    CHECK(found.view_count == 2);
    CHECK(found.compatible == 1);
    CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
    CHECK(found.start_unix_ms <= unix_ms());
    SessionFile record;
    REQUIRE(read_session_file(found.path, &record));
    CHECK(record.proc_start_us == proc_start_us(child.pid));
    CHECK(record.proc_start_us > 0);
#ifdef __linux__
    CHECK(record.boot == boot_id());
#endif
    auto reader = open_reader(test, device.get());
    CHECK(reader->start_unix_ms() == found.start_unix_ms);
#ifdef __linux__
    // The reader lock holds the session before the first poll. A second
    // process is refused, and discovery does not offer the session.
    child.send('v');
    child.expect_reply();
    std::vector<SessionEntry> listed;
    REQUIRE(list_sessions(test.root, &listed, nullptr));
    REQUIRE(listed.size() == 1);
    CHECK(session_state(listed[0]) == SessionState::Viewed);
    CHECK_FALSE(can_attach(listed[0]));
#endif
    reader->heartbeat();
    REQUIRE(caliper_live_list_sessions_in(test.root.c_str(), &found, 1) == 1);
    CHECK(found.viewer_pid == getpid());
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    REQUIRE(views.size() == 2);
    const auto points_key = views.at(0).key;
    Snapshot series;
    REQUIRE(reader->take(views.at(1).key, 0, &series));
    CHECK(series.series_total == 4);
    const auto* series_header = static_cast<const CaliperLiveSegmentHeader*>(series.host_base);
    CHECK(load_seqcst(&series_header->viewer_reading_slot) == CALIPER_LIVE_SLOT_NONE);

    Snapshot first;
    REQUIRE(reader->take(points_key, 0, &first));
    CHECK(first.seq == 1);
    CHECK(first.stamp_ns > 0);
    CHECK(first.stamp_ns <= caliper_live_now_ns());
    CHECK(first.byte_offset % page_size() == 0);
    CHECK(first.aux_offset % 256 == 0);
    CHECK(*region(first.host_base, first.byte_offset) == 11);
    CHECK(*region(first.host_base, first.aux_offset) == 12);
    CHECK(first.stats[0] == 11);
    auto* header = static_cast<const CaliperLiveSegmentHeader*>(first.host_base);
    CHECK(load_seqcst(&header->viewer_reading_slot) == first.slot);

    reader->heartbeat();
    child.send('p');
    child.expect_reply();
    Snapshot next;
    REQUIRE(reader->take(points_key, first.seq, &next));
    CHECK(next.seq == 2);
    CHECK(*region(next.host_base, next.byte_offset) == 22);
    CHECK(load_seqcst(&header->viewer_prev_slot) == first.slot);
    CHECK(*region(first.host_base, first.byte_offset) == 11);
    reader->release_prev(points_key);
    CHECK(load_seqcst(&header->viewer_prev_slot) == CALIPER_LIVE_SLOT_NONE);

    child.send('r');
    child.expect_reply();
    CHECK_FALSE(shm_exists(seg_name(test.token, points_key)));
    CHECK(*region(next.host_base, next.byte_offset) == 22);
#ifdef __APPLE__
    REQUIRE(next.mtl_buffer);
    std::unique_ptr<const void, decltype(&CFRelease)> keep(CFRetain(next.mtl_buffer), CFRelease);
#else
    CHECK(next.mtl_buffer == nullptr);
#endif
    REQUIRE(reader->sync(&views));
#ifdef __APPLE__
    CHECK(*region(next.host_base, next.byte_offset) == 22);
#endif
    const auto replaced = std::find_if(views.begin(), views.end(), [](const auto& v) { return v.name == "points"; });
    REQUIRE(replaced != views.end());
    CHECK(replaced->key != points_key);
    Snapshot newest;
    REQUIRE(reader->take(replaced->key, 0, &newest));
    CHECK(newest.shape[0] == 3);
    CHECK(*region(newest.host_base, newest.byte_offset) == 33);

    reader.reset();
    child.send('q');
    CHECK(child.finish() == 0);
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
}

TEST_CASE("live/posix: owner death unlinks names and keeps a reader's mapping") {
    auto device = reader_device();
#ifdef __APPLE__
    if (!device) CALIPER_SKIP_NO_GPU("no Metal device for the live session reader");
#endif
    Session test;
    Producer child(test);
    child.expect_reply();
    auto reader = open_reader(test, device.get());
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    Snapshot held;
    REQUIRE(reader->take(views.at(0).key, 0, &held));
    const auto stale_pid = child.pid;
    REQUIRE(kill(stale_pid, SIGKILL) == 0);
    const int status = child.finish();
    REQUIRE(status >= 0);
    CHECK(WIFSIGNALED(status));
    CHECK_FALSE(reader->producer_alive());
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
    CHECK_FALSE(shm_exists(seg_name(test.token, views.at(0).key)));
    CHECK(*region(held.host_base, held.byte_offset) == 11);

    auto replacement = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(replacement);
    auto d = points(2);
    REQUIRE(caliper_live_client_add_view(replacement.get(), &d));
    SessionFile stale;
    stale.pid = stale_pid;
    stale.protocol = CALIPER_LIVE_PROTOCOL_VERSION;
    stale.session = test.token;
    stale.segments = {ctl_name(test.token), seg_name(test.token, 1)};
    const auto path = sessions_dir(test.root) + "/" + std::to_string(stale_pid) + ".json";
    REQUIRE(write_session_file(path, stale, nullptr));
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 1);
#ifdef __linux__
    CHECK(std::filesystem::exists(path));   // legacy record without a matching control
#else
    CHECK_FALSE(std::filesystem::exists(path));
#endif
    CHECK(shm_exists(ctl_name(test.token)));
    CHECK(shm_exists(seg_name(test.token, 1)));

    const auto replacement_path = std::string(caliper_live_client_session_file(replacement.get()));
    SessionFile reused;
    REQUIRE(read_session_file(replacement_path, &reused));
    ++reused.proc_start_us;
    --reused.start_unix_ms;
    const auto reused_path = sessions_dir(test.root) + "/reused.json";
    REQUIRE(write_session_file(reused_path, reused, nullptr));
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 1);
    CHECK_FALSE(std::filesystem::exists(reused_path));
    CHECK(shm_exists(ctl_name(test.token)));

    // The original client must leave a newer record at its old path alone.
    REQUIRE(write_session_file(replacement_path, reused, nullptr));
#ifdef __linux__
    d.name = "another view";
    REQUIRE(caliper_live_client_add_view(replacement.get(), &d));
    SessionFile still_reused;
    REQUIRE(read_session_file(replacement_path, &still_reused));
    CHECK(still_reused.start_unix_ms == reused.start_unix_ms);
#endif
    replacement.reset();
    CHECK(std::filesystem::exists(replacement_path));
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
}

TEST_CASE("live/posix: discovery retries incomplete cleanup and finishes without a control") {
    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    REQUIRE(kill(child.pid, SIGKILL) == 0);
    REQUIRE(child.finish() >= 0);
    const auto control = ctl_name(test.token);
    const auto view = seg_name(test.token, 1);
    REQUIRE(shm_unlink(control.c_str()) == 0);
    // Simulate a replacement with a different writer. It must survive the listing.
    const int fd = shm_open(view.c_str(), O_RDWR, 0);
    REQUIRE(fd >= 0);
    void* p = mmap(nullptr, sizeof(CaliperLiveSegmentHeader), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    REQUIRE(p != MAP_FAILED);
    auto mapping = own_mapping(p, sizeof(CaliperLiveSegmentHeader));
    auto* h = static_cast<CaliperLiveSegmentHeader*>(p);
    const int32_t writer = h->writer_pid;
    h->writer_pid = getpid();
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK(std::filesystem::exists(path));
    CHECK(shm_exists(view));

    h->writer_pid = writer;
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK_FALSE(shm_exists(view));
    CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
}

TEST_CASE("live/posix: a name collision does not confer view ownership") {
    Session test;
    auto client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    // An empty object under the first view name. On Apple this is also what a
    // producer leaves when it dies between shm_open and ftruncate.
    const auto name = seg_name(test.token, 1);
    const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    REQUIRE(fd >= 0);
    auto d = points(2);
    auto* view = caliper_live_client_add_view(client.get(), &d);
    REQUIRE_MESSAGE(view, caliper_live_last_error());
    CHECK(info(view).segment_name == seg_name(test.token, 2));
    struct stat st{};
    REQUIRE(fstat(fd, &st) == 0);
    CHECK(st.st_size == 0);
    // Close removes the client's view and leaves the other object.
    client.reset();
    CHECK(shm_exists(name));
    CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
    // The token stays usable while the other object exists.
    client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    REQUIRE(caliper_live_client_add_view(client.get(), &d));
    CHECK(shm_exists(name));
    CHECK(shm_unlink(name.c_str()) == 0);
    close(fd);
}

TEST_CASE("live/posix: close removes only its own write-only record") {
    Session test;
    REQUIRE(ensure_dir(sessions_dir(test.root)));
    const mode_t saved = umask(S_IRUSR);
    auto client = open_client(test.root.c_str(), test.token.c_str());
    umask(saved);
    REQUIRE(client);
    const std::string path = caliper_live_client_session_file(client.get());
    struct stat st{};
    REQUIRE(lstat(path.c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == S_IWUSR);
    client.reset();
    CHECK_FALSE(std::filesystem::exists(path));
}

TEST_CASE("live/posix: malformed ranges are rejected before a claim") {
    auto device = reader_device();
#ifdef __APPLE__
    if (!device) CALIPER_SKIP_NO_GPU("no Metal device for the live session reader");
#endif
    Session test;
    auto client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    auto d = points(2);
    auto* segment = caliper_live_client_add_view(client.get(), &d);
    REQUIRE(segment);
    REQUIRE(publish(segment, 7));
    auto* h = static_cast<CaliperLiveSegmentHeader*>(info(segment).host_ptr);
    const uint64_t stats_offset = h->stats_offset[0];
    const uint64_t payload_offset = h->slot_offset[0];
    const int fd = shm_open(ctl_name(test.token).c_str(), O_RDWR, 0);
    REQUIRE(fd >= 0);
    void* ctl = mmap(nullptr, (size_t)ctl_bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    REQUIRE(ctl != MAP_FAILED);
    auto control = own_mapping(ctl, (size_t)ctl_bytes());
    auto& row = static_cast<CaliperLiveControl*>(control.get())->views[0];
    SUBCASE("offset addition would wrap") { h->stats_offset[0] = UINT64_MAX - 255; }
    SUBCASE("stats overlap the payload") { h->stats_offset[0] = payload_offset; }
    SUBCASE("stats overlap another slot") { h->stats_offset[0] = h->slot_offset[1]; }
    SUBCASE("stats are not float aligned") { ++h->stats_offset[0]; }
    SUBCASE("payload is not page aligned") { h->slot_offset[0] += sizeof(float); }
    SUBCASE("shape multiplication would wrap") {
        // 4 * N * 3 wraps to the original 24 bytes if overflow goes unchecked.
        row.shape[0] = (INT64_C(1) << 62) + 2;
        row.aux_count = 0;
    }
    {
        auto reader = open_reader(test, device.get());
        std::vector<SourceView> views;
        REQUIRE(reader->sync(&views));
        CHECK(views.empty());
        CHECK(load_seqcst(&h->viewer_reading_slot) == CALIPER_LIVE_SLOT_NONE);
    }
    row.shape[0] = d.shape[0];
    row.aux_count = d.aux_count;
    h->slot_offset[0] = payload_offset;
    // A v2 writer can place the arrays one float past the usual padding.
    CHECK(stats_offset % 256 == 0);
    h->stats_offset[0] = stats_offset + sizeof(float);
    h->aux_offset[0] += sizeof(float);
    std::fill_n(region(h, h->stats_offset[0]), 2, 7.0f);
    std::fill_n(region(h, h->aux_offset[0]), d.aux_count, 8.0f);
    auto reader = open_reader(test, device.get());
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    REQUIRE(views.size() == 1);
    Snapshot snapshot;
    REQUIRE(reader->take(views.front().key, 0, &snapshot));
    CHECK(*region(snapshot.host_base, snapshot.byte_offset) == 7);
    CHECK(snapshot.aux_offset == h->aux_offset[0]);
    CHECK(region(snapshot.host_base, snapshot.aux_offset)[1] == 8);
    CHECK(snapshot.stats == region(snapshot.host_base, h->stats_offset[0]));
    CHECK(snapshot.stats[1] == 7);
}

#ifdef __APPLE__
TEST_CASE("live/posix: a dead control of another protocol version is reclaimed on Apple") {
    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    // Give the control and both views the other version, as its client writes them.
    for (const auto& name : {ctl_name(test.token), seg_name(test.token, 1), seg_name(test.token, 2)}) {
        const int fd = shm_open(name.c_str(), O_RDWR, 0);
        REQUIRE(fd >= 0);
        void* p = mmap(nullptr, sizeof(CaliperLiveSegmentHeader), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        REQUIRE(p != MAP_FAILED);
        // The version follows the magic in the control and in the view header.
        static_assert(offsetof(CaliperLiveControl, version) == offsetof(CaliperLiveSegmentHeader, version));
        static_cast<CaliperLiveSegmentHeader*>(p)->version = CALIPER_LIVE_PROTOCOL_VERSION + 1;
        munmap(p, sizeof(CaliperLiveSegmentHeader));
    }
    SessionFile record;
    REQUIRE(read_session_file(path, &record));
    ++record.protocol;
    REQUIRE(write_session_file(path, record, nullptr));
    // The producer runs: its control and record stay.
    CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
    CHECK(shm_exists(ctl_name(test.token)));
    REQUIRE(kill(child.pid, SIGKILL) == 0);
    REQUIRE(child.finish() >= 0);
    SUBCASE("the session list reclaims it through its record") {
        CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
        CHECK_FALSE(std::filesystem::exists(path));
        CHECK_FALSE(shm_exists(ctl_name(test.token)));
        CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
        CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
        CHECK(open_client(test.root.c_str(), test.token.c_str()));
    }
    SUBCASE("a client open of the token reclaims it through its table") {
        auto next = open_client(test.root.c_str(), test.token.c_str());
        REQUIRE_MESSAGE(next, caliper_live_last_error());
        CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
        CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
    }
}
TEST_CASE("live/posix: a stale record leaves a live Apple control of another version") {
    Session test;
    auto client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    const std::string path = caliper_live_client_session_file(client.get());
    const int fd = shm_open(ctl_name(test.token).c_str(), O_RDWR, 0);
    REQUIRE(fd >= 0);
    void* base = mmap(nullptr, ctl_bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    REQUIRE(base != MAP_FAILED);
    auto mapping = own_mapping(base, ctl_bytes());
    auto* ctl = static_cast<CaliperLiveControl*>(mapping.get());

    SessionFile record;
    REQUIRE(read_session_file(path, &record));
    ++ctl->version;
    record.protocol = (int32_t)ctl->version;
    record.proc_start_us = 1;   // PID now belongs to the live session
    record.start_unix_ms -= 1;
    REQUIRE(write_session_file(path, record, nullptr));
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK(shm_exists(ctl_name(test.token)));
}
#endif

#ifdef __linux__
TEST_CASE("live/posix: producer death during Linux allocation leaves no orphan") {
    Session test;
    Interrupt point = Interrupt::None;
    SUBCASE("before control backing") { point = Interrupt::BeforeControl; }
    SUBCASE("after view backing") { point = Interrupt::AfterView; }
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (!pid) {
        if (point == Interrupt::BeforeControl) interrupt = point;
        auto client = open_client(test.root.c_str(), test.token.c_str());
        if (!client) _exit(1);
        interrupt = point;
        auto d = points(2);
        caliper_live_client_add_view(client.get(), &d);
        _exit(1);
    }
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    REQUIRE(WIFSIGNALED(status));
    REQUIRE(WTERMSIG(status) == SIGKILL);
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
    CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
    auto next = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(next);
    auto d = points(2);
    REQUIRE(caliper_live_client_add_view(next.get(), &d));
}

namespace {

struct MappedControl {
    explicit MappedControl(const std::string& token) {
        fd = shm_open(ctl_name(token).c_str(), O_RDWR, 0);
        REQUIRE(fd >= 0);
        void* p = mmap(nullptr, ctl_bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        REQUIRE(p != MAP_FAILED);
        mapping = own_mapping(p, ctl_bytes());
        ctl = static_cast<CaliperLiveControl*>(p);
    }
    ~MappedControl() { close(fd); }
    int fd = -1;
    std::shared_ptr<void> mapping;
    CaliperLiveControl* ctl = nullptr;
};

// A PID that no process has: what a producer's PID is in another PID namespace.
int32_t absent_pid() {
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (!pid) _exit(0);
    REQUIRE(waitpid(pid, nullptr, 0) == pid);
    REQUIRE(kill(pid, 0) < 0);
    REQUIRE(errno == ESRCH);
    return pid;
}

}  // namespace

TEST_CASE("live/posix: Linux records keep separate names and locks across producer versions") {
    Session test;
    const auto dir = sessions_dir(test.root);
    const auto pid = std::to_string(getpid());
    REQUIRE(ensure_dir(dir));
    const auto stem = dir + "/session-" + pid + "-";
    const auto first_path = stem + test.token + ".json";
    const auto temp = session_temp_path(first_path);
    const int abandoned = open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    REQUIRE(abandoned >= 0);
    close(abandoned);
    auto first = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(first);
    CHECK(std::string(caliper_live_client_session_file(first.get())) == first_path);

    // A legacy producer of this PID can start after the new producer.
    SessionFile legacy;
    legacy.pid = (int32_t)getpid();
    legacy.protocol = CALIPER_LIVE_PROTOCOL_VERSION;
    legacy.session = "legacy";
    const auto legacy_path = dir + "/" + pid + ".json";
    REQUIRE(write_session_file(legacy_path, legacy, nullptr));
    SessionFile current;
    REQUIRE(read_session_file(first_path, &current));
    CHECK(current.session == test.token);

    const std::string token = ".json.tmp." + test.token.substr(test.token.size() - 6);
    const auto alternate = stem + token + ".json";
    REQUIRE(write_session_file(alternate, legacy, nullptr));
    const auto second_path = stem + token + "-1.json";
    auto second = open_client(test.root.c_str(), token.c_str());
    REQUIRE(second);
    CHECK(std::string(caliper_live_client_session_file(second.get())) == second_path);
    const auto borrowed = reinterpret_cast<uintptr_t>(caliper_live_client_session_file(second.get()));

    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 2);
    CHECK_FALSE(std::filesystem::exists(temp));
    CHECK(std::filesystem::exists(legacy_path));
    CHECK(std::filesystem::exists(alternate));
    for (const auto& path : {first_path, second_path}) {
        struct stat st{};
        REQUIRE(lstat(path.c_str(), &st) == 0);
        CHECK(session_record_lock(path, st) == LockState::Held);
    }

    auto d = points(2);
    REQUIRE(caliper_live_client_add_view(second.get(), &d));
    CHECK(reinterpret_cast<uintptr_t>(caliper_live_client_session_file(second.get())) == borrowed);
    struct stat st{};
    REQUIRE(lstat(second_path.c_str(), &st) == 0);
    CHECK(session_record_lock(second_path, st) == LockState::Held);
    first.reset();
    CHECK_FALSE(std::filesystem::exists(first_path));
    CHECK(std::filesystem::exists(second_path));
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 1);
}

TEST_CASE("live/posix: Linux discovery uses the record lock only in its shared memory directory") {
    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    SessionFile record;
    REQUIRE(read_session_file(path, &record));
    auto foreign = record;
    ++foreign.shm_dir_ino;
    const auto foreign_path = sessions_dir(test.root) + "/other-shm.json";
    REQUIRE(write_session_file(foreign_path, foreign, nullptr));
    REQUIRE(shm_unlink(ctl_name(test.token).c_str()) == 0);
    std::vector<SessionEntry> listed;
    REQUIRE(list_sessions(test.root, &listed, nullptr));
    REQUIRE(listed.size() == 1);
    CHECK(listed[0].path == path);
    CHECK(listed[0].starting);
    CHECK(std::filesystem::exists(foreign_path));
    REQUIRE(kill(child.pid, SIGKILL) == 0);
    REQUIRE(child.finish() >= 0);
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK(std::filesystem::exists(foreign_path));
    CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
    CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
}

TEST_CASE("live/posix: a fork worker does not keep the producer lock") {
    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    child.send('f');
    child.expect_reply();
    REQUIRE(child.finish() == 0);

    {
        MappedControl control(test.token);
        // The worker runs, but the fork handler closed its lock descriptor.
        CHECK_FALSE(producer_lock_held(control.fd));
        struct stat st{};
        REQUIRE(lstat(path.c_str(), &st) == 0);
        CHECK(session_record_lock(path, st) == LockState::Free);
        // A competing cleanup must leave the record available for a retry.
        REQUIRE(ofd_try_lock(control.fd, kReclaimLockByte));
        CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
        CHECK(std::filesystem::exists(path));
        CHECK(shm_exists(ctl_name(test.token)));
        CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
        // Reproduce the instant after link and before the row and record commit.
        SessionFile record;
        REQUIRE(read_session_file(path, &record));
        record.views.clear();
        record.segments.resize(1);
        REQUIRE(write_session_file(path, record, nullptr));
        control.ctl->generation |= 1;
        control.ctl->views[0].state = CALIPER_LIVE_ENTRY_FREE;
    }
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
    CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
    CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
    auto next = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(next);
    auto d = points(2);
    REQUIRE(caliper_live_client_add_view(next.get(), &d));
    // The worker closes its inherited client. The replacement keeps its names.
    child.send('q');
    char byte;
    CHECK(read(child.fd, &byte, 1) == 0);
    CHECK(shm_exists(ctl_name(test.token)));
    CHECK(shm_exists(seg_name(test.token, 1)));
}

TEST_CASE("live/posix: a held producer lock protects the session without a visible PID") {
    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    const auto control_name = ctl_name(test.token);
    CaliperLiveSessionInfo found{};
    found.struct_size = sizeof found;

    SUBCASE("the producer runs and its PID has no process here") {
        // Two PID namespaces can share a user and /dev/shm. Give the control
        // and the record a PID that kill() reports as ESRCH in this process.
        const int32_t hidden = absent_pid();
        MappedControl control(test.token);
        control.ctl->client_pid = hidden;
        SessionFile record;
        REQUIRE(read_session_file(path, &record));
        record.pid = hidden;
        REQUIRE(write_session_file(path, record, nullptr));

        REQUIRE(caliper_live_list_sessions_in(test.root.c_str(), &found, 1) == 1);
        CHECK(found.alive == 1);
        CHECK(found.view_count == 2);
        CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
        CHECK(std::string(caliper_live_last_error()).find("in use") != std::string::npos);
        CHECK(reclaim_shm_session(test.token) == false);
        CHECK(std::filesystem::exists(path));
        CHECK(shm_exists(control_name));
        CHECK(shm_exists(seg_name(test.token, 1)));
        CHECK(shm_exists(seg_name(test.token, 2)));
        auto reader = open_reader(test, nullptr);
        CHECK(reader->producer_alive());
        // The producer still serves its session.
        reader->heartbeat();
        child.send('p');
        child.expect_reply();

        // The view headers hold the producer's own PID. Restore the pair
        // so that the cleanup below can match the views to the control.
        control.ctl->client_pid = child.pid;
        record.pid = child.pid;
        REQUIRE(write_session_file(path, record, nullptr));
        REQUIRE(kill(child.pid, SIGKILL) == 0);
        REQUIRE(child.finish() >= 0);
        CHECK_FALSE(reader->producer_alive());
        CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
        CHECK_FALSE(std::filesystem::exists(path));
        CHECK_FALSE(shm_exists(control_name));
        CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
    }

    SUBCASE("the producer is dead and a child without fork handlers holds its lock") {
        child.send('c');
        child.expect_reply();
        REQUIRE(child.finish() == 0);
        {
            MappedControl control(test.token);
            CHECK(producer_lock_held(control.fd));
        }
        struct stat st{};
        REQUIRE(lstat(path.c_str(), &st) == 0);
        CHECK(session_record_lock(path, st) == LockState::Held);
        // The lock has a holder, so no PID result permits the cleanup.
        REQUIRE(caliper_live_list_sessions_in(test.root.c_str(), &found, 1) == 1);
        CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
        CHECK(std::filesystem::exists(path));
        CHECK(shm_exists(control_name));
        CHECK(shm_exists(seg_name(test.token, 1)));
        // The session becomes reclaimable when the last holder exits.
        shutdown(child.fd, SHUT_RDWR);
        while (producer_lock_held(MappedControl(test.token).fd)) sched_yield();
        CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
        CHECK_FALSE(std::filesystem::exists(path));
        CHECK_FALSE(shm_exists(control_name));
        CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
        CHECK(open_client(test.root.c_str(), test.token.c_str()));
    }
}

TEST_CASE("live/posix: the reader lock admits one reader without a heartbeat") {
    Session test;
    auto client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    auto d = points(2);
    auto* view = caliper_live_client_add_view(client.get(), &d);
    REQUIRE(view);
    REQUIRE(publish(view, 5));
    MappedControl control(test.token);
    // Simulate the heartbeat a previous reader left when it died.
    store_release(&control.ctl->viewer_pid, absent_pid());
    store_release(&control.ctl->viewer_heartbeat_ns, now_ns());
    auto first = open_reader(test, nullptr);
    CHECK(load_acquire(&control.ctl->viewer_pid) == 0);
    CHECK(load_acquire(&control.ctl->viewer_heartbeat_ns) == 0);
    std::string error;
    CHECK_FALSE(open_shm_source(test.token, nullptr, &error, nullptr));
    CHECK(error.find("one viewer per session") != std::string::npos);
    std::vector<SourceView> views;
    REQUIRE(first->sync(&views));
    Snapshot held;
    REQUIRE(first->take(views.at(0).key, 0, &held));
    const auto* header = static_cast<const CaliperLiveSegmentHeader*>(held.host_base);
    // A fork child of the reader holds no lock. It cannot read the session
    // through its copy of the source, and it returns no claims.
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (!pid) {
        Snapshot stolen;
        const bool used = first->take(views.at(0).key, 0, &stolen);
        first->unclaim(views.at(0).key);
        first.reset();
        _exit(used ? 1 : 0);
    }
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    CHECK(WEXITSTATUS(status) == 0);
    CHECK(load_seqcst(&header->viewer_reading_slot) == held.slot);
    CHECK_FALSE(open_shm_source(test.token, nullptr, &error, nullptr));
    first.reset();
    CHECK(open_shm_source(test.token, nullptr, &error, nullptr));
}

namespace {

SessionState listed_state(const Session& test) {
    std::vector<SessionEntry> entries;
    REQUIRE(list_sessions(test.root, &entries, nullptr));
    REQUIRE(entries.size() == 1);
    return session_state(entries[0]);
}

}  // namespace

TEST_CASE("live/posix: discovery agrees with Linux reader admission") {
    Session test;
    auto client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    auto d = points(2);
    auto* segment = caliper_live_client_add_view(client.get(), &d);
    REQUIRE(segment);
    REQUIRE(publish(segment, 1));
    auto attach = [&] {
        std::string error;
        return open_shm_source(test.token, nullptr, &error, nullptr);
    };
    CHECK(listed_state(test) == SessionState::Running);

    // Two concurrent opens: the lock admits exactly one.
    std::promise<void> start;
    auto go = start.get_future().share();
    auto opener = [&] {
        go.wait();
        return attach();
    };
    auto first = std::async(std::launch::async, opener);
    auto second = std::async(std::launch::async, opener);
    start.set_value();
    auto reader = first.get();
    auto other = second.get();
    REQUIRE(bool(reader) != bool(other));
    if (!reader) reader = std::move(other);
    // Without a heartbeat, and with an expired one, the reader holds the session.
    CHECK(listed_state(test) == SessionState::Viewed);
    MappedControl control(test.token);
    store_release(&control.ctl->viewer_heartbeat_ns, uint64_t{1});
    CHECK(listed_state(test) == SessionState::Viewed);
    CHECK_FALSE(attach());
    reader.reset();
    CHECK(listed_state(test) == SessionState::Running);

    // A reader that exits without a detach leaves its claim. The kernel
    // releases its lock, so discovery offers the session, the next reader is
    // admitted, and its first view sync clears the claim.
    const pid_t lost = fork();
    REQUIRE(lost >= 0);
    if (!lost) {
        auto viewer = attach();
        std::vector<SourceView> views;
        Snapshot held;
        _exit(viewer && viewer->sync(&views) && !views.empty() && viewer->take(views[0].key, 0, &held) ? 0 : 1);
    }
    int status = 0;
    REQUIRE(waitpid(lost, &status, 0) == lost);
    REQUIRE((WIFEXITED(status) && WEXITSTATUS(status) == 0));
    CHECK(info(segment).viewer_reading_slot != CALIPER_LIVE_SLOT_NONE);
    CHECK(listed_state(test) == SessionState::Running);
    reader = attach();
    REQUIRE(reader);
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    CHECK(info(segment).viewer_reading_slot == CALIPER_LIVE_SLOT_NONE);
}

TEST_CASE("live/posix: CUDA admission requires the producer record and preserves CPU series") {
    Session test;
    Producer child(test);
    child.expect_reply();
    std::string error;
    const auto path = published_record(test);
    SessionFile record;
    REQUIRE(read_session_file(path, &record));
    const auto wrong = test.root + "/wrong.json";
    CHECK_FALSE(open_cuda_source(test.token, wrong, &error));
    CHECK(error.find("session file") != std::string::npos);
    ++record.start_unix_ms;
    REQUIRE(write_session_file(wrong, record, &error));
    CHECK_FALSE(open_cuda_source(test.token, wrong, &error));
    CHECK(error.find("does not identify") != std::string::npos);
    --record.start_unix_ms;
    ++record.shm_dir_ino;
    REQUIRE(write_session_file(wrong, record, &error));
    CHECK_FALSE(open_cuda_source(test.token, wrong, &error));
    CHECK(error.find("does not identify") != std::string::npos);
    --record.shm_dir_ino;
    {
        // The test compares stored values. A producer PID that has no process
        // here, as in another PID namespace, does not refuse the source.
        MappedControl control(test.token);
        const int32_t hidden = absent_pid();
        control.ctl->client_pid = hidden;
        record.pid = hidden;
        REQUIRE(write_session_file(wrong, record, &error));
        CHECK(open_cuda_source(test.token, wrong, &error));
        control.ctl->client_pid = child.pid;
    }

    auto reader = open_cuda_source(test.token, path, &error);
    REQUIRE_MESSAGE(reader, error);
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    REQUIRE(views.size() == 2);
    Snapshot snap;
    CHECK_FALSE(reader->take(views[0].key, 0, &snap));
    CHECK_FALSE(read_cuda(*reader, views[0].key, 0, nullptr, {}));
    REQUIRE(reader->take(views[1].key, 0, &snap));
    CHECK(snap.series_total == 4);
    const auto* header = static_cast<const CaliperLiveSegmentHeader*>(snap.host_base);
    CHECK(load_seqcst(&header->viewer_reading_slot) == CALIPER_LIVE_SLOT_NONE);
    CHECK(load_seqcst(&header->viewer_prev_slot) == CALIPER_LIVE_SLOT_NONE);
    reader.reset();
    child.send('q');
    CHECK(child.finish() == 0);
}

#ifdef CALIPER_TEST_LIVE_CUDA
TEST_CASE("live/posix: a pending CUDA read keeps its claim and the reader lock after its source goes") {
    int ordinal = -1;
    if (cudaSetDevice(0) != cudaSuccess || cudaGetDevice(&ordinal) != cudaSuccess)
        CALIPER_SKIP_NO_GPU("no CUDA device for the reader");
    if (!caliper_host::cudadrv::query_device(ordinal).ats_access)
        CALIPER_SKIP_NO_GPU("the CUDA device lacks both pageable memory attributes");
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    struct StreamOwner {
        cudaStream_t stream;
        ~StreamOwner() { cudaStreamDestroy(stream); }
    } own{stream};
    REQUIRE(prepare_digest());

    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    std::string error;
    auto reader = open_cuda_source(test.token, path, &error);
    REQUIRE_MESSAGE(reader, error);
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    REQUIRE(views.size() == 2);
    const uint64_t key = views.at(0).key;
    // A mapping of the view header of its own outlives every reader mapping.
    const int fd = shm_open(seg_name(test.token, key).c_str(), O_RDONLY, 0);
    REQUIRE(fd >= 0);
    void* base = mmap(nullptr, sizeof(CaliperLiveSegmentHeader), PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    REQUIRE(base != MAP_FAILED);
    auto view = own_mapping(base, sizeof(CaliperLiveSegmentHeader));
    const auto* header = static_cast<const CaliperLiveSegmentHeader*>(base);
    auto claims = [&] {
        return std::make_pair(load_seqcst(&header->viewer_reading_slot), load_seqcst(&header->viewer_prev_slot));
    };

    auto held = std::make_unique<HeldRead>();
    held->work = read_cuda(*reader, key, 0, stream, [&](const CudaSlot& slot, void* queue) {
        return slot.device == ordinal && held->submit(slot, queue);
    });
    REQUIRE(held->work);
    REQUIRE(held->work->poll() == ReadStatus::Pending);
    const auto claimed = std::make_pair(held->slot.snapshot.slot, CALIPER_LIVE_SLOT_NONE);
    CHECK(claims() == claimed);
    // The producer turns the ring around the claimed slot.
    for (int i = 0; i < 2; ++i) {
        reader->heartbeat();
        child.send('p');
        child.expect_reply();
    }
    CHECK(load_seqcst(&header->published_slot) != claimed.first);
    CHECK(claims() == claimed);

    // The source goes first. The read keeps its claim and the reader lock, so
    // no reader in this or another process is admitted and clears the claim.
    reader.reset();
    CHECK(claims() == claimed);
    CHECK(listed_state(test) == SessionState::Viewed);
    child.send('v');
    child.expect_reply();
    CHECK_FALSE(open_shm_source(test.token, nullptr, &error, nullptr));
    CHECK(error.find("one viewer per session") != std::string::npos);
    CHECK(claims() == claimed);

    // The kernels read the slot only now. They see the claimed snapshot.
    REQUIRE(held->finish());
    const std::vector<float> payload(6, 11.0f), labels(2, 12.0f), stats(2, 11.0f);
    size_t i = 0;
    for (const auto* values : {&payload, &labels, &stats}) {
        const uint64_t expected = fnv1a(values->data(), values->size() * sizeof(float));
        CHECK(held->cpu[i] == expected);
        CHECK(held->results[i][1] == expected);
        ++i;
    }
    // Completion alone does not end the claim. The end of the read does.
    CHECK(claims() == claimed);
    CHECK(listed_state(test) == SessionState::Viewed);
    held.reset();
    CHECK(claims() == std::make_pair(CALIPER_LIVE_SLOT_NONE, CALIPER_LIVE_SLOT_NONE));
    CHECK(listed_state(test) == SessionState::Running);
    CHECK(open_shm_source(test.token, nullptr, &error, nullptr));
    child.send('q');
    CHECK(child.finish() == 0);
}
#endif

TEST_CASE("live/posix: cleanup leaves an object that the dead producer did not link") {
    Session test;
    Producer child(test);
    child.expect_reply();
    const auto path = published_record(test);
    REQUIRE(kill(child.pid, SIGKILL) == 0);
    REQUIRE(child.finish() >= 0);
    // The producer died after a collision on its first view name: the row has
    // the name under an odd generation, and the object belongs to another.
    const auto other = seg_name(test.token, 1);
    const auto other_path = "/dev/shm" + other;
    bool pending = true;
    SUBCASE("an empty object") {
        REQUIRE(shm_unlink(other.c_str()) == 0);
        const int fd = shm_open(other.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        REQUIRE(fd >= 0);
        close(fd);
    }
    SUBCASE("a symbolic link") {
        REQUIRE(shm_unlink(other.c_str()) == 0);
        REQUIRE(symlink("/dev/null", other_path.c_str()) == 0);
    }
    SUBCASE("a FIFO without a writer") {
        REQUIRE(shm_unlink(other.c_str()) == 0);
        REQUIRE(mkfifo(other_path.c_str(), 0600) == 0);
    }
    SUBCASE("a view with a layout that a reader refuses") {
        // The table names this object as an active view of the dead producer.
        pending = false;
        const int fd = shm_open(other.c_str(), O_RDWR, 0);
        REQUIRE(fd >= 0);
        void* p = mmap(nullptr, sizeof(CaliperLiveSegmentHeader), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        REQUIRE(p != MAP_FAILED);
        auto* h = static_cast<CaliperLiveSegmentHeader*>(p);
        h->stats_offset[0] = h->slot_offset[0];
        munmap(p, sizeof(CaliperLiveSegmentHeader));
    }
    if (pending) {
        MappedControl control(test.token);
        control.ctl->generation |= 1;
        control.ctl->views[0].state = CALIPER_LIVE_ENTRY_FREE;
    }
    CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
    CHECK_FALSE(shm_exists(seg_name(test.token, 2)));
    struct stat st{};
    CHECK(lstat(other_path.c_str(), &st) == 0);
    CHECK(open_client(test.root.c_str(), test.token.c_str()));
    CHECK(unlink(other_path.c_str()) == 0);
}

namespace {

// A fork from another thread, started while this thread is inside the open
// interval or the close interval of a lock descriptor. The window function
// returns when the fork has finished or when the fork thread sleeps. With the
// registry mutex around the interval, the fork thread sleeps on that mutex in
// its prepare handler. Without it, the fork finishes inside the interval and
// the child keeps the lock.
std::atomic<bool> fork_entered{false}, fork_returned{false};
std::atomic<pid_t> fork_tid{0}, fork_child{-1};
std::thread fork_thread;
int fork_ready[2], fork_release[2];

char thread_state(pid_t tid) {
    char path[64], text[512];
    std::snprintf(path, sizeof path, "/proc/self/task/%d/stat", (int)tid);
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    const ssize_t n = read(fd, text, sizeof text - 1);
    close(fd);
    if (n <= 0) return 0;
    text[n] = '\0';
    const char* end = std::strrchr(text, ')');
    return end && end[1] == ' ' ? end[2] : 0;
}

void fork_in_window() {
    LockFd::window() = nullptr;   // one fork for one interval
    fork_thread = std::thread([] {
        fork_tid = (pid_t)syscall(SYS_gettid);
        const pid_t pid = fork();
        if (!pid) {
            char byte = '!';
            close(fork_release[1]);
            if (write(fork_ready[1], &byte, 1) != 1 || read(fork_release[0], &byte, 1) != 0) _exit(1);
            _exit(0);
        }
        fork_child = pid;
        fork_returned = true;
    });
    while (!fork_returned && !(fork_entered && thread_state(fork_tid) == 'S')) sched_yield();
}

void fork_in_lock_window(const std::string& dir, const std::string& path, bool at_open) {
    // This prepare handler runs before the registry's, which was registered first.
    static const int registered = pthread_atfork([] { fork_entered = true; }, nullptr, nullptr);
    REQUIRE(registered == 0);
    fork_entered = fork_returned = false;
    fork_child = -1;
    REQUIRE(pipe(fork_ready) == 0);
    REQUIRE(pipe(fork_release) == 0);
    auto opener = [&] { return open((dir + "/.lock").c_str(), O_WRONLY | O_CLOEXEC); };
    // A failed requirement must not leave a joinable thread for the next subcase.
    struct Join { ~Join() { if (fork_thread.joinable()) fork_thread.join(); } } join;
    {
        if (at_open) LockFd::window() = fork_in_window;
        LockFd lock(opener);
        REQUIRE(lock.get() >= 0);
        REQUIRE(flock(lock.get(), LOCK_EX | LOCK_NB) == 0);
        if (!at_open) LockFd::window() = fork_in_window;
    }
    fork_thread.join();
    REQUIRE(fork_child > 0);
    close(fork_release[0]);
    char byte = 0;
    REQUIRE(read(fork_ready[0], &byte, 1) == 1);
    // The child runs and holds no reference to the locked description.
    CHECK((bool)SessionDirectoryLock(path, false));
    close(fork_release[1]);
    close(fork_ready[0]);
    close(fork_ready[1]);
    REQUIRE(waitpid(fork_child, nullptr, 0) == fork_child);
}

}  // namespace

TEST_CASE("live/posix: the session directory lock needs no read access and no fork child keeps it") {
    Session test;
    const auto dir = sessions_dir(test.root);
    REQUIRE(ensure_dir(dir));
    const auto path = dir + "/record.json";
    {
        auto held = std::make_unique<SessionDirectoryLock>(path);
        REQUIRE(*held);
        CHECK_FALSE((bool)SessionDirectoryLock(path, false));
        int release[2], ready[2];
        REQUIRE(pipe(release) == 0);
        REQUIRE(pipe(ready) == 0);
        const pid_t pid = fork();
        REQUIRE(pid >= 0);
        if (!pid) {
            char byte = '!';
            close(release[1]);
            // fork returned, so the child's fork handler has run.
            if (write(ready[1], &byte, 1) != 1 || read(release[0], &byte, 1) != 0) _exit(1);
            _exit(0);
        }
        close(release[0]);
        char byte = 0;
        REQUIRE(read(ready[0], &byte, 1) == 1);
        close(ready[0]);
        close(ready[1]);
        held.reset();
        // The child still runs. A lock that it kept would refuse this attempt.
        CHECK((bool)SessionDirectoryLock(path, false));
        close(release[1]);
        REQUIRE(waitpid(pid, nullptr, 0) == pid);
    }
    SUBCASE("a fork inside the open interval") { fork_in_lock_window(dir, path, true); }
    SUBCASE("a fork inside the close interval") { fork_in_lock_window(dir, path, false); }
    if (geteuid() != 0) {
        // Write and search permission let the owner replace a known file.
        REQUIRE(chmod(dir.c_str(), S_IWUSR | S_IXUSR) == 0);
        auto client = open_client(test.root.c_str(), test.token.c_str());
        CHECK_MESSAGE(client, caliper_live_last_error());
        auto d = points(2);
        if (client) CHECK(caliper_live_client_add_view(client.get(), &d));
        client.reset();
        REQUIRE(chmod(dir.c_str(), S_IRWXU) == 0);
        CHECK(caliper_live_list_sessions_in(test.root.c_str(), nullptr, 0) == 0);
    }
}

TEST_CASE("live/posix: a dead session of the token goes before the new control reserves pages") {
    Session test;
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (!pid) {
        CaliperLiveClientDesc desc{};
        desc.struct_size = sizeof desc;
        desc.session = test.token.c_str();
        desc.flags = CALIPER_LIVE_CLIENT_NO_SESSION_FILE;
        auto* client = caliper_live_client_open(&desc);
        auto d = points(2);
        if (client && caliper_live_client_add_view(client, &d)) raise(SIGKILL);
        _exit(1);
    }
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    REQUIRE(WIFSIGNALED(status));
    REQUIRE(shm_exists(ctl_name(test.token)));
    REQUIRE(shm_exists(seg_name(test.token, 1)));
    // The volume refuses the new control. The dead session has no record, so
    // this open is the only route that can release its pages.
    fail_reservation = true;
    CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
    CHECK(std::string(caliper_live_last_error()).find(std::strerror(ENOSPC)) != std::string::npos);
    CHECK_FALSE(shm_exists(ctl_name(test.token)));
    CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
    CHECK(open_client(test.root.c_str(), test.token.c_str()));
}

TEST_CASE("live/posix: a reader of a dead session does not map a view of the next producer") {
    Session test;
    Producer child(test);
    child.expect_reply();
    auto old_reader = open_reader(test, nullptr);
    const int32_t old_pid = child.pid;
    REQUIRE(kill(child.pid, SIGKILL) == 0);
    REQUIRE(child.finish() >= 0);
    auto next = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(next);
    auto d = points(2);
    auto* view = caliper_live_client_add_view(next.get(), &d);
    REQUIRE(view);
    REQUIRE(info(view).segment_name == seg_name(test.token, 1));
    // The next producer can have the PID of the first in another PID namespace.
    auto* h = static_cast<CaliperLiveSegmentHeader*>(info(view).host_ptr);
    h->writer_pid = old_pid;
    store_seqcst(&h->viewer_reading_slot, 1u);
    std::vector<SourceView> views;
    old_reader->sync(&views);
    CHECK(views.empty());
    CHECK(load_seqcst(&h->viewer_reading_slot) == 1u);
}

TEST_CASE("live/posix: proc stat identity and allocation refusal") {
    const auto stat = "32 (train ) ( test\n) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 253 24";
    CHECK(proc_stat_start_ticks(stat) == 253);
    CHECK(proc_start_us(getpid()) != 0);
    timespec boot{};
    REQUIRE(clock_gettime(CLOCK_BOOTTIME, &boot) == 0);
    CHECK(proc_start_us(getpid()) <= (uint64_t)boot.tv_sec * 1000000ull + boot.tv_nsec / 1000);

    Session test;
    fail_reservation = true;
    CHECK_FALSE(open_client(test.root.c_str(), test.token.c_str()));
    CHECK(std::string(caliper_live_last_error()).find(std::strerror(ENOSPC)) != std::string::npos);
    CHECK_FALSE(shm_exists(ctl_name(test.token)));

    // An object with a length and holes has no page backing for the claims.
    const std::string control_name = ctl_name(test.token);
    const int fd = shm_open(control_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    REQUIRE(fd >= 0);
    const int sized = ftruncate(fd, (off_t)ctl_bytes());
    close(fd);
    std::string error;
    const auto sparse = open_shm_source(test.token, nullptr, &error, nullptr);
    shm_unlink(control_name.c_str());
    REQUIRE(sized == 0);
    CHECK_FALSE(sparse);
    CHECK(error.find("backing") != std::string::npos);

    auto client = open_client(test.root.c_str(), test.token.c_str());
    REQUIRE(client);
    auto d = points(2);
    fail_reservation = true;
    CHECK(caliper_live_client_add_view(client.get(), &d) == nullptr);
    CHECK(std::string(caliper_live_last_error()).find(std::strerror(ENOSPC)) != std::string::npos);
    CHECK_FALSE(shm_exists(seg_name(test.token, 1)));
    auto reader = open_reader(test, nullptr);
    std::vector<SourceView> views;
    REQUIRE(reader->sync(&views));
    CHECK(views.empty());
    REQUIRE(caliper_live_client_add_view(client.get(), &d));
    REQUIRE(reader->sync(&views));
    CHECK(views.size() == 1);
}

TEST_CASE("live/posix: stream discovery uses the record lock for ownership") {
    Session test;
    const std::string dir = streams_dir(test.root);
    REQUIRE(mkdir(dir.c_str(), 0700) == 0);
    char host[256] = {};
    REQUIRE(gethostname(host, sizeof host - 1) == 0);
    REQUIRE_FALSE(boot_id().empty());
    struct stat net{};
    REQUIRE(stat("/proc/thread-self/ns/net", &net) == 0);
    REQUIRE(net.st_ino != 0);
    const auto write_record = [&](const char* file, const char* session, const char* machine,
                                  int version, int pid, LockFd* owner = nullptr, mode_t mode = 0600,
                                  uint64_t net_ns = 0, const char* boot = nullptr) {
        const std::string path = dir + "/" + file;
        LockFd unused;
        LockFd& fd = owner ? *owner : unused;
        fd.open([&] { return open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode); });
        REQUIRE(fd.get() >= 0);
        REQUIRE(fchmod(fd.get(), mode) == 0);
        if (owner) REQUIRE(flock(fd.get(), LOCK_EX | LOCK_NB) == 0);
        const std::string text = "{\"version\":" + std::to_string(version) +
            ",\"pid\":" + std::to_string(pid) + ",\"host\":\"" + machine +
            "\",\"boot_id\":\"" + (boot ? boot : boot_id().c_str()) + "\",\"net_ns\":" +
            std::to_string(net_ns ? net_ns : net.st_ino) + ",\"session\":\"" + session +
            "\",\"start_unix_ms\":1,\"port\":54321,"
            "\"stream_url\":\"ws://127.0.0.1:54321/v3/stream?token=fixture\",\"views\":[\"loss\"]}";
        REQUIRE(write(fd.get(), text.data(), text.size()) == (ssize_t)text.size());
        return path;
    };

    LockFd first_owner, second_owner, replacement_owner;
    // Both producers have the same PID, which is absent in this namespace.
    constexpr int invisible_pid = INT32_MAX;
    const std::string first = write_record("first.json", "first", host, 2, invisible_pid, &first_owner);
    const std::string second = write_record("second.json", "second", host, 2, invisible_pid, &second_owner);
    const std::string replacement = write_record("second.tmp.v2.0000000000000001", "second", host,
                                                 2, invisible_pid, &replacement_owner);
    const std::string dead = write_record("dead.json", "dead", host, 2, getpid());
    const std::string interrupted = write_record("dead.tmp.v2.0000000000000002", "dead", host, 2, getpid());
    const std::string legacy = write_record("legacy.json", "legacy", host, 1, invisible_pid);
    const std::string legacy_temp = write_record("legacy.json.tmp.stopped", "legacy", host, 1, invisible_pid);
    const std::string other_host = std::string(host) + "-other";
    const std::string foreign = write_record("foreign.json", "foreign", other_host.c_str(), 2, getpid());
    const std::string foreign_temp = write_record("foreign.tmp.v2.0000000000000003", "foreign",
                                                  other_host.c_str(), 2, getpid());
    LockFd split_owner;
    const uint64_t other_net = (uint64_t)net.st_ino + 1;
    const std::string split = write_record("split.json", "split", host, 2, getpid(), &split_owner, 0600, other_net);
    const std::string split_temp = write_record("split.tmp.v2.0000000000000004", "split", host,
                                                2, getpid(), nullptr, 0600, other_net);
    const std::string prior_boot = write_record("prior-boot.json", "prior-boot", host, 2, getpid(),
                                                nullptr, 0600, 0, "different-boot");
    const std::string public_file = write_record("public.json", "public", host, 2, getpid(), nullptr, 0644);
    const std::string fifo = dir + "/fifo.json";
    REQUIRE(mkfifo(fifo.c_str(), 0600) == 0);

    std::vector<SessionEntry> entries;
    std::string error;
    REQUIRE(list_streams(test.root, &entries, &error));
    REQUIRE(entries.size() == 2);
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.session < b.session; });
    CHECK(entries[0].session == "first");
    CHECK(entries[1].session == "second");
    CHECK(entries[0].pid == invisible_pid);
    CHECK(entries[0].start_unix_ms == 1);
    CHECK(entries[0].view_count == 1);
    CHECK(entries[0].alive);
    CHECK_FALSE(std::filesystem::exists(dead));
    CHECK_FALSE(std::filesystem::exists(interrupted));
    for (const auto& path : {legacy, legacy_temp, foreign, foreign_temp, split, split_temp,
                             prior_boot, public_file, fifo, replacement})
        CHECK(std::filesystem::exists(path));

    REQUIRE(rename(replacement.c_str(), second.c_str()) == 0);
    second_owner.close();
    first_owner.close();
    REQUIRE(list_streams(test.root, &entries, &error));
    REQUIRE(entries.size() == 1);
    CHECK(entries[0].path == second);
    CHECK_FALSE(std::filesystem::exists(first));
    replacement_owner.close();
    REQUIRE(list_streams(test.root, &entries, &error));
    CHECK(entries.empty());
    CHECK_FALSE(std::filesystem::exists(second));
}
#endif

REGISTER_LISTENER("caliper_case_counter", 0, caliper_test::CaseCounter);
int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    if (argc == 4 && std::strcmp(argv[1], "--produce") == 0) return producer(argv[2], argv[3]);
    if (argc == 4 && std::strcmp(argv[1], "--reclaim") == 0) {
        // For a run in another PID namespace: list, then try to take the token.
        const int listed = caliper_live_list_sessions_in(argv[2], nullptr, 0);
        const bool opened = (bool)open_client(argv[2], argv[3]);
        std::printf("listed=%d opened=%d control=%d view=%d\n", listed, (int)opened,
                    (int)shm_exists(ctl_name(argv[3])), (int)shm_exists(seg_name(argv[3], 1)));
        return 0;
    }
#ifdef __linux__
    if (argc == 3 && std::strcmp(argv[1], "--list-streams") == 0) {
        std::vector<SessionEntry> entries;
        std::string error;
        if (!list_streams(argv[2], &entries, &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
        std::printf("listed=%zu\n", entries.size());
        for (const auto& e : entries) std::printf("session=%s pid=%d\n", e.session.c_str(), e.pid);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--list-sessions") == 0) {
        std::vector<SessionEntry> entries;
        if (!list_sessions(argv[2], &entries, nullptr)) return 1;
        for (const auto& item : entries)
            std::printf("%s %d %d %d %d\n", item.session.c_str(), item.pid, (int)item.alive,
                        item.viewer_pid, (int)item.viewed);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--read-session") == 0) return read_session(argv[2]);
    if (argc == 5 && std::strcmp(argv[1], "--read-cuda") == 0) {
#ifdef CALIPER_TEST_LIVE_CUDA
        return cuda_session(argv[2], argv[3], std::stoi(argv[4]));
#else
        return caliper_test::require_gpu() ? 1 : caliper_test::kSkipExitCode;
#endif
    }
#endif
    test_program = argv[0];
    doctest::Context context(argc, argv);
    const int result = context.run();
    return context.shouldExit() ? result : caliper_test::finish(result);
}
