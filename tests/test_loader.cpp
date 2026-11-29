#include <doctest/doctest.h>
#include "instrument_loader.h"
#include "test_temp.h"
#include <caliper/fixture_host.h>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// POSIX setenv/unsetenv don't exist on MSVC; _putenv_s with "" removes.
#define setenv(k, v, overwrite) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#endif
namespace fs = std::filesystem;
using namespace caliper_host;

// Platform shared-library naming (matches instrument_loader.cpp's constants):
// Windows = "<name>.dll", macOS = "lib<name>.dylib", Linux = "lib<name>.so".
static std::string lib_name(const std::string& stem) {
#ifdef _WIN32
    return stem + ".dll";
#elif defined(__APPLE__)
    return "lib" + stem + ".dylib";
#else
    return "lib" + stem + ".so";
#endif
}

// CALIPER_TEST_INSTRUMENTS_DIR + CALIPER_TEST_DATA_ROOT are compile definitions.
static HostCaps caps() {
    return HostCaps{4, "0.6.0", {"caliper.ui.v1", "caliper.log.v1"}};
}
static int find_by_id(InstrumentLoader& L, const std::string& id) {
    for (int i = 0; i < L.count(); i++)
        if (L.at(i).manifest.id == id) return i;
    return -1;
}
static int count_log(const caliper::testing::FixtureHost& fx, const std::string& s) {
    int n = 0;
    for (auto& l : fx.log_lines()) if (l.find(s) != std::string::npos) n++;
    return n;
}

TEST_CASE("loader: scan finds hello_world via manifest, status Ready") {
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(CALIPER_TEST_INSTRUMENTS_DIR);
    int i = find_by_id(L, "ai.caliperapp.hello-world");
    REQUIRE(i >= 0);
    CHECK(L.at(i).status == InstrumentStatus::Ready);
    CHECK_FALSE(L.at(i).dylib_path.empty());
}

TEST_CASE("loader: full lifecycle, hooks called exactly once") {
    caliper::testing::FixtureHost fx;
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(CALIPER_TEST_INSTRUMENTS_DIR);
    int i = find_by_id(L, "ai.caliperapp.hello-world");
    REQUIRE(i >= 0);
    REQUIRE(L.launch(i, *fx.host()));
    CHECK(L.at(i).status == InstrumentStatus::Active);
    CHECK(count_log(fx, "hello_world.on_init") == 1);
    L.teardown(i);
    CHECK(L.at(i).status == InstrumentStatus::Ready);
    CHECK(count_log(fx, "hello_world.on_cleanup") == 1);
    L.close_all();
}

TEST_CASE("loader: relaunch tears down the old instance first") {
    caliper::testing::FixtureHost fx;
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(CALIPER_TEST_INSTRUMENTS_DIR);
    int i = find_by_id(L, "ai.caliperapp.hello-world");
    REQUIRE(L.launch(i, *fx.host()));
    REQUIRE(L.launch(i, *fx.host()));
    CHECK(count_log(fx, "hello_world.on_init") == 2);
    CHECK(count_log(fx, "hello_world.on_cleanup") == 1);
    L.close_all();
}

TEST_CASE("loader: descriptor/manifest agreement is enforced") {
    // Manifest lies about the version -> launch must fail with a reason.
    caliper::testing::FixtureHost fx;
    fs::path dir = caliper_test::unique_temp_path("caliper-liar");
    fs::create_directories(dir);
    fs::copy_file(fs::path(CALIPER_TEST_INSTRUMENTS_DIR) / lib_name("hello_world"),
                  dir / lib_name("hello_world"), fs::copy_options::overwrite_existing);
    std::ofstream(dir / "hello_world.caliper.toml") <<
        "[instrument]\nid=\"ai.caliperapp.hello-world\"\nname=\"Hello World\"\nversion=\"9.9.9\"\n"
        "[compat]\nabi_epoch=4\n[services]\nrequired=[\"caliper.ui.v1\"]\n";
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(dir.string());
    REQUIRE(L.count() == 1);
    CHECK(L.at(0).status == InstrumentStatus::Ready);      // pre-dlopen checks pass
    CHECK_FALSE(L.launch(0, *fx.host()));              // descriptor sanity fails
    CHECK(L.at(0).status == InstrumentStatus::Failed);
    CHECK(L.at(0).status_text.find("descriptor") != std::string::npos);
    // Windows locks loaded DLL files: drop the loader's handle before cleanup,
    // and tolerate a straggling lock rather than failing the case on cleanup.
    L.close_all();
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("loader: epoch mismatch refused before any dlopen") {
    fs::path dir = caliper_test::unique_temp_path("caliper-epoch99");
    fs::create_directories(dir);
    std::ofstream(dir / "fake.caliper.toml") <<
        "[instrument]\nid=\"x.fake\"\nname=\"Fake\"\nversion=\"1.0.0\"\n"
        "[compat]\nabi_epoch=99\n";
    std::ofstream(dir / lib_name("fake")) << "not a real library";  // never opened
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(dir.string());
    REQUIRE(L.count() == 1);
    CHECK(L.at(0).status == InstrumentStatus::Refused);
    CHECK(L.at(0).status_text.find("epoch 99") != std::string::npos);
    fs::remove_all(dir);
}

TEST_CASE("loader: missing binary is a Failed card, not a crash") {
    fs::path dir = caliper_test::unique_temp_path("caliper-nobin");
    fs::create_directories(dir);
    std::ofstream(dir / "ghost.caliper.toml") <<
        "[instrument]\nid=\"x.ghost\"\nname=\"Ghost\"\nversion=\"1.0.0\"\n"
        "[compat]\nabi_epoch=4\n";
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(dir.string());
    REQUIRE(L.count() == 1);
    CHECK(L.at(0).status == InstrumentStatus::Failed);
    CHECK(L.at(0).status_text.find("not found") != std::string::npos);
    fs::remove_all(dir);
}

TEST_CASE("loader: fault in frame() quarantines, host survives") {
    caliper::testing::FixtureHost fx;
    setenv("CALIPER_HELLO_WORLD_CRASH", "1", 1);
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(CALIPER_TEST_INSTRUMENTS_DIR);
    int i = find_by_id(L, "ai.caliperapp.hello-world");
    REQUIRE(L.launch(i, *fx.host()));
    CaliperFrameInfo fi{}; fi.struct_size = sizeof fi;
    CHECK_FALSE(L.frame(i, fi));                       // fault -> quarantined
    CHECK(L.at(i).status == InstrumentStatus::Quarantined);
    // POSIX guard reports "SIGSEGV (...)", the Windows guard "SEH exception 0x...".
    CHECK((L.at(i).status_text.find("SIG") != std::string::npos ||
           L.at(i).status_text.find("SEH") != std::string::npos));
    unsetenv("CALIPER_HELLO_WORLD_CRASH");
    // The host (this test process) is alive to assert all of the above.
}

TEST_CASE("loader: a path-escaping manifest id is a Failed card, never a data dir") {
    // The id becomes <data_root>/<id>: "../x" would land the instrument's sandbox
    // (and create_directories at launch) outside the data root. Such ids are
    // refused before any path is built; the card still has a title (fname).
    caliper::testing::FixtureHost fx;
    fs::path dir = caliper_test::unique_temp_path("caliper-badid");
    fs::create_directories(dir);
    const char* ids[] = {"../../caliper-escaped", "a..b", "Dev.Caliper.Hello",
                         "dev.under_score", "a/b", ".lead", "trail."};
    int n = 0;
    for (const char* id : ids) {
        std::ofstream(dir / ("bad" + std::to_string(n++) + ".caliper.toml")) <<
            "[instrument]\nid=\"" << id << "\"\nname=\"Bad\"\nversion=\"1.0.0\"\n"
            "[compat]\nabi_epoch=4\n";
    }
    InstrumentLoader L(caps(), CALIPER_TEST_DATA_ROOT);
    L.scan(dir.string());
    REQUIRE(L.count() == n);
    for (int i = 0; i < L.count(); i++) {
        CAPTURE(L.at(i).manifest.name);
        CHECK(L.at(i).status == InstrumentStatus::Failed);
        CHECK(L.at(i).status_text.find("id") != std::string::npos);
        CHECK(L.at(i).data_dir.empty());
        CHECK_FALSE(L.launch(i, *fx.host()));          // Failed is not Ready
    }
    // Nothing escaped: the sibling the first id pointed at does not exist.
    const fs::path escaped =
        fs::path(CALIPER_TEST_DATA_ROOT).parent_path().parent_path() /
        "caliper-escaped";
    CHECK_FALSE(fs::exists(escaped));
    fs::remove_all(dir);
}

TEST_CASE("loader: descriptor-required service missing refuses with the friendly card") {
    // The manifest only admits to ui.v1, but hello_world's DESCRIPTOR declares
    // {ui.v1, log.v1} — the binary's own list is the one that must hold. A
    // host without log.v1 passes the pre-dlopen manifest check (Ready), then
    // refuses at launch with the same card text negotiate() would have used.
    caliper::testing::FixtureHost fx;
    fs::path dir = caliper_test::unique_temp_path("caliper-underdeclared");
    fs::create_directories(dir);
    fs::copy_file(fs::path(CALIPER_TEST_INSTRUMENTS_DIR) / lib_name("hello_world"),
                  dir / lib_name("hello_world"), fs::copy_options::overwrite_existing);
    std::ofstream(dir / "hello_world.caliper.toml") <<
        "[instrument]\nid=\"ai.caliperapp.hello-world\"\nname=\"Hello World\"\nversion=\"0.1.0\"\n"
        "[compat]\nabi_epoch=4\n[services]\nrequired=[\"caliper.ui.v1\"]\n";
    InstrumentLoader L(HostCaps{4, "0.6.0", {"caliper.ui.v1"}}, CALIPER_TEST_DATA_ROOT);
    L.scan(dir.string());
    REQUIRE(L.count() == 1);
    CHECK(L.at(0).status == InstrumentStatus::Ready);      // manifest list passes
    CHECK_FALSE(L.launch(0, *fx.host()));              // descriptor list fails
    CHECK(L.at(0).status == InstrumentStatus::Refused);
    CHECK(L.at(0).status_text.find("caliper.log.v1") != std::string::npos);
    CHECK(L.at(0).status_text.find("Requires a capability") != std::string::npos);
    CHECK(count_log(fx, "hello_world.on_init") == 0);  // never initialized
    L.close_all();
    std::error_code ec;
    fs::remove_all(dir, ec);
}

// ---------------------------------------------------------------------------
// Data-schema stamp (docs/development/compatibility-and-epochs.md, "The version of each
// instrument's stored data").
// ---------------------------------------------------------------------------

// A new folder of this run's own under the system temp dir (test_temp.h),
// removed when the case ends.
struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name)
        : path(caliper_test::unique_temp_path("caliper-test-" + name)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Copies the hello_world fixture's library into `dir` as <stem> beside a manifest
// for ai.caliperapp.hello-world 0.1.0 (what its descriptor says) plus `extra` TOML.
static void hello_world_copy(const fs::path& dir, const std::string& stem,
                             const std::string& extra = "") {
    fs::create_directories(dir);
    fs::copy_file(fs::path(CALIPER_TEST_INSTRUMENTS_DIR) / lib_name("hello_world"),
                  dir / lib_name(stem), fs::copy_options::overwrite_existing);
    std::ofstream(dir / (stem + ".caliper.toml")) <<
        "[instrument]\nid=\"ai.caliperapp.hello-world\"\nname=\"Hello World\"\nversion=\"0.1.0\"\n"
        "[compat]\nabi_epoch=4\n[services]\nrequired=[\"caliper.ui.v1\"]\n" << extra;
}

TEST_CASE("data stamp: read, raise, never lowered") {
    TempDir t("stamp");
    const std::string d = (t.path / "data").string();
    CHECK(read_data_schema_stamp(d) == 0);
    CHECK(raise_data_schema_stamp(d, 2));
    CHECK(read_data_schema_stamp(d) == 2);
    CHECK(raise_data_schema_stamp(d, 1));      // lower: kept at 2
    CHECK(read_data_schema_stamp(d) == 2);
    CHECK(raise_data_schema_stamp(d, 5));
    CHECK(read_data_schema_stamp(d) == 5);
    CHECK_FALSE(fs::exists(fs::path(d) / (std::string(kDataStampName) + ".tmp")));
    std::ofstream(fs::path(d) / kDataStampName) << "schema = {{{";
    CHECK(read_data_schema_stamp(d) == 0);     // damaged: ignored
}

TEST_CASE("data stamp: concurrent raises keep the highest schema") {
    // Writers race on one folder, as two processes opening the same instrument
    // data would; each has its own temporary file, and the stamp ends at the
    // highest schema any of them recorded.
    for (int round = 0; round < 20; round++) {
        TempDir t("stamp-race");
        const std::string d = (t.path / "data").string();
        std::vector<std::thread> writers;
        bool ok[8] = {};
        for (int i = 0; i < 8; i++)
            writers.emplace_back([&, i] { ok[i] = raise_data_schema_stamp(d, (uint32_t)(i + 1)); });
        for (auto& w : writers) w.join();
        for (bool b : ok) CHECK(b);
        CHECK(read_data_schema_stamp(d) == 8);
        int leftovers = 0;   // only the stamp and its lock file remain
        for (const auto& e : fs::directory_iterator(d))
            leftovers += e.path().filename() != kDataStampName &&
                         e.path().filename() != ".caliper-data.lock";
        CHECK(leftovers == 0);
    }
}

TEST_CASE("data stamp: raise succeeds while the stamp is held open for reading") {
    // Hold the stamp open for reading while a raise replaces it. On Windows,
    // MoveFileExW(MOVEFILE_REPLACE_EXISTING) fails with ERROR_ACCESS_DENIED even
    // when the open handle specifies FILE_SHARE_DELETE. POSIX-semantics rename
    // through SetFileInformationByHandle(FileRenameInfoEx) replaces the
    // directory entry without disturbing the open handle or leaving temp files.
    TempDir t("stamp-held-open");
    const std::string d = (t.path / "data").string();
    REQUIRE(raise_data_schema_stamp(d, 1));
    const fs::path stamp = fs::path(d) / kDataStampName;

    auto count_leftovers = [&] {
        int leftovers = 0;
        for (const auto& e : fs::directory_iterator(d))
            leftovers += e.path().filename() != kDataStampName &&
                         e.path().filename() != ".caliper-data.lock";
        return leftovers;
    };

#ifdef _WIN32
    struct HandleGuard {
        HANDLE h = INVALID_HANDLE_VALUE;
        ~HandleGuard() {
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
    };
    const std::wstring wstamp = stamp.wstring();
    HandleGuard held{CreateFileW(
        wstamp.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
    REQUIRE(held.h != INVALID_HANDLE_VALUE);

    CHECK(raise_data_schema_stamp(d, 2));
    CHECK(read_data_schema_stamp(d) == 2);
    CHECK(count_leftovers() == 0);

    // The pre-existing handle still reads the unlinked schema-1 contents.
    char buf[256] = {};
    DWORD got = 0;
    CHECK(ReadFile(held.h, buf, (DWORD)(sizeof(buf) - 1), &got, nullptr) != 0);
    CHECK(std::string(buf, got).find("schema = 1") != std::string::npos);

    CloseHandle(held.h);
    held.h = INVALID_HANDLE_VALUE;
#else
    std::ifstream held(stamp, std::ios::binary);
    REQUIRE(held.good());

    CHECK(raise_data_schema_stamp(d, 2));
    CHECK(read_data_schema_stamp(d) == 2);
    CHECK(count_leftovers() == 0);

    std::ostringstream old_text;
    old_text << held.rdbuf();
    CHECK(old_text.str().find("schema = 1") != std::string::npos);
    held.close();
#endif
    CHECK(read_data_schema_stamp(d) == 2);
}

TEST_CASE("data stamp: concurrent readers do not fail raises") {
    // Forces contention between read_data_schema_stamp() and
    // raise_data_schema_stamp() on one folder. Readers and writers must
    // serialize under the stamp lock so a reader never blocks a replacement or
    // observes a missing or regressed stamp.
    TempDir t("stamp-rw-race");
    const std::string d = (t.path / "data").string();
    REQUIRE(raise_data_schema_stamp(d, 1));

    constexpr int kReaders = 4;
    constexpr uint32_t kRaises = 64;
    std::atomic<int> ready{0};
    std::atomic<bool> done{false};
    int reads[kReaders] = {};
    int zero_reads[kReaders] = {};
    int regressions[kReaders] = {};
    int out_of_range[kReaders] = {};

    std::vector<std::thread> readers;
    for (int r = 0; r < kReaders; r++) {
        readers.emplace_back([&, r] {
            uint32_t prev = 0;
            bool signaled = false;
            while (!done.load(std::memory_order_acquire)) {
                const uint32_t v = read_data_schema_stamp(d);
                reads[r]++;
                if (v == 0) zero_reads[r]++;
                if (v > kRaises) out_of_range[r]++;
                if (v < prev) regressions[r]++;
                if (v > prev) prev = v;
                if (!signaled) {
                    signaled = true;
                    ready.fetch_add(1, std::memory_order_release);
                }
                std::this_thread::yield();
            }
        });
    }

    while (ready.load(std::memory_order_acquire) < kReaders)
        std::this_thread::yield();

    int failed_raises = 0;
    for (uint32_t s = 2; s <= kRaises; s++) {
        if (!raise_data_schema_stamp(d, s)) failed_raises++;
    }

    done.store(true, std::memory_order_release);
    for (auto& rd : readers) rd.join();

    CHECK(failed_raises == 0);
    CHECK(read_data_schema_stamp(d) == kRaises);
    for (int r = 0; r < kReaders; r++) {
        CHECK(reads[r] > 0);
        CHECK(zero_reads[r] == 0);
        CHECK(regressions[r] == 0);
        CHECK(out_of_range[r] == 0);
    }
    int leftovers = 0;
    for (const auto& e : fs::directory_iterator(d))
        leftovers += e.path().filename() != kDataStampName &&
                     e.path().filename() != ".caliper-data.lock";
    CHECK(leftovers == 0);
}

TEST_CASE("data stamp: raised before initialize(), even when it fails") {
    caliper::testing::FixtureHost fx;
    TempDir t("stamp-init");
    hello_world_copy(t.path / "instruments", "hello_world", "[data]\nschema=2\n");
    const std::string data_root = (t.path / "data").string();
    setenv("CALIPER_HELLO_WORLD_INIT_FAIL", "1", 1);
    InstrumentLoader L(caps(), data_root);
    L.scan((t.path / "instruments").string());
    REQUIRE(L.count() == 1);
    REQUIRE(L.at(0).status == InstrumentStatus::Ready);
    CHECK_FALSE(L.launch(0, *fx.host()));
    unsetenv("CALIPER_HELLO_WORLD_INIT_FAIL");
    CHECK(L.at(0).status_text == "initialize() returned false");
    CHECK(read_data_schema_stamp(data_root + "/ai.caliperapp.hello-world") == 2);
    L.close_all();
}

TEST_CASE("data stamp: an instrument without a schema writes no stamp") {
    caliper::testing::FixtureHost fx;
    TempDir t("stamp-none");
    hello_world_copy(t.path / "instruments", "hello_world");
    const std::string data_root = (t.path / "data").string();
    InstrumentLoader L(caps(), data_root);
    L.scan((t.path / "instruments").string());
    REQUIRE(L.launch(0, *fx.host()));
    CHECK(fs::is_directory(data_root + "/ai.caliperapp.hello-world"));
    CHECK_FALSE(fs::exists(fs::path(data_root) / "ai.caliperapp.hello-world" / kDataStampName));
    L.close_all();
}

TEST_CASE("data stamp: a lower schema is refused before dlopen") {
    TempDir t("stamp-refuse");
    fs::create_directories(t.path / "instruments");
    std::ofstream(t.path / "instruments" / "old.caliper.toml") <<
        "[instrument]\nid=\"x.old\"\nname=\"Old\"\nversion=\"1.0.0\"\n"
        "[compat]\nabi_epoch=4\n[data]\nschema=2\n";
    std::ofstream(t.path / "instruments" / lib_name("old")) << "never opened";
    const std::string data_root = (t.path / "data").string();
    REQUIRE(raise_data_schema_stamp(data_root + "/x.old", 3));
    InstrumentLoader L(caps(), data_root);
    L.scan((t.path / "instruments").string());
    REQUIRE(L.count() == 1);
    CHECK(L.at(0).status == InstrumentStatus::Refused);
    CHECK(L.at(0).status_text == "Stored data is schema 3; this instrument reads schema 2.");
}

TEST_CASE("data stamp: checked again at launch, before dlopen") {
    caliper::testing::FixtureHost fx;
    TempDir t("stamp-relaunch");
    hello_world_copy(t.path / "instruments", "hello_world", "[data]\nschema=2\n");
    const std::string data_root = (t.path / "data").string();
    InstrumentLoader L(caps(), data_root);
    L.scan((t.path / "instruments").string());
    REQUIRE(L.at(0).status == InstrumentStatus::Ready);
    // Another copy (or process) raised the stamp after the scan.
    REQUIRE(raise_data_schema_stamp(data_root + "/ai.caliperapp.hello-world", 4));
    CHECK_FALSE(L.launch(0, *fx.host()));
    CHECK(L.at(0).status == InstrumentStatus::Refused);
    CHECK(L.at(0).status_text == "Stored data is schema 4; this instrument reads schema 2.");
    CHECK(L.at(0).handle == nullptr);          // never opened
    CHECK(count_log(fx, "hello_world.on_init") == 0);
}

TEST_CASE("loader: libtorch and UI-stack refusals come before dlopen") {
    TempDir t("pins");
    fs::create_directories(t.path);
    std::ofstream(t.path / "t.caliper.toml") <<
        "[instrument]\nid=\"x.torch\"\nname=\"T\"\nversion=\"1.0.0\"\n"
        "[compat]\nabi_epoch=4\ntorch=\"2.5.1\"\n";
    std::ofstream(t.path / "u.caliper.toml") <<
        "[instrument]\nid=\"x.ui\"\nname=\"U\"\nversion=\"1.0.0\"\n"
        "[compat]\nabi_epoch=4\n[build]\nui_stack=\"ffff0000ffff0000\"\n";
    std::ofstream(t.path / lib_name("t")) << "never opened";
    std::ofstream(t.path / lib_name("u")) << "never opened";
    HostCaps c = caps();
    c.ui_stack_hash = "0000ffff0000ffff";
    InstrumentLoader L(c, (t.path / "data").string());
    L.scan(t.path.string());
    REQUIRE(L.count() == 2);
    const int ti = find_by_id(L, "x.torch"), ui = find_by_id(L, "x.ui");
    CHECK(L.at(ti).status == InstrumentStatus::Refused);
    CHECK(L.at(ti).status_text == "Built against libtorch 2.5.1; this host provides no libtorch.");
    CHECK(L.at(ui).status == InstrumentStatus::Refused);
    CHECK(L.at(ui).status_text.find("UI stack ffff0000ffff") != std::string::npos);
}
