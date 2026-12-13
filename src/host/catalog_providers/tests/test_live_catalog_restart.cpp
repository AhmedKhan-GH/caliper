// A run that restarts within one attachment, a correction and a series view that the sender
// makes again: the kept steps of each sequence are those of the rule that decides a restart,
// StepHistory's newest step of each series with new_epoch(). Each expected state is the state
// that the tail append of stamped series left before the per-frame reconcile replaced it
// (issue #370 lists the sequences whose state is not the wanted one).
#include <doctest/doctest.h>

#include "catalog_providers/live_catalog.h"

#include <caliper/live_views.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/session/history.h>

#include <optional>
#include <string>
#include <vector>

using namespace caliper_host;
using namespace caliper_builder;

namespace {

struct Restart {
    StepHistory history;
    LiveCatalog catalog;
    std::uint64_t updates = 0;
    Restart() : catalog(options()) {
        const auto parsed = blueprint::parse_toml(
            "caliper_blueprint = 4\n[[source]]\nid = 'act'\ncatalog = 'live:act'\nhistory = 64\n"
            "[[source]]\nid = 'quiet'\ncatalog = 'live:quiet'\nhistory = 64\n");
        REQUIRE(parsed.ok());
        history.configure(parsed.blueprint);
    }
    LiveCatalog::Options options() {
        LiveCatalog::Options o;
        o.history = &history;
        return o;
    }
    // One frame of a stamped series: its values are their indices in the view unless given.
    struct Series {
        std::string name;
        std::vector<std::int64_t> stamps;
        std::vector<float> values;
        std::uint64_t total = 0;
        std::optional<std::int64_t> histogram_step;   // a histogram view with this step stamp instead
    };
    static Series histogram(const std::string& name, std::int64_t step) {
        Series s;
        s.name = name;
        s.values = {1, 2};
        s.histogram_step = step;
        return s;
    }
    std::vector<std::vector<float>> held;
    void frame(std::vector<Series> list) {
        ++updates;
        held.clear();
        held.reserve(list.size());
        std::vector<LiveCatalog::ViewFrame> frames;
        for (Series& s : list) {
            if (s.values.empty())
                for (std::size_t i = 0; i < s.stamps.size(); ++i) s.values.push_back(float(i));
            held.push_back(s.values);
            LiveCatalog::ViewFrame f;
            f.name = s.name;
            if (s.histogram_step) {
                f.kind = CALIPER_LIVE_KIND_HISTOGRAM;
                f.updates = updates;
                f.has_payload = true;
                f.dtype = DType::f32;
                f.shape = {static_cast<std::int64_t>(held.back().size())};
                f.data = reinterpret_cast<const std::uint8_t*>(held.back().data());
                f.payload_bytes = held.back().size() * 4;
                f.step = s.histogram_step;
                frames.push_back(std::move(f));
                continue;
            }
            f.kind = CALIPER_LIVE_KIND_SERIES;
            f.updates = updates;
            f.has_payload = !s.stamps.empty();
            f.dtype = DType::f32;
            f.shape = {static_cast<std::int64_t>(held.back().size())};
            f.data = f.has_payload ? reinterpret_cast<const std::uint8_t*>(held.back().data()) : nullptr;
            f.payload_bytes = held.back().size() * 4;
            f.series_total = s.total ? s.total : held.back().size();
            f.series_steps = s.stamps;
            if (!s.stamps.empty() && s.stamps.back() != INT64_MIN) f.step = s.stamps.back();
            frames.push_back(std::move(f));
        }
        catalog.apply(true, "s1", frames);
    }
    // "step=value ..." of a source, then the cursor's newest step.
    std::string kept(const std::string& source) const {
        std::string out;
        for (const auto& [step, value] : history.window(source, 0, 1 << 20))
            out += std::to_string(step) + "=" + std::to_string(static_cast<long long>(value.element(0))) + " ";
        return out;
    }
    std::string state() const {
        return "act: " + kept("act") + "| quiet: " + kept("quiet") + "| latest " + std::to_string(history.cursor().latest);
    }
};

}  // namespace

#define EXPECT_STATE(r, expected)             \
    do {                                      \
        const std::string actual = (r).state(); \
        CHECK_MESSAGE(actual == std::string(expected), "state: \"" << actual << "\""); \
    } while (0)

TEST_CASE("restart: the first value of a second series after another series restarted the run") {
    Restart r;
    r.frame({{"act", {0, 5}}, {"quiet", {0, 8}}});
    r.frame({{"act", {0, 5, 1, 2, 3, 4, 5, 6}}, {"quiet", {0, 8}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 3=4 4=5 5=6 6=7 | quiet: 0=0 | latest 6");
    r.frame({{"act", {0, 5, 1, 2, 3, 4, 5, 6}}, {"quiet", {0, 8, 3}}});
    r.frame({{"act", {0, 5, 1, 2, 3, 4, 5, 6}}, {"quiet", {0, 8, 3}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 3=4 4=5 5=6 6=7 | quiet: 0=0 3=2 | latest 6");
}

TEST_CASE("restart: two series restart in the same frame") {
    Restart r;
    r.frame({{"act", {0, 5}}, {"quiet", {0, 8}}});
    r.frame({{"act", {0, 5, 1, 2, 3, 4}}, {"quiet", {0, 8, 1, 2}}});
    r.frame({{"act", {0, 5, 1, 2, 3, 4}}, {"quiet", {0, 8, 1, 2}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 3=4 4=5 | quiet: 0=0 1=2 2=3 | latest 4");
}

TEST_CASE("restart: a late value of the run before arrives after the restart") {
    Restart r;
    r.frame({{"act", {0, 5}}, {"quiet", {0, 8}}});
    r.frame({{"act", {0, 5, 1, 2}}, {"quiet", {0, 8, 9}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 | quiet: 0=0 9=2 | latest 9");
    r.frame({{"act", {0, 5, 1, 2, 3, 4, 5, 6}}, {"quiet", {0, 8, 9, 3}}});
    r.frame({{"act", {0, 5, 1, 2, 3, 4, 5, 6}}, {"quiet", {0, 8, 9, 3}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 3=4 | quiet: 0=0 3=3 | latest 3");
}

TEST_CASE("restart: the series that restarts is the second view of the frame") {
    Restart r;
    r.frame({{"quiet", {0}}, {"act", {0, 5}}});
    r.frame({{"quiet", {0, 2, 3}}, {"act", {0, 5, 1, 2, 3}}});
    r.frame({{"quiet", {0, 2, 3}}, {"act", {0, 5, 1, 2, 3}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 3=4 | quiet: 0=0 | latest 3");
}

TEST_CASE("restart: the series that restarts is the first view of the frame") {
    Restart r;
    r.frame({{"act", {0, 5}}, {"quiet", {0}}});
    r.frame({{"act", {0, 5, 1, 2, 3}}, {"quiet", {0, 2, 3}}});
    r.frame({{"act", {0, 5, 1, 2, 3}}, {"quiet", {0, 2, 3}}});
    EXPECT_STATE(r, "act: 0=0 1=2 2=3 3=4 | quiet: 0=0 2=1 3=2 | latest 3");
}

TEST_CASE("restart: a series whose next stamp is not below its last stamp of the run before") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4, 5}}, {"quiet", {2}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3}}, {"quiet", {2, 6}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3}}, {"quiet", {2, 6}}});
    EXPECT_STATE(r, "act: 0=0 1=1 2=2 3=6 | quiet: 2=0 6=1 | latest 6");
}

TEST_CASE("restart: a correction to a value of the run before the restart") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4, 5}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3, 4}, {0, 1, 2, 3, 4, 5, 30, 40}}});
    EXPECT_STATE(r, "act: 0=0 1=1 2=2 3=30 4=40 | quiet: | latest 4");
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3, 4}, {99, 1, 2, 3, 4, 5, 30, 40}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3, 4}, {99, 1, 2, 3, 4, 5, 30, 40}}});
    EXPECT_STATE(r, "act: 0=99 1=1 2=2 3=30 4=40 | quiet: | latest 4");
}

TEST_CASE("correction: the lowest step of the view loses its stamp") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3}, {10, 11, 12, 13}}});
    r.frame({{"act", {INT64_MIN, 1, 2, 3}, {10, 11, 12, 13}}});
    EXPECT_STATE(r, "act: 1=11 2=12 3=13 | quiet: | latest 3");
}

TEST_CASE("correction: the lowest step of the view moves to the next step") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3}, {10, 11, 12, 13}}});
    r.frame({{"act", {1, 1, 2, 3}, {10, 11, 12, 13}}});
    EXPECT_STATE(r, "act: 1=11 2=12 3=13 | quiet: | latest 3");
}

TEST_CASE("correction: every value of the view loses its stamp") {
    Restart r;
    r.frame({{"act", {4, 5}, {10, 11}}});
    r.frame({{"act", {INT64_MIN, INT64_MIN}, {10, 11}}});
    EXPECT_STATE(r, "act: | quiet: | latest 5");
}

TEST_CASE("correction: the last stamp is corrected down and a value follows") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4}, {10, 11, 12, 13, 14}}, {"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2, 3, 1, 2}, {10, 11, 12, 13, 14, 15}}, {"quiet", {0, 9}}});
    EXPECT_STATE(r, "act: 0=10 1=14 2=15 3=13 | quiet: 0=0 9=1 | latest 9");
}

TEST_CASE("made again: a series view begins again with earlier stamps in the next frame") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4}}, {"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2}, {20, 21, 22}}, {"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2}, {20, 21, 22}}, {"quiet", {0, 9}}});
    EXPECT_STATE(r, "act: 0=20 1=21 2=22 | quiet: 0=0 | latest 2");
}

TEST_CASE("made again: the view has no values for a frame before it begins again") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4}}, {"quiet", {0, 9}}});
    r.frame({{"act", {}}, {"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2}, {20, 21, 22}}, {"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2}, {20, 21, 22}}, {"quiet", {0, 9}}});
    EXPECT_STATE(r, "act: 0=20 1=21 2=22 | quiet: 0=0 | latest 2");
}

TEST_CASE("made again: the view leaves the listing for a frame before it begins again") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4}}, {"quiet", {0, 9}}});
    r.frame({{"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2}, {20, 21, 22}}, {"quiet", {0, 9}}});
    r.frame({{"act", {0, 1, 2}, {20, 21, 22}}, {"quiet", {0, 9}}});
    EXPECT_STATE(r, "act: 0=20 1=21 2=22 | quiet: 0=0 | latest 2");
}

TEST_CASE("first look: the view already holds a restart") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 2, 3}, {0, 1, 2, 3, 4, 5, 20, 30}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 2, 3}, {0, 1, 2, 3, 4, 5, 20, 30}}});
    EXPECT_STATE(r, "act: 0=0 1=1 2=20 3=30 | quiet: | latest 3");
}

TEST_CASE("restart: the last values of the run before arrive in the frame of the restart") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 6, 5, 6}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 6, 5, 6}}});
    EXPECT_STATE(r, "act: 0=0 1=1 2=2 3=3 4=4 5=7 6=8 | quiet: | latest 6");
}

TEST_CASE("restart: a histogram view before the series in the frame goes back first") {
    Restart r;
    r.frame({Restart::histogram("hist", 100), {"act", {99, 100}}});
    r.frame({Restart::histogram("hist", 50), {"act", {99, 100, 51, 52}}});
    r.frame({Restart::histogram("hist", 50), {"act", {99, 100, 51, 52}}});
    EXPECT_STATE(r, "act: 51=2 52=3 | quiet: | latest 52");
}

TEST_CASE("correction: a stamp of the new run moves below other kept steps") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3, 4, 5}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3, 4}, {0, 1, 2, 3, 4, 5, 30, 40}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3, 1}, {0, 1, 2, 3, 4, 5, 30, 40}}});
    r.frame({{"act", {0, 1, 2, 3, 4, 5, 3, 1}, {0, 1, 2, 3, 4, 5, 30, 40}}});
    EXPECT_STATE(r, "act: 0=0 1=40 2=2 3=30 4=4 | quiet: | latest 4");
}

TEST_CASE("correction: a stamp moves below a step that left the view") {
    Restart r;
    r.frame({{"act", {0, 1, 2, 3}, {0, 1, 2, 3}, 4}});
    r.frame({{"act", {4, 5, 6, 7}, {4, 5, 6, 7}, 8}});
    r.frame({{"act", {4, 5, 6, 2}, {4, 5, 6, 7}, 8}});
    r.frame({{"act", {4, 5, 6, 2}, {4, 5, 6, 7}, 8}});
    EXPECT_STATE(r, "act: 0=0 1=1 2=7 3=3 4=4 5=5 6=6 | quiet: | latest 7");
}

TEST_CASE("correction: only values without a stamp are rewritten before a restart") {
    Restart r;
    r.frame({{"act", {10, INT64_MIN, INT64_MIN, INT64_MIN}, {1, 2, 3, 4}, 4}});
    r.frame({{"act", {INT64_MIN, INT64_MIN, INT64_MIN, INT64_MIN}, {2, 9, 4, 5}, 5}});
    r.frame({{"act", {INT64_MIN, INT64_MIN, INT64_MIN, 5}, {9, 4, 5, 6}, 6}});
    EXPECT_STATE(r, "act: 5=6 | quiet: | latest 5");
}

// Sources of depth 64. The expected states of the next two sequences are those of the first
// version of the per-frame reconcile, which keeps more of the steps that the restarted run
// shares with the run before than the tail append did.
TEST_CASE("restart: the first look holds more values than the depth and then a restart") {
    Restart r;
    Restart::Series act{"act", {}, {}};
    for (int i = 0; i < 100; ++i) act.stamps.push_back(i);
    act.stamps.push_back(50);
    act.stamps.push_back(51);
    r.frame({act});
    r.frame({act});
    EXPECT_STATE(r, "act: 0=0 1=1 2=2 3=3 4=4 5=5 6=6 7=7 8=8 9=9 10=10 11=11 12=12 13=13 14=14 15=15 16=16 17=17 "
                    "18=18 19=19 20=20 21=21 22=22 23=23 24=24 25=25 26=26 27=27 28=28 29=29 30=30 31=31 32=32 33=33 "
                    "34=34 35=35 36=36 37=37 38=38 39=39 40=40 41=41 42=42 43=43 44=44 45=45 46=46 47=47 48=48 49=49 "
                    "50=100 51=101 | quiet: | latest 51");
}

TEST_CASE("restart: a full source receives values and then a restart in one frame") {
    Restart r;
    Restart::Series act{"act", {}, {}};
    for (int i = 0; i < 100; ++i) act.stamps.push_back(i);
    r.frame({act});
    act.stamps.insert(act.stamps.end(), {100, 101, 90});
    r.frame({act});
    r.frame({act});
    EXPECT_STATE(r, "act: 36=36 37=37 38=38 39=39 40=40 41=41 42=42 43=43 44=44 45=45 46=46 47=47 48=48 49=49 50=50 "
                    "51=51 52=52 53=53 54=54 55=55 56=56 57=57 58=58 59=59 60=60 61=61 62=62 63=63 64=64 65=65 66=66 "
                    "67=67 68=68 69=69 70=70 71=71 72=72 73=73 74=74 75=75 76=76 77=77 78=78 79=79 80=80 81=81 82=82 "
                    "83=83 84=84 85=85 86=86 87=87 88=88 89=89 90=102 | quiet: | latest 90");
}
