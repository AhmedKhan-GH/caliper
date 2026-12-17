#pragma once
// caliper_builder: the recent steps that the app keeps for the sources of
// the open blueprint, and the time cursor over them
// (design/instrument-interface.md, section Time Transport).
//
// The app keeps each source's value after its longest reference-free prefix
// of steps, one value for each step, up to the source's depth (`history`,
// or 64 for a live tensor source without `from`). All retained runs share a budget. The
// active run shortens its largest rings first, and then evicts the oldest
// inactive runs when their data exceeds the remaining budget. Raw live
// snapshots survive blueprint changes and fill newly bound source rings: the
// raw ring of a view keeps the largest depth that any instrument of the open
// project requests for it, at least 64, from the attachment on (rule G3). The
// raw ring of a legacy evaluation view keeps its newest reply. An owned
// evaluation keeps one complete record at each declared step across its roles.
// Saved instruments recover their evaluation rings after another opens.
//
// The cursor is the built-in state "cursor": the step the panels show. It is
// live when a blueprint opens and then moves to each new step; held, it stays.
//
// Threads: the live transport appends on its receive thread, commands read and
// move the cursor on the command thread; every member function takes its own
// lock. The session creates one StepHistory (Session::history()), and
// history.cpp defines it.
//
// The step history also keeps the versions of each published resource of
// the open blueprint's programs, under "<program>/<resource>"
// (design/programmable-graphics.md, Kept Versions), beside the sources'
// kept steps, so that the step cursor scrubs them too.
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/blueprint/blueprint.h>

namespace caliper_builder {

class ValueStore;

inline constexpr std::int64_t kDefaultLiveDepth = 64;
// Total history memory budget floor: 768 MiB (512 MiB published resources +
// 256 MiB step sources). At runtime StepHistory scales as 2% of physical RAM
// with this floor and no upper ceiling; override with CALIPER_HISTORY_BUDGET.
inline constexpr std::uint64_t kHistoryBudgetFloorBytes = std::uint64_t(768) << 20;
inline constexpr std::uint64_t kHistoryBudgetBytes = kHistoryBudgetFloorBytes;
std::uint64_t history_budget_bytes();
std::uint64_t history_budget_bytes(std::uint64_t ram_bytes);
// The most that one source keeps is 128 MiB. A raw
// activation of 512 by 4096 values (8 MiB a step) thus keeps 16 steps and
// leaves the rest of the budget to the other sources; a reduce step before
// the source's history point keeps more.
inline constexpr std::uint64_t kHistorySourceBytes = std::uint64_t(128) << 20;

// The kept versions of one published resource: `keep` of the piece's
// resource, 256 when absent and at most 4,096.
inline constexpr std::uint32_t kResourceKeepDefault = 256;
inline constexpr std::uint32_t kResourceKeepMax = 4096;
// All resources together keep at most 512 MiB. Sources share at least the
// remaining 256 MiB. Over the resource limit, the
// largest rings thin first, then rings drop their oldest versions down to
// one each, and a version that still does not fit is not kept.
inline constexpr std::uint64_t kHistoryResourceBytes = blueprint::piece_limits::kPublishedBytesMax;
// The resources that the history keeps for one program, as many as a piece
// has, and for all programs together, as many as 16 programs of a producer
// (CALIPER_NET_MAX_PROGRAMS) publish. A version of another resource is not kept.
inline constexpr std::size_t kResourceRingsPerProgram = blueprint::piece_limits::kResources;
inline constexpr std::size_t kResourceRingsMax = 16 * kResourceRingsPerProgram;

// One field of a resource's element as program.read gives it: its WGSL type
// (f32, i32, u32, vec2<f32>, vec4<f32>, vec2<u32> or vec4<u32>) and its byte
// offset in the element.
struct ResourceField {
    std::string name;
    std::string type;
    std::uint32_t offset = 0;
};

// One version of a published resource: the valid elements that a derive pass
// wrote at a step of the run, as RESOURCE carried them.
struct ResourceVersion {
    std::int64_t step = 0;
    std::uint32_t count = 0;                 // valid elements
    std::uint32_t stride = 0;                // bytes of one element
    std::uint32_t width = 0, height = 0;     // a texture's size; 0 for a buffer
    std::string format;                      // a texture's format; empty for rgba8unorm or a buffer
    std::optional<std::uint32_t> elements;   // a buffer of narrow elements: their count; count holds the words
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;   // count * stride bytes, shared with readers
    // The history's number of the version, which differs for a version that
    // replaces another at the same step (append_resource() sets it).
    std::uint64_t serial = 0;
    std::uint64_t nbytes() const { return bytes ? bytes->size() : 0; }
};

// What one resource keeps, for program.read.
struct KeptResource {
    std::string key;                         // "<program>/<resource>"
    std::int64_t first = 0, last = 0;        // the oldest and newest kept step
    std::int64_t versions = 0;
    std::uint32_t keep = kResourceKeepDefault;
    std::int64_t stride = 0;                 // the thinning stride in steps; 0 while every version is kept
    std::uint64_t bytes = 0;
    std::vector<ResourceField> fields;       // the element's fields; empty when not known
};

// The fields of the cursor (design/instrument-interface.md, Cursor).
struct CursorState {
    std::int64_t step = 0;
    std::int64_t first = 0;     // the oldest step that any source keeps
    std::int64_t latest = 0;    // the newest step that the app received
    bool live = true;
    bool playing = false;
    double speed = 10;          // steps per second of play, 0.1 to 1,000
};
nlohmann::json cursor_json(const CursorState& cursor);

// The cursor's moves over a sorted list of kept steps, as StepHistory makes them, for a host that keeps
// its steps elsewhere (the browser's mirror of the session): the kept step nearest a step (the older one
// on a tie), cursor.set, a move by `count` kept steps, and a playing cursor advanced by a frame's time,
// which goes live at `latest`. `play` holds the fraction of a step that a playing cursor has advanced.
// The caller then keeps the cursor within its first and latest steps.
std::int64_t nearest_kept_step(const std::vector<std::int64_t>& kept, std::int64_t step);
void cursor_set(const std::vector<std::int64_t>& kept, const CursorState& wanted, CursorState* cursor, double* play);
void cursor_step(const std::vector<std::int64_t>& kept, std::int64_t count, CursorState* cursor, double* play);
void cursor_tick(double seconds, CursorState* cursor, double* play);

// The depth that the sources of `blueprint` request for each live catalog id,
// the largest of the sources that read it (history_depth() of each source that
// keeps steps), for StepHistory::retain_depths().
std::map<std::string, std::int64_t> requested_depths(const blueprint::Blueprint& blueprint);

// What one source keeps, for cursor.get.
struct KeptSource {
    std::string id;
    std::int64_t first = 0, last = 0;     // the oldest and newest kept step
    std::int64_t steps = 0;               // how many it keeps now
    std::int64_t requested = 0;           // its depth before the budget
    std::uint64_t bytes = 0;
    // Why it keeps fewer steps than it requests, naming the source and the
    // reduce step that keeps more; empty when it keeps them all.
    std::string note;
};

// What a page reads from the step history and how it moves the cursor: the calls of the blueprint
// runtime and of the references (chain_hooks.h). StepHistory is the app's form; a host that keeps
// no steps of its own can give another. The calls are those of StepHistory below.
class StepHistorySource {
public:
    virtual ~StepHistorySource() = default;
    virtual std::string run() const = 0;
    virtual std::optional<ResourceVersion> resource_at(const std::string& key, std::int64_t step) const = 0;
    virtual std::vector<ResourceVersion> resource_versions(const std::string& key) const = 0;
    virtual std::vector<KeptResource> kept_resources() const = 0;
    virtual std::optional<std::pair<std::int64_t, TensorData>> at(const std::string& source, std::int64_t step) const = 0;
    virtual std::optional<RetainedEvaluation> evaluation_at(const std::string& catalog, std::int64_t step) const {
        const auto value = at(catalog, step);
        if (!value) return std::nullopt;
        return RetainedEvaluation{value->first, 1, value->second};
    }
    virtual std::vector<std::pair<std::int64_t, TensorData>> window(const std::string& source, std::int64_t lo,
                                                                    std::int64_t hi) const = 0;
    virtual std::vector<std::int64_t> kept_steps() const = 0;
    virtual CursorState cursor() const = 0;
    // The cursor for the data in the frame. A remote frame can lag behind a local cursor move.
    virtual CursorState frame_cursor() const { return cursor(); }
    virtual CursorState set_cursor(const CursorState& wanted) = 0;
    virtual CursorState step_cursor(std::int64_t count) = 0;
    virtual void tick(double seconds) = 0;
    // A copy of the kept steps and the cursor (StepHistory::clone()).
    virtual std::unique_ptr<StepHistorySource> copy() const = 0;
};

// The corrections of one update of a stamped live series: each step that an
// overlapping message changed, with the last value that the series now has at
// that step, or no value when the step is gone. `previous_last` and `last` are
// the last stamp of the rewritten part before and after the update.
struct SeriesCorrections {
    std::map<std::int64_t, std::optional<float>> values;
    std::optional<std::int64_t> previous_last;
    std::optional<std::int64_t> last;
};

// What series_events() reports.
struct SeriesEvents {
    // The positions in `tail` of the values that started a new epoch, in their order.
    std::vector<std::size_t> restarts;
    // StepHistory::epoch() after the call.
    std::uint64_t epoch = 0;
    // Another source began a new epoch after the caller read `seen_epoch`: the values that
    // the caller saw before this update belong to the epoch before.
    bool foreign = false;
};

// What sync_series() reports of one stamped live series.
struct SeriesSync {
    // The memory pressure handler suspended refills (shrink_for_pressure()), so the rings
    // keep only the values that arrive.
    bool suspended = false;
    // The first step that a ring keeps when the budget gives it fewer steps than it
    // requests and than the series has; nullopt when no ring is cut short.
    std::optional<std::int64_t> budget_first;
    // The oldest step that every ring over the series keeps; nullopt when a ring is empty.
    std::optional<std::int64_t> first_kept;
    // A new epoch began after the caller read `seen_epoch`: nothing was written.
    bool skipped = false;
};

class StepHistory : public StepHistorySource {
public:
    explicit StepHistory(std::uint64_t budget_bytes = history_budget_bytes());
    ~StepHistory();
    StepHistory(const StepHistory&) = delete;
    StepHistory& operator=(const StepHistory&) = delete;

    // The total byte budget this history shares across sources and published
    // resources.
    std::uint64_t budget_bytes() const;

    // Drops older kept steps and resource versions when OS memory pressure
    // reaches warning or critical, keeping the cursor step (when held) and
    // the latest step per ring.
    // Until resume_after_pressure(), sync_series() does not refill what the
    // pressure dropped. series_events() still keeps the values that arrive.
    void shrink_for_pressure();
    // The pressure returned to normal: the next sync_series() refills each ring.
    void resume_after_pressure();

    // Sets each source's depth and history point from the blueprint, keeps what
    // still fits and clears what changed. A saved instrument's evaluation rings survive
    // another saved instrument opening, without mixing their source shapes. Other
    // source rings rebuild from the raw snapshots kept while the instrument was closed.
    // The versions of a resource of a program that the blueprint no longer has, or
    // that pins another piece, are dropped.
    // When supplied, values must outlive this history. Copies keep the resolved range.
    void configure(const blueprint::Blueprint& blueprint, const std::string& instrument_id = {},
                   const ValueStore* values = nullptr);
    // Compute programs that serve other instruments of this workspace keep
    // their published versions across blueprint changes, within the same budget.
    void retain_programs(const std::vector<blueprint::Program>& programs);
    // The largest depth that any instrument of the open project requests for
    // each live catalog id (requested_depths() of each saved blueprint): the
    // raw ring of that view keeps at least that many steps, from the
    // attachment on and while the instrument is closed, so that opening it
    // fills its rings with every step it asks for (rule G3). The raw ring of
    // an evaluation view keeps only its newest reply, because no ring seeds
    // from it.
    void retain_depths(std::map<std::string, std::int64_t> depths);
    // Select a managed run. Inactive runs share this history's memory budget.
    // The oldest inactive run is evicted when the combined data exceeds it.
    void select_run(const std::string& run);
    std::string run() const override;
    std::uint64_t retained_bytes() const;
    struct RetainedView {
        std::int64_t step = 0;
        TensorData value;
        std::uint32_t kind = 0;
        std::vector<std::string> dims;
    };
    std::map<std::string, RetainedView> latest_views() const;
    // Clear the active run and all inactive runs.
    void clear();

    // A new value of a live view at a step: the stamp's step, else the run's
    // step at arrival. Each source whose root is `catalog_id` keeps it; a
    // value of the newest step replaces it. A step below the newest step of
    // the same view starts a new epoch: every source forgets its kept steps
    // after that step before the value is kept, and a cursor held after it
    // goes live.
    void append(const std::string& catalog_id, std::int64_t step, const TensorData& value);
    // The newest value of a live series at a step. A series keeps its own
    // ring of values without their steps, so only a source over it that
    // states `history` keeps these, as 0-d values, and a window over that
    // source gives each value with its step.
    void append_series(const std::string& catalog_id, std::int64_t step, double value);

    // Retains an attached view before any blueprint binds it. Raw snapshots
    // share the source and total budgets and survive blueprint changes.
    // A series retains its newest scalar. configure() fills new source rings
    // from these snapshots, with the source's transforms and history depth.
    void append_view(const std::string& catalog_id, std::int64_t step,
                     const TensorData& value, bool series = false,
                     std::uint32_t kind = 0, std::vector<std::string> dims = {});
    // Reserve the payload of incomplete columns before assembly. Completed
    // tensors move from this reservation into the raw view under the same lock.
    bool reserve_frames(const std::string& catalog_id, std::uint64_t bytes);
    // Fill the archive from stamped frames, also when newer snapshots arrived
    // first. Backfill never starts an epoch or changes the live append boundary.
    void refill_view(const std::string& catalog_id, std::uint32_t kind,
                     const std::map<std::int64_t, TensorData>& frames, std::uint64_t pending_bytes);
    void forget_view(const std::string& catalog_id);
    // How many new epochs began so far. A series whose view still holds values
    // from before a new epoch must not put them back: the caller compares this
    // number with the one of its last look.
    std::uint64_t epoch() const;
    // The events of one update of a stamped live series. The corrections
    // replace or erase kept steps without a new epoch. Then each value that the
    // series appended since the last update (`tail` holds the stamps and
    // `tail_values` the values, in the order of their indices; INT64_MIN
    // stamps are skipped) is compared with the newest step of the series: a
    // stamp below it starts a new epoch, as append() describes, and the value
    // is kept at its step. This is the one rule for a run that restarts within
    // an attachment. The call holds the lock for all of the values, so a new
    // epoch of another thread comes before all of them or after all of them.
    // `seen_epoch` is epoch() as the caller read it before it looked at the series.
    SeriesEvents series_events(const std::string& catalog_id, std::uint32_t kind,
                               const SeriesCorrections& corrections, const std::vector<std::int64_t>& tail,
                               const std::vector<float>& tail_values, std::uint64_t seen_epoch);
    // Gives each ring over a stamped live series (the raw ring and each source
    // that states `history`) the series' content: `steps` ascending without
    // repeats, one value for each step of the current epoch. Entries from
    // `changed_from` on are new or changed since the last call. A ring that
    // already holds the entries before `changed_from` receives the rest. Any
    // other ring (a new or deeper ring, a ring after memory pressure) receives
    // all of the content. The call erases nothing: series_events() keeps each
    // appended value and erases the steps that a correction or a new epoch
    // takes away, so this call only refills. `changed_from` ==
    // steps.size() only checks the rings, at the cost of a few lookups.
    // `seen_epoch` is epoch() as the caller read it when it made the content:
    // when a new epoch began since (the receive thread can begin one), the
    // content can hold values of the epoch before, so nothing is written.
    SeriesSync sync_series(const std::string& catalog_id, std::uint32_t kind,
                           const std::vector<std::int64_t>& steps, const std::vector<float>& values,
                           std::size_t changed_from, std::uint64_t seen_epoch);

    // A new version of the resource `resource` of the program `program`, an
    // instance of a piece in the open blueprint (else the version is not kept), up
    // to kResourceRingsPerProgram resources of a program and kResourceRingsMax
    // of all programs; the version gets a new serial.
    // `keep` is the piece's `keep` for it (0: kResourceKeepDefault), and
    // `fields` its element's fields. A version at a step below the newest
    // step of the same resource starts a new epoch, as append() does. When
    // the ring holds `keep` versions or kHistorySourceBytes, every second
    // kept version is dropped, and from then on a version is kept only when
    // its step is at least twice the former stride after the newest kept
    // one; the newest version is always there until a later one replaces it.
    // Thus the kept versions span the whole run evenly.
    void append_resource(const std::string& program, const std::string& resource, std::uint32_t keep,
                         std::vector<ResourceField> fields, ResourceVersion version);
    // The newest kept version of "<program>/<resource>" at or before `step`.
    std::optional<ResourceVersion> resource_at(const std::string& key, std::int64_t step) const override;
    std::vector<ResourceVersion> resource_versions(const std::string& key) const override;
    // What each resource keeps, by key.
    std::vector<KeptResource> kept_resources() const override;
    // Capture the metadata and version at the cursor together for the given program pins.
    std::vector<std::pair<KeptResource, ResourceVersion>> resources_at(
        const std::map<std::string, std::string>& pins, std::int64_t step) const;

    // The newest kept value of `source` at or before `step`.
    std::optional<std::pair<std::int64_t, TensorData>> at(const std::string& source, std::int64_t step) const override;
    std::optional<RetainedEvaluation> evaluation_at(const std::string& catalog, std::int64_t step) const override;
    // The kept values of `source` from `lo` to `hi`, both included, oldest first.
    std::vector<std::pair<std::int64_t, TensorData>> window(const std::string& source, std::int64_t lo,
                                                            std::int64_t hi) const override;
    std::vector<KeptSource> kept() const;
    // The union of kept source and resource steps within the usable range.
    // A required UI window limits the range to steps all timed bindings can serve.
    std::vector<std::int64_t> kept_steps() const override;

    CursorState cursor() const override;
    // Moves the cursor as cursor.set does; a step outside the kept steps
    // goes to the nearest kept step. Returns the cursor it took.
    CursorState set_cursor(const CursorState& wanted) override;
    // Moves the cursor by `count` kept steps.
    CursorState step_cursor(std::int64_t count) override;
    // Advances a playing cursor by the frame's time; at the newest step it
    // becomes live. Called once a frame.
    void tick(double seconds) override;

    // Clones kept step rings, resource rings, and cursor state into an isolated
    // StepHistory (used by non-mutating offscreen gesture replay).
    std::unique_ptr<StepHistory> clone() const;
    std::unique_ptr<StepHistorySource> copy() const override;

private:
    friend struct AcceptedEvaluations;

    void append_to(const std::string& catalog_id, std::int64_t step, const TensorData& value,
                   bool declared_only, bool retain_view = false,
                   std::uint32_t kind = 0, std::vector<std::string> dims = {});

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_builder
