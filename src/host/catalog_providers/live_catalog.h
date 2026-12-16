// live_catalog.h: the views of the attached live session or stream as sources
// of the builder's catalog (design/catalog.md, the kind `live`), and their
// newest snapshots for the session's resolve (caliper_builder::
// CatalogDataSource). Host-internal; built only with CALIPER_WITH_BUILDER.
//
// One source per view: the id is `live:<view name>`, the title the name, the
// origin {session, view, view_type}, `wire` true, and once a snapshot has
// been applied the dtype and shape of the newest one, its size in `bytes`,
// `rate_hz` (new snapshots per second over the last 5 s, from two on) and
// `updated_at` (when the newest one arrived here). The payload, by kind:
//
//   heatmap     f32 [H, W]; a tiled heatmap (wire protocol v3, "Payload
//               axes") is cut back into its cells, f32 [cells, rows, cols],
//               so axis 0 is the tile dim (a layer, say) and the mosaic's
//               NaN fill is dropped
//   image       u8 [H, W, 4]
//   points      f32 [N, 3] (positions; the aux values are not given)
//   series      f32 [M], the values the view holds, oldest first
//   histogram   f32 [B], the bin counts
//
// A view that is announced but has drawn nothing yet has a null dtype and
// shape and answers catalog.no_data and resolve.waiting.
//
// THE HAND-OVER. update() runs on the frame thread once per frame, after the
// live poll (Attachment::poll()). The live core has then applied the newest
// completed snapshot of each view, and that snapshot's slot stays claimed
// until the next poll takes a newer one (live_source.h, the claim rules), so
// update() reads it in place without a lock and without ever making the
// producer wait. It copies a view's payload into a new owned TensorData when
// a newer snapshot was applied and the view is wanted (a reader asked for it
// within `wanted_ns`), or when the last copy is older than `idle_copy_ns`, or
// when there is none; a payload past `max_view_bytes` is not copied. Readers
// on any thread get the newest copy under a short mutex and share it, never
// changed afterwards; a copy is at most one frame older than the view while
// the view is wanted. The copy costs one memcpy of the payload on the frame
// thread (16 MiB for a 2048 x 2048 heatmap) once per new snapshot of a
// wanted view.
//
// generation() is the copy's number (0 before the first copy): it grows by one
// with every copy, across all views. revision() grows when a view appears or
// goes, when its kind, dtype or shape changes (for a series, which grows with
// its data, only its rank), and on attach and detach, not when snapshots
// arrive. After a detach (update with no attachment) every
// view is gone: describe() finds nothing and read() answers
// resolve.unavailable. A session that ended keeps its views and their last
// copies, as the live page keeps its last frames.
//
// Network snapshots enter StepHistory on receipt through retain_snapshot().
// Series and histograms append on the frame thread because that callback does
// not receive them. The frame thread does not append snapshot steps twice.
// Restored runs keep their catalog data after the live attachment ends.
// Thread-safe (update() from one thread at a time).
#pragma once

#include <caliper_builder/catalog/catalog.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/intervene_commands.h>
#include <caliper_builder/session/resolve.h>

#include "live/probe_history_series.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

struct CaliperCore;
namespace caliper_builder {
class EventSink;
}  // namespace caliper_builder
namespace caliper_live { class Attachment; struct Snapshot; struct Retention; }

namespace caliper_host {

struct LivePublicationState {
    bool announcing = false;
    bool ended = false;
    std::set<std::string> stopped_programs;
};

class LiveCatalog : public caliper_builder::CatalogProvider, public caliper_builder::CatalogDataSource,
                    public caliper_builder::EvaluationSource {
public:
    struct Options {
        std::uint64_t max_view_bytes = std::uint64_t(64) << 20;      // a larger payload is not copied
        std::uint64_t wanted_ns = 2000000000ull;                     // a read keeps a view fresh this long
        std::uint64_t idle_copy_ns = 1000000000ull;                  // an unwanted view is copied this often
        std::uint64_t rate_window_ns = 5000000000ull;                // rate_hz is measured over this window
        std::function<std::uint64_t()> clock;                        // monotonic ns; empty: the steady clock
        // Every stamped snapshot of the attached run enters the bounded
        // history, including views that no blueprint has bound yet.
        // Null: nothing is kept.
        caliper_builder::StepHistory* history = nullptr;
        // The run's step now, for a snapshot that carries no step stamp;
        // empty or nullopt: such a snapshot is not kept.
        std::function<std::optional<std::int64_t>()> run_step;
        // Whether the managed run is held at a paused or final checkpoint. Its last series can
        // arrive before the held control state and need that checkpoint's step.
        std::function<bool()> run_held;
        // Where a `cursor` event goes when a new step moves a held cursor
        // that fell out of every source (the change "clamped").
        caliper_builder::EventSink* events = nullptr;
    };
    LiveCatalog();
    explicit LiveCatalog(Options options);

    // Frame thread, once per frame after the live poll: the views of the
    // attachment, or none when it is not attached.
    void update(const caliper_live::Attachment& attachment, bool starting_run = false,
                std::set<std::string> stopped_programs = {});
    // Receive thread: retain a stamped payload before the next arrival replaces it.
    caliper_builder::TensorData retain_snapshot(const std::string& name, const caliper_live::Snapshot& snapshot);
    // The retention sink shares this catalog's lifetime and closes before detach.
    void connect_evaluations(caliper_live::Retention& sink, const std::string& run);
    caliper_builder::EvaluationRoute route(const std::string& lane) const override;
    std::shared_ptr<caliper_builder::EvaluationWatch> watch(const caliper_builder::CommandInvocation& inv) override;
    bool admits(const caliper_builder::CommandInvocation& inv, const std::string& lane) const override;
    // The receive thread joins the stamped columns of one advertised probe
    // group. The frame thread closes the callbacks before it switches runs.
    void reset_probe();
    void set_probe_offer(const std::string& session, std::optional<std::size_t> rows,
                         const std::map<std::string, std::uint64_t>& series_ids);
    void retain_column(const std::string& session, const std::string& name, std::uint64_t id,
                       std::uint64_t start, const std::vector<float>& values, const std::vector<std::int64_t>& steps);
    // Frame thread: restore the active run from its bounded raw history.
    void restore();
    // The same for any core whose live views to read (null: detached), with
    // the session's label for the origin.
    void update(CaliperCore* core, const std::string& session, LivePublicationState state = {});

    // CatalogProvider
    caliper_builder::CatalogListResult list(const caliper_builder::CatalogFilter& filter) override;
    caliper_builder::CatalogDescribeResult describe(const std::string& id) override;
    caliper_builder::CatalogSampleResult sample(const std::string& id,
                                                const caliper_builder::CatalogSampleRequest& request) override;
    std::uint64_t revision() const override;

    // CatalogDataSource
    std::uint64_t generation(const std::string& id) override;
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest& request) override;
    // What a read needs of one view: its newest copy, or why it has none.
    struct ViewCopy {
        std::string name;
        caliper_builder::TensorData copy;
        std::uint64_t generation = 0;
        std::optional<std::int64_t> copy_step;
        bool has_payload = false;
        bool copy_too_large = false;
        bool readable = true;
        std::uint64_t bytes = 0;
    };
    // The served state: every view's copy with the attachment and the publication. A state never
    // changes. The catalog makes a new one only after a view, the attachment or the publication
    // changed, and the new state keeps the entry of every view that did not change.
    struct ServedState {
        std::map<std::string, std::shared_ptr<const ViewCopy>> views;   // by name
        bool attached = false;
        LivePublicationState publication;
    };
    // The current served state: one shared pointer taken under the lock while nothing changed.
    std::shared_ptr<const ServedState> served_state();
    // A frame's reads of the current served state. A read from the set answers as read() would have
    // answered when the state was made. The views the set serves are marked as read when the set
    // ends, so they stay copied for as long as frames read them, as with read().
    std::unique_ptr<caliper_builder::ServedSet> served_set() override;

    // Copies made since construction (for tests and measurements).
    std::uint64_t copies() const;

    // The step of the newest snapshot of view `id` (a catalog id or a view
    // name): its step stamp, else the run's step when it arrived; nullopt
    // before the first snapshot or when neither was known.
    std::optional<std::int64_t> step(const std::string& id) const;
    // The names of a live view's dims, one per dim of its shape, from the
    // stream's payload axes; empty for an id that is not a view, a view
    // without a payload yet, or one whose axes do not match its shape.
    std::vector<std::string> dim_names(const std::string& id) const;

    // What update() learned of one view: for tests, a stand-in producer
    // hands the same to apply() without a core.
    struct ViewFrame {
        bool retained = false;
        std::string name;
        std::uint32_t kind = 0;             // CaliperLiveKind
        std::uint64_t updates = 0;          // snapshots applied so far
        bool has_payload = false;           // a snapshot was applied
        caliper_builder::DType dtype = caliper_builder::DType::f32;
        std::vector<std::int64_t> shape;    // of the payload as given (after untiling)
        const std::uint8_t* data = nullptr; // the payload as the view holds it; null: not readable on the CPU
        std::uint64_t payload_bytes = 0;    // bytes at `data`
        // A tiled heatmap: the mosaic's cells, rows and columns of cells, and
        // the rows and columns of one cell; cells == 0 when not tiled.
        std::int64_t cells = 0, tile_rows = 0, tile_cols = 0, cell_h = 0, cell_w = 0;
        // The names of the payload's dims, one per dim of `shape`, from the
        // stream's payload axes (wire protocol v3); empty when it gives none.
        std::vector<std::string> dims;
        // The step stamp of the newest snapshot (the `step` timeline of wire
        // protocol 3.2); nullopt when the producer sent none.
        std::optional<std::int64_t> step;
        // A series view's absolute count (first + values.size()) and per-value
        // step stamps when the producer sent `stamps` (INT64_MIN where absent).
        std::uint64_t series_total = 0;
        std::vector<std::int64_t> series_steps;
        // Why the view updates less often than it asks: the script's shared
        // cadence of its snapshots thinned it (cadence_note()); empty otherwise.
        std::string note;
        // Sample rate in Hz for CALIPER_LIVE_KIND_AUDIO, or 0 for non-audio views.
        std::uint32_t sample_rate_hz = 0;
    };
    // The frame-thread step that update() ends with: `views` is the full list,
    // `attached` false means detached.
    void apply(bool attached, const std::string& session, const std::vector<ViewFrame>& views,
               LivePublicationState state = {});

private:
    // What the frame thread knows of one stamped series (design: the display ring is the only
    // record of a scalar series, and the step history is reconciled with it each frame).
    struct SeriesTrack {
        bool seen = false;
        std::uint64_t updates = 0;             // ViewFrame::updates at the last look
        std::uint64_t first = 0, total = 0;    // the window [first, total) at the last look
        std::vector<float> values;             // its values and stamps, for the comparison
        std::vector<std::int64_t> stamps;
        // The index where the current epoch of the run began for this series. The step
        // history decides it (StepHistory::series_events()): an appended value whose stamp is
        // below the newest step of the series moves it there, and a new epoch of another
        // source moves it past the values that the track saw.
        std::uint64_t epoch_start = 0;
        std::uint64_t history_epoch = 0;       // StepHistory::epoch() at the last look
        // Values of the epoch left the view before the track saw them, so no source has them.
        bool lost = false;
        std::optional<std::int64_t> lost_before;   // the first step that the track saw then
        // The content the history must hold: one value for each step of the epoch, the one of
        // the highest index, by ascending step, with that index.
        std::vector<std::int64_t> steps;
        std::vector<float> content;
        std::vector<std::uint64_t> index;
        bool ordered = true;                   // `index` ascends too, so an append extends the content
    };
    // What one look at a series view found, between the two calls into the step history.
    struct SeriesLook {
        std::size_t count = 0;
        std::uint64_t first = 0, total = 0;
        bool unchanged = false;        // the same update as at the last look
        bool fresh = false;            // the first look, or the indices of the series went back
        bool rewritten = false;        // a value or stamp that the track saw changed
        std::uint64_t appended = 0;    // the first index that the track did not see
        caliper_builder::SeriesCorrections corrections;
        std::vector<std::int64_t> tail;   // the stamps of [appended, total)
        std::vector<float> tail_values;   // and their values
    };
    // Compares the frame with what the track saw. `history_epoch`: StepHistory::epoch() now.
    // When a new epoch began since the last look, the values that the track saw belong to the
    // epoch before.
    static SeriesLook look_series(SeriesTrack& track, const ViewFrame& frame, std::uint64_t history_epoch);
    // Brings the track's content up to the frame, with the epoch's start that the step history
    // gave, and returns the position from which entries are new or changed.
    static std::size_t track_series(SeriesTrack& track, const ViewFrame& frame, const SeriesLook& look,
                                    std::uint64_t epoch_start);
    static void rebuild_series(SeriesTrack& track, const ViewFrame& frame);
    struct View {
        std::string name;
        std::uint32_t kind = 0;
        bool has_payload = false;
        caliper_builder::DType dtype = caliper_builder::DType::f32;
        std::vector<std::int64_t> shape;
        std::vector<std::string> dims;   // ViewFrame::dims
        std::uint64_t bytes = 0;
        std::optional<double> rate_hz;
        std::optional<std::string> updated_at;
        std::optional<std::int64_t> copy_step;
        caliper_builder::TensorData copy;   // the newest copy; invalid before the first
        std::uint64_t generation = 0;       // of the copy
        bool copy_too_large = false;
        bool readable = true;               // the payload is readable on the CPU
        std::uint64_t wanted_until = 0;     // written by readers
        // frame thread only
        std::uint64_t updates_seen = 0;
        std::uint64_t copied_updates = 0;
        std::shared_ptr<SeriesTrack> series;   // a stamped series' record for the step history
        std::uint64_t copied_at = 0;
        std::deque<std::uint64_t> arrivals;
        std::optional<std::int64_t> step;   // of the newest snapshot
        std::string note;                   // ViewFrame::note, as a warning of the entry
        std::string history_note;           // why the step history lacks steps of the series, as a warning
    };
    static ViewCopy copy_of(const View& v);
    // Why a read of `id` (view `name`) finds no copy in `view` (null: no such view); "" when it has one.
    std::string no_copy(const ViewCopy* view, bool attached, const std::optional<std::string>& name,
                        const std::string& id) const;
    // A read of `id` from one state of the catalog: the view (null: none of that name), the
    // attachment and the publication.
    caliper_builder::ServedData serve(const ViewCopy* view, bool attached, const LivePublicationState& publication,
                                      const std::optional<std::string>& name, const std::string& id,
                                      const caliper_builder::ServedRequest& request) const;
    // Marks the named views as read now.
    void mark_read(const std::set<std::string>& names);
    class Set;
    std::uint64_t now() const;
    caliper_builder::CatalogEntry entry_of(const View& v) const;
    // Appends the copies of the views whose steps the history keeps, at
    // their steps, and reconciles the stamped series, outside the catalog's lock.
    // Returns the history note of each series in `series`.
    std::map<std::string, std::string> keep_steps(
        const std::vector<std::pair<const ViewFrame*, caliper_builder::TensorData>>& made,
        const std::map<std::string, std::int64_t>& steps,
        const std::vector<std::pair<const ViewFrame*, std::shared_ptr<SeriesTrack>>>& series);
    bool find_copy(const std::string& id, View* out, std::string* why);

    // Partial frames are private to this offer. StepHistory owns the only
    // archive of complete frames, shared with the direct source windows.
    struct PartialFrame {
        std::int64_t step;
        caliper_builder::TensorData logits;
        std::array<std::size_t, caliper_live::kProbeClasses> filled{};
    };
    struct Probe {
        std::string session;
        std::map<std::string, std::uint64_t> ids;
        std::map<std::uint64_t, PartialFrame> pending;
        std::uint64_t first = 0;
        std::uint64_t epoch = 0;
        bool rejected = false;
    };
    Probe probe_;
    void refresh_probe();  // Caller holds mutex_.
    struct Evaluations;
    std::shared_ptr<Evaluations> evaluations_;
    Options options_;
    mutable std::mutex mutex_;
    std::map<std::string, View> views_;   // by name
    bool attached_ = false;
    void set_publication(LivePublicationState state);  // Caller holds mutex_.
    LivePublicationState publication_;
    std::optional<std::uint64_t> first_checkpoint_;  // frame thread only
    std::string session_;
    std::uint64_t revision_ = 1;
    std::uint64_t next_generation_ = 1;
    std::uint64_t copies_ = 0;
    std::uint64_t served_version_ = 1;   // grows with each change of what a read answers
    std::uint64_t served_built_ = 0;     // the version that served_ was made at
    std::shared_ptr<const ServedState> served_;
};

}  // namespace caliper_host
