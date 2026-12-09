#pragma once
// The resolved data of a panel: for each bound slot, the data the blueprint
// runtime will draw (design/builder-session.md, Resolving a panel's data).
// It is the data path of the future blueprint runtime and of panel.render.
//
// resolve_panel() walks each binding of one panel of a blueprint:
// - The binding names a blueprint source; a chain of `from` is followed to its
//   root, a `catalog` or `sql` source (at most limits::kSources hops, so a
//   cycle stops).
// - A tensor root (a `tensor:` catalog source) is mapped from its file through
//   the loader store, which holds the data of every `table:` and `tensor:`
//   source in this phase, and then the transforms of the root and of each derived
//   source down the chain are applied in order with the loaders library's
//   tensor_ops. The size of every intermediate result is computed before it is
//   made and refused with resolve.too_large past `max_tensor_bytes`.
// - A tabular root (a `table:` catalog source, or a `sql` source) is read once
//   per call through the store's bounded read-only query: a table selects the
//   columns the panel needs, or all of them for a whole-source binding; a
//   `sql` source runs as written. The rows are cut at `max_rows`, and at
//   `max_cells` cells in all; `truncated` says so.
// - A column binding gives one column; a whole tabular binding gives a table
//   (for table.rows, the columns of options.columns, in that order); a tensor
//   binding gives the tensor.
// - A root that the app serves (a `live:`, `feed:` or `metric:` catalog
//   source) is read through the CatalogDataSource registered for its kind in
//   DataSources (below): a live view gives its newest snapshot as a tensor,
//   on which the transforms run as on any tensor; a feed channel and a metric
//   give columns. Without a registered source such a root answers
//   resolve.unavailable.
//
// Refresh. Every served source has a generation that grows whenever its data
// changes. PanelData::generation and panel_generation() mix the generations
// of a panel's served roots, so a caller that drew a panel learns whether its
// data changed by comparing two numbers, without reading any data. The result
// of a chain of transforms over a served tensor is cached in DataSources by
// the chain and the generation it was computed from, so the transforms run at
// most once per new snapshot and chain, however many panels or frames ask.
//
// Errors: panel.not_found, resolve.unknown_source, resolve.cycle,
// resolve.unknown_column, resolve.not_tabular, resolve.not_a_tensor,
// resolve.unavailable, resolve.too_large, resolve.query_failed,
// resolve.timeout and the transform.* and loader.* codes of the libraries
// below. Nothing here throws.
#include <caliper_builder/source_gate.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/catalog/catalog_entry.h>
#include <caliper_builder/error.h>
#include <caliper_builder/loaders/query.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/chain_hooks.h>
#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace caliper_builder {

class LoaderStore;   // loaders/store.h; resolve_panel() reads it, the rest of this header does not

struct ResolveLimits {
    std::uint64_t max_rows = 100000;                       // rows read from one tabular source
    std::uint64_t max_cells = std::uint64_t(1) << 22;      // rows times columns of one tabular source
    std::uint64_t max_tensor_bytes = std::uint64_t(256) << 20;  // one tensor made by a transform
    std::uint32_t query_timeout_ms = default_query_silence_ms();
};

struct SlotData {
    enum class Kind { tensor, column, table };

    std::string slot;        // "values", "y"
    std::size_t index = 0;   // the position in a list slot (series.y), else 0
    std::string binding;     // "metrics.loss"
    std::string source;      // the blueprint source the binding names
    std::string column;      // the column of a column binding; empty otherwise
    Kind kind = Kind::tensor;
    TensorData tensor;                  // Kind::tensor
    std::vector<ColumnInfo> columns;    // Kind::column: the one column; Kind::table: every column given
    nlohmann::json values = nlohmann::json::array();  // Kind::column: the cells; Kind::table: rows of cells
    bool truncated = false;             // the rows were cut at a limit
    std::uint64_t generation = 0;       // of the served source it was read from; 0 for a loader output
    // After a `window` step: the step of each row of `tensor` (W); empty otherwise.
    TensorData steps;
    // The step of the kept value while the cursor is held.
    std::optional<std::int64_t> step;
    // The source snapshot stamp, also present in live mode.
    std::optional<std::int64_t> snapshot_step;
    std::string evaluation_id;
    std::string parent_evaluation;
    // The cursor is held but the slot shows the newest value: the source keeps
    // no step at or before the cursor, or it reads the newest evaluation
    // (reads_newest_evaluation). Set at a held cursor only; panel.data gives it
    // as data.cursor.live_only.
    bool live_only = false;
    // After an operator (`surface`, `path`): its named geometry arrays;
    // empty otherwise (design/instrument-interface.md, Operators).
    GeometryArrays geometry;
};

const char* slot_kind_name(SlotData::Kind kind);

// The resolved arrays of one entity of a scene panel
// (design/instrument-interface.md, Array Resolution).
struct EntityData {
    std::string path;
    Error error;                    // entity.shape, entity.length or a resolve error
    std::vector<SlotData> slots;    // one per bound slot; a source id gives its geometry arrays
    std::uint64_t generation = 0;
};

struct PanelData {
    std::vector<caliper::BoundSource> sources;
    Error error;
    std::string panel;
    blueprint::Primitive primitive = blueprint::Primitive::series;
    std::vector<SlotData> slots;  // in slot name order, list slots in their order
    std::vector<EntityData> entities;  // scene panels: one per entity, in blueprint order
    // The generations of the served roots the panel binds, mixed in binding
    // order, with the cursor and the versions of the references it reads;
    // 0 when it reads neither. Equal to panel_generation() for as long as
    // none of those sources and references changes.
    std::uint64_t generation = 0;
};

// ---- Sources that the app serves ------------------------------------------

// The bounds a CatalogDataSource keeps to when it gives data.
struct ServedRequest {
    std::uint64_t max_rows = 100000;                       // rows of a tabular source
    std::uint64_t max_cells = std::uint64_t(1) << 22;      // rows times columns
    std::uint64_t max_bytes = std::uint64_t(256) << 20;    // bytes of a tensor
};

// The current data of one served source.
struct ServedData {
    std::optional<std::int64_t> step;
    Error error;                     // resolve.waiting before data, resolve.unavailable when absent
    std::uint64_t generation = 0;    // of the data given
    bool tabular = false;
    TensorData tensor;                                // a tensor-shaped source: owned, never changed after
    std::vector<ColumnInfo> columns;                  // a tabular source, with DuckDB type names
    nlohmann::json rows = nlohmann::json::array();    // rows of cells in column order; nan, inf and -inf as strings
    bool truncated = false;                           // the source had more rows than the request allowed
};

// One state of a served source, taken at once (CatalogDataSource::served_set):
// a drawn frame reads every id of the source from it, so that it never mixes
// two states of the source. Read on the thread that took it.
class ServedSet {
public:
    virtual ~ServedSet() = default;
    // As CatalogDataSource::generation and read, from the state the set holds.
    virtual std::uint64_t generation(const std::string& id) = 0;
    virtual ServedData read(const std::string& id, const ServedRequest& request) = 0;
};

// The data of the sources of one kind that the app serves (live views, feed
// channels or metrics), by catalog id. The app implements one per kind and
// registers it with DataSources::set(). Both functions may be called from any
// thread, at the same time, and must not throw.
class CatalogDataSource {
public:
    virtual ~CatalogDataSource() = default;
    // The generation of the source's current data: it grows whenever the data
    // changes, and is 0 for an unknown source or one with no data yet. It must
    // be cheap and never wait long, because the blueprint runtime may ask it once
    // per panel and frame.
    virtual std::uint64_t generation(const std::string& id) = 0;
    // The current data, within the request's bounds, with its generation. A
    // tensor is a copy that the source never changes afterwards.
    virtual ServedData read(const std::string& id, const ServedRequest& request) = 0;
    // The source's current state as one set: for a source that keeps one copy
    // per id, the shared copies and their generations, taken under its lock (a
    // copy of pointers, not of data). Null for a source that keeps no set of
    // copies; a drawn frame then keeps each read of it instead.
    virtual std::unique_ptr<ServedSet> served_set() { return nullptr; }
};

// The registered data sources, one per served kind, and the cache of
// transformed tensors. The session owns one; the app registers its sources
// with set(). Thread-safe. No function here throws.
class DataSources {
public:
    struct Options {
        std::size_t max_cache_entries = 64;                       // transformed tensors kept
        std::uint64_t max_cache_bytes = std::uint64_t(256) << 20;  // their bytes in all
    };
    DataSources();
    explicit DataSources(Options options);
    DataSources(const DataSources&) = delete;
    DataSources& operator=(const DataSources&) = delete;

    // Registers the source of `kind` (live, feed, metric or run), or removes it for
    // null; false for table and tensor. The cache is emptied, since the new
    // source's generations are not the old one's.
    bool set(CatalogKind kind, std::shared_ptr<CatalogDataSource> source);
    std::shared_ptr<CatalogDataSource> get(CatalogKind kind) const;
    // The generation of a served catalog id from its source; 0 when no source
    // is registered for its kind or the id is not served. Inside a frame of
    // this thread, the generation of the data the frame reads.
    std::uint64_t generation(std::string_view catalog_id) const;

    // The reads of one drawn frame. While a frame is open, every read of a
    // served source on its thread, by any chain, comes from one set of the
    // source's copies (served_set), taken at the frame's first read of that
    // kind, or, for a source that keeps no set, from the data the frame kept
    // at its first read of the same id and bounds; generation() gives the
    // generation of that data. A frame is a stack object of the thread that
    // draws: it cannot be copied, moved or allocated with new, it ends with
    // its scope, and reads on other threads never see it.
    class Frame {
    public:
        explicit Frame(DataSources& sources);
        ~Frame();
        Frame(const Frame&) = delete;
        Frame& operator=(const Frame&) = delete;
        static void* operator new(std::size_t) = delete;
        static void* operator new[](std::size_t) = delete;

    private:
        friend class DataSources;
        struct Set {
            std::shared_ptr<CatalogDataSource> source;   // kept alive while the set is read
            std::unique_ptr<ServedSet> set;              // null: the frame keeps each read
        };
        using Key = std::tuple<std::string, std::uint64_t, std::uint64_t, std::uint64_t>;
        Set& set_of(CatalogKind kind, std::shared_ptr<CatalogDataSource> source);

        const DataSources& sources_;
        Frame* previous_;                                  // the frame open on this thread before
        std::map<CatalogKind, Set> sets_;
        std::map<Key, ServedData> kept_;                   // by id and request bounds
        std::map<std::tuple<const StepHistorySource*, std::string, std::int64_t>,
                 std::optional<RetainedEvaluation>> evaluations_;
        std::map<std::string, std::uint64_t> kept_generations_;   // by id: of its first kept read
    };
    // A served source's data: through the frame of this thread when one is open.
    ServedData read(const std::string& catalog_id, const ServedRequest& request);
    std::optional<RetainedEvaluation> read_evaluation(const StepHistorySource& history, const std::string& catalog,
                                                      std::int64_t step);
    // Whether a frame of this thread keeps each read of `catalog_id` (its
    // source gives no set of copies), so that a chain reads it before it asks
    // the cache: the cache's generation is then the generation of that read.
    bool frame_keeps_reads(const std::string& catalog_id) const;
    // Whether a frame of this thread reads these sources now.
    bool frame_open() const { return frame() != nullptr; }

    struct CacheStats {
        std::uint64_t computed = 0;  // chains whose transforms ran
        std::uint64_t reused = 0;    // chains answered from the cache
        std::size_t entries = 0;
        std::uint64_t bytes = 0;
    };
    CacheStats cache_stats() const;

    // The cache that resolve_panel() uses: the result of a chain of transforms
    // (named by `key`) computed from one generation of its served root. A
    // tensor larger than max_cache_bytes is not kept; the least recently used
    // entries go first.
    bool find_cached(const std::string& key, std::uint64_t generation, TensorData* out,
                     std::optional<std::int64_t>* step = nullptr, std::string* evaluation_id = nullptr,
                     std::string* parent_evaluation = nullptr);
    void store_cached(const std::string& key, std::uint64_t generation, const TensorData& tensor,
                      std::optional<std::int64_t> step = std::nullopt, std::string evaluation_id = {},
                      std::string parent_evaluation = {});

private:
    // The innermost frame of this thread over these sources, or null.
    Frame* frame() const;
    struct Cached {
        std::optional<std::int64_t> step;
        std::string evaluation_id;
        std::string parent_evaluation;
        std::uint64_t generation = 0;
        TensorData tensor;
        std::list<std::string>::iterator use;
    };
    Options options_;
    mutable std::mutex mutex_;
    std::shared_ptr<CatalogDataSource> live_, feed_, metric_, run_;
    std::map<std::string, Cached> cache_;
    std::list<std::string> uses_;  // keys, most recently used first
    std::uint64_t cache_bytes_ = 0;
    std::uint64_t computed_ = 0;
    std::uint64_t reused_ = 0;
};

// `sources` may be null, and then every served root answers
// resolve.unavailable.
// `chain` gives the references their values and the cursor its kept steps
// (chain_hooks.h); null resolves every reference to its default and reads
// the newest values.
PanelData resolve_panel(const blueprint::Blueprint& blueprint, std::string_view panel_id, LoaderStore& store,
                        const ResolveLimits& limits = {}, DataSources* sources = nullptr,
                        const ChainContext* chain = nullptr);

// Resolves a single tensor source by blueprint source ID, bound UI panel slot name,
// or direct catalog ID (such as "live:eval.input" or "tensor:sample").
TensorResult resolve_source_tensor(const blueprint::Blueprint* blueprint, std::string_view slot_or_source,
                                   LoaderStore* store, const ResolveLimits& limits = {},
                                   DataSources* sources = nullptr, const ChainContext* chain = nullptr,
                                   std::string_view panel_id = {});

// The generation that resolve_panel() would give panel `panel_id` now, from
// the sources' generation() alone: a few map lookups and one cheap call per
// served root, with no data read. 0 when the panel binds no served source or
// does not exist. The blueprint runtime calls it once per frame for a panel it
// shows, and resolves the panel again only when it differs from the
// generation of the data it drew.
//
// `chain`, when given, is the one resolve_panel() takes: while the cursor is
// held, a panel that reads kept steps (a source that keeps steps, or a
// window) mixes in the cursor's step, so that a move of the cursor changes
// the generation. Without it the cursor is taken as live.
//
// With a value store in `chain`, the versions of every reference that the
// panel reads (its slots, its options, its entities' slots and options and
// the steps of its chains) are mixed in too, so that a changed control,
// state or pick changes the generation also while no source changes, and a
// panel that reads references but no served source has a generation too.
std::uint64_t panel_generation(const blueprint::Blueprint& blueprint, std::string_view panel_id, const DataSources& sources,
                               const ChainContext* chain = nullptr);

// The panel with the references of its options and of its entities' options
// applied (design/instrument-interface.md, Reference Places): `range`,
// `x_range`, `y_range` and `colormap` take the value that their reference
// reads now, or keep the panel's own default while it reads none; the table
// of an entity option's reference keeps its form and takes the value as its
// `default`, which the scene reads. A null `chain` or one without a value
// store gives each reference its default.
blueprint::Panel panel_with_values(const blueprint::Panel& panel, const ChainContext* chain);

// ---- Kept steps (history.h) -------------------------------------------------

// The steps that the app keeps for `source` before the budget
// (design/instrument-interface.md, Step History): its `history`, else 64
// (kDefaultLiveDepth) for a source whose root is a live tensor and that has
// no `from`, else 0. A chain that holds a window keeps none, and nor does a
// live root whose first step is an operator or an on-demand evaluation
// (live:eval.*) that states no `history`. Defined in history.cpp.
std::int64_t history_depth(const blueprint::Blueprint& blueprint, const blueprint::Source& source);

// Whether `source` reads the newest reply of an on-demand evaluation at any
// cursor: its root is a live:eval.* view, and no source of its chain keeps
// steps or holds a window, so the reply has no time axis for a reader
// (docs/builder/time-cursor.md). Defined in history.cpp.
bool reads_newest_evaluation(const blueprint::Blueprint& blueprint, const blueprint::Source& source);

// The kept value that a reader of the step history without the resolver,
// such as a bound text, shows for `source` at `step`, by the rule of the
// resolver: for a source that reads the newest evaluation
// (reads_newest_evaluation), the newest reply from the live provider, or
// the raw history when no live provider exists, through the kept steps;
// else the newest kept value of the source at
// or before `step`. Empty when the history keeps none. Without a blueprint,
// the source's kept value. Defined in history.cpp.
std::optional<std::pair<std::int64_t, TensorData>> kept_value_at(const StepHistorySource& history,
                                                                  const blueprint::Blueprint* blueprint,
                                                                  const std::string& source, std::int64_t step,
                                                                  DataSources* sources = nullptr);

// The history point of `source`: how many steps of its chain, counted from
// the root's first step down to the source's last, the kept value has
// applied. It is the longest run of shipped steps (slice, reduce, normalise)
// from the start that read no reference. Defined in history.cpp.
std::size_t history_point(const blueprint::Blueprint& blueprint, const blueprint::Source& source);

// Whether `source` keeps no history: its root is a live tensor and no source
// of its chain keeps steps or holds a window, so a held cursor reads its
// root's newest copy, or a raw copy at or before the cursor when the history
// still holds one. That newest copy is in range at any cursor (rule G1).
// Defined in history.cpp.
bool keeps_no_history(const blueprint::Blueprint& blueprint, const blueprint::Source& source);

// The catalog ids of the live views whose values `history` keeps for the
// blueprint it was last configured with, so that the live catalog copies each of
// their snapshots. Any thread. Defined in history.cpp.
std::vector<std::string> kept_catalog_ids(const StepHistory& history);

// A summary of resolved data for a test or a log: each slot's kind, shape or
// row count, and up to `max_values` of its values.
nlohmann::json panel_data_summary(const PanelData& data, std::size_t max_values = 16);

}  // namespace caliper_builder
