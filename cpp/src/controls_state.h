#pragma once
// controls_state.h: run control state machine (pause/resume/step), typed
// parameters with validation/clamping/coalescing, FIFO actions, and linked
// item-space selection matching python/caliper/_controls.py.
#include "caliper/caliper.hpp"
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace caliper::detail {

class ControlsState;

struct ParamImpl {
    std::weak_ptr<ControlsState> owner;
    std::string name;
    std::string type;   // "number", "integer", "boolean", "choice", "text"
    caliper_net::Json value;
    bool has_pending = false;
    caliper_net::Json pending;
    std::optional<double> min_val;
    std::optional<double> max_val;
    bool is_log = false;
    std::vector<std::string> choices;
    std::string help;
    uint64_t version = 0;
    bool removed = false;

    caliper_net::Json to_entry_json() const;
};

struct ActionImpl {
    std::weak_ptr<ControlsState> owner;
    std::string name;
    std::string help;
    std::function<std::string()> fn;
    bool queued = false;
    bool running = false;
    bool removed = false;
    std::vector<std::pair<caliper_net::ConnId, uint32_t>> waiters;

    caliper_net::Json to_entry_json() const;
};

struct ItemSpaceImpl {
    std::weak_ptr<ControlsState> owner;
    std::string name;
    std::vector<int64_t> selection;
    bool truncated = false;
    std::optional<std::string> last_view;
    std::function<void(const std::vector<int64_t>&)> on_select;
    std::function<std::string(const std::vector<int64_t>&)> details_json;
};

// The result of a script's selection details callback, which runs on its own thread.
struct SelectionDetailsOutcome {
    bool ok = true;
    std::string payload;
};

// Waits for a selection details callback for at most CALIPER_NET_DETAILS_TIMEOUT_MS and returns whether its
// outcome is ready. selection_details_wait.cpp defines it for the library. A test that compiles ControlsState from
// source supplies its own definition.
bool await_selection_details(std::future<SelectionDetailsOutcome>& outcome);

// Callbacks connecting ControlsState to the active network transport.
struct ControlsTransportHooks {
    std::function<bool()> has_transport;
    std::function<int()> controllers_count;
    std::function<bool(caliper_net::ConnId)> peer_may_control;
    std::function<void()> data_wait_begin;
    std::function<bool()> data_pending;
    std::function<void()> data_wait_done;
    std::function<void(caliper_net::ConnId, const caliper_net::wire::Message&)> reply;
    std::function<void(const caliper_net::wire::Message&, const std::string& cap)> broadcast;
    std::function<void()> views_changed;
};

class ControlsState : public std::enable_shared_from_this<ControlsState> {
public:
    ControlsState();
    ~ControlsState();

    void set_hooks(ControlsTransportHooks hooks);
    void set_release_grace_ms(int ms);
    void notify_shutdown();
    void notify_transport_change();

    // Parameters
    std::shared_ptr<ParamImpl> register_number(const std::string& name, double value, const ParamOptions& opts);
    std::shared_ptr<ParamImpl> register_integer(const std::string& name, int64_t value, const ParamOptions& opts);
    std::shared_ptr<ParamImpl> register_boolean(const std::string& name, bool value, const ParamOptions& opts);
    std::shared_ptr<ParamImpl> register_string(const std::string& name, const std::string& value,
                                               const ParamOptions& opts);

    caliper_net::Json read_param_value(const ParamImpl& p) const;
    std::optional<caliper_net::Json> read_param_pending(const ParamImpl& p) const;
    uint64_t read_param_version(const ParamImpl& p) const;
    bool read_param_removed(const ParamImpl& p) const;
    caliper_net::Json script_set_param(ParamImpl& p, const caliper_net::Json& val);
    bool remove_param(ParamImpl& p);

    // Actions
    std::shared_ptr<ActionImpl> register_action(const std::string& name, std::function<std::string()> fn,
                                                const ActionOptions& opts);
    bool remove_action(ActionImpl& a);
    bool read_action_removed(const ActionImpl& a) const;

    // Item spaces & view items
    std::shared_ptr<ItemSpaceImpl> register_items(const std::string& name, const ItemSpaceOptions& opts);
    std::vector<int64_t> read_selection(const ItemSpaceImpl& sp) const;
    bool read_truncated(const ItemSpaceImpl& sp) const;
    std::vector<int64_t> script_select(ItemSpaceImpl& sp, const std::vector<int64_t>& ids);
    void set_view_items(const std::string& view, int64_t kind, const std::string& single_space,
                        const std::map<std::string, std::string>& dim_spaces);
    void forget_view_items(const std::string& view);
    caliper_net::Json annotate_view_entry(const caliper_net::Json& entry) const;

    // Run control
    bool pause();
    void resume();
    bool paused() const;
    int64_t current_step() const;
    void step(std::optional<int64_t> step_number, const std::function<void()>& after_step = nullptr);
    void flush_step_if_due(bool force = false);

    // Wire message handlers (called on pump thread)
    void on_control(caliper_net::ConnId conn, const caliper_net::wire::Control& msg);
    void on_select_event(const caliper_net::wire::Event& ev);

    // Builds the CONTROLS snapshot for a newly attached viewer and hands it to `deliver` in publish order.
    void deliver_controls_snapshot(const std::function<void(const caliper_net::wire::Controls&)>& deliver);
    // Hands the last SELECTION frame published for each space that has a selection to `deliver`, in the order of
    // the space names. It runs under the publish lock, thus no older frame of a space reaches the viewer after it.
    void deliver_selection_snapshot(const std::function<void(const caliper_net::wire::Selection&)>& deliver);

private:
    static bool validate_and_coerce_param_value(const ParamImpl& p, const caliper_net::Json& raw,
                                                caliper_net::Json* out, std::string* err_code,
                                                std::string* err_msg);
    caliper_net::wire::Controls build_controls_msg_locked() const;
    caliper_net::wire::Selection build_selection_msg_locked(const ItemSpaceImpl& sp) const;
    void broadcast_controls();
    void service_work();
    void wait_while_paused();
    bool apply_pending_locked();
    void set_selection_internal(const std::string& space_name, const std::vector<int64_t>& raw_ids,
                                std::optional<std::string> view, bool input_truncated);

    // Held from the build of a CONTROLS frame to its hand-off, so that frames reach the transport in build order.
    // The transport keeps only the newest unsent CONTROLS frame of a link, thus a frame built before a state
    // change but handed off after a newer one would replace the newer state. Taken before mu_, never under it.
    // SELECTION frames are handed off under it too. They are not built under it, because the script's details
    // callback runs between the build and the hand-off, and user code never runs under a Caliper lock.
    std::mutex publish_mu_;
    // The last SELECTION frame handed off for each space, with the number of the selection change that it shows.
    // Guarded by publish_mu_. A frame goes to the transport only when its number is newer than this one, thus a
    // frame that waited for its details callback never follows a newer selection. A newly attached viewer gets
    // these frames as its snapshot.
    struct PublishedSelection {
        uint64_t seq = 0;
        caliper_net::wire::Selection msg;
    };
    std::map<std::string, PublishedSelection> published_selections_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    ControlsTransportHooks hooks_;

    std::string state_ = CALIPER_NET_RUN_NONE;
    int64_t step_n_ = 0;
    uint32_t steps_left_ = 0;
    std::optional<std::chrono::steady_clock::time_point> last_step_broadcast_;
    std::optional<int64_t> reported_step_;
    std::optional<int> release_grace_ms_;  // Only an explicit caller value enables timed release.
    bool shutting_down_ = false;

    std::map<std::string, std::shared_ptr<ParamImpl>> params_;
    std::vector<std::string> param_order_;
    size_t pending_count_ = 0;

    std::map<std::string, std::shared_ptr<ActionImpl>> actions_;
    std::vector<std::string> action_order_;
    std::deque<std::shared_ptr<ActionImpl>> action_queue_;

    std::map<std::string, std::shared_ptr<ItemSpaceImpl>> spaces_;
    uint64_t selection_seq_ = 0;  // numbers each selection change, under mu_
    // view_name -> {dim_name ("" for series/first/last) -> space_name}
    struct ViewItemsDesc {
        int64_t kind = 0;
        std::string single_space;
        std::map<std::string, std::string> dim_spaces;
    };
    std::map<std::string, ViewItemsDesc> view_items_;
};

}  // namespace caliper::detail
