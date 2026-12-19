#pragma once
// session_impl.h: internal PIMPL state for caliper::Session, caliper::Scene,
// and handles. Bridges LocalShmClient, caliper_net::NetSender, ControlsState,
// SceneRecord, and ProgramManager.
#include "caliper/caliper.hpp"
#include "controls_state.h"
#include "local_shm.h"
#include "net/net_sender.h"
#include "program_runtime.h"
#include "scene_packer.h"
#include "tensor_ops.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace caliper::detail {

struct SessionImpl;

struct SceneImpl {
    std::weak_ptr<SessionImpl> session;
    std::string name;
};

struct ViewRecord {
    uint64_t id = 0;
    std::string name;
    int64_t kind = CALIPER_NET_KIND_HEATMAP;
    OfferDesc offer;
    std::map<std::string, std::function<TensorView()>> getters;
    std::map<std::string, TensorView> latest_tensors;
    std::optional<TensorView> latest_aux;
    std::optional<int> latest_classes;
    std::function<PreparedSnapshot()> latest_histogram;
    // The device observation that latest_histogram reads on the slot route.
    std::optional<TensorView> latest_histogram_input;
    int32_t colormap = CALIPER_NET_COLORMAP_VIRIDIS;
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool raw = false;
    double rate_hz = kDefaultRateHz;
    uint64_t last_emit_ns = 0;
    uint64_t seq = 0;
    // Changes when the record is created or replaced and at each offer().
    uint64_t epoch = 0;
    bool is_offer = false;
    bool is_scene = false;
    std::shared_ptr<SceneRecord> scene;
    std::map<std::pair<std::string, std::string>, std::string> scene_prog_ids;
    std::map<std::pair<std::string, std::string>, uint64_t> scene_last_emit_ns;
    std::optional<PreparedSnapshot> latest_audio_snap;
    uint32_t audio_sample_rate = 0;
};

struct GroupRecord {
    int64_t id = 0;
    std::string view;
    std::string dv_key;
    caliper_net::Json resolved_dv = caliper_net::Json::object();
    std::set<std::pair<caliper_net::ConnId, uint32_t>> members;
};

struct ActiveSub {
    caliper_net::ConnId conn = 0;
    uint32_t sub = 0;
    std::string view;
    int64_t kind = 0;
    int64_t group = -1;
    double max_rate = kDefaultRateHz;
};

struct PeerInfo {
    bool controls = false;
    bool selection = false;
    bool scenes = false;
    bool programs = false;
    bool resources = false;
    bool scene_pieces = false;
    bool control = false;
    bool upstream = false;
    bool audio = false;
};

struct SessionImpl : public std::enable_shared_from_this<SessionImpl> {
    SessionImpl();
    ~SessionImpl();

    void init_hooks();

    // Transports
    void open_local(const LocalOptions& opts);
    void close_local();
    bool local_open() const;
    // Only the local reader heartbeat counts here, even when serve() is active.
    bool local_attached() const;
    std::string local_session() const;
    std::string local_session_file() const;

    void serve(const ServeOptions& opts);
    void connect(const std::string& hub_url, const ConnectOptions& opts);
    void disconnect();
    void close();

    bool serving() const;
    uint16_t port() const;
    std::string url() const;
    std::string stream_url() const;
    std::string token() const;
    std::string session_id() const;
    int attached() const;
    bool connected() const;
    bool wait_connected(int timeout_ms) const;

    // Views & DataViews
    bool show(const TensorView& tensor, const std::string& name, const ShowOptions& opts);
    bool points(const TensorView& xyz, const TensorView* aux_or_labels, const std::string& name,
                const PointsOptions& opts);
    bool series(const float* values, size_t count, const std::string& name, const SeriesOptions& opts);
    bool series(const TensorView& values, const std::string& name, const SeriesOptions& opts);
    bool histogram(const TensorView& values, const std::string& name, const HistogramOptions& opts);
    bool audio(const std::string& name, const float* samples, size_t frames, int channels,
               int sample_rate, const AudioOptions& opts);
    bool audio(const std::string& name, const TensorView& samples, int sample_rate,
               const AudioOptions& opts);

    void offer(const std::string& view_name, const std::vector<OfferSource>& sources,
               const OfferOptions& opts);
    void update_source(const std::string& view_name, const std::string& source_name,
                       const TensorView& tensor);
    void trigger_source(const std::string& view_name, const std::string& source_name);
    void set_data_view(const std::string& view_name, const std::string& data_view_json);
    std::string data_view(const std::string& view_name) const;
    void remove(const std::string& name);

    // Publish & GPU programs
    void publish(const std::string& name, const TensorView& tensor);
    void unpublish(const std::string& name);
    void enable_programs(bool enabled);
    void enable_interventions(bool enabled);
    void enable_audio(bool enabled);
    bool audio_enabled() const;
    void set_pre_program_sync(std::function<void()> fn);
    bool producer_loaded() const;

    // Scenes
    std::shared_ptr<SceneImpl> scene(const std::string& name, const SceneOptions& opts);
    bool scene_is_3d(const std::string& name) const;
    bool scene_watched(const std::string& name) const;
    bool scene_boxes(const std::string& name, const std::string& path, const TensorView& centers,
                     const TensorView& half_sizes, const SceneBoxesOptions& opts);
    bool scene_points(const std::string& name, const std::string& path, const TensorView& positions,
                      const ScenePointsOptions& opts);
    bool scene_lines(const std::string& name, const std::string& path, const TensorView& positions,
                     const SceneLinesOptions& opts);
    bool scene_arrows(const std::string& name, const std::string& path, const TensorView& origins,
                      const TensorView& vectors, const SceneArrowsOptions& opts);
    bool scene_mesh(const std::string& name, const std::string& path, const TensorView& positions,
                    const SceneMeshOptions& opts);
    bool scene_image(const std::string& name, const std::string& path, const TensorView& pixels,
                     const SceneImageOptions& opts);
    bool scene_depth(const std::string& name, const std::string& path, const TensorView& pixels,
                     const SceneDepthOptions& opts);
    bool scene_segmentation(const std::string& name, const std::string& path, const TensorView& pixels,
                            const SceneSegmentationOptions& opts);
    bool scene_camera(const std::string& name, const std::string& path, const SceneCameraOptions& opts);
    bool scene_transform(const std::string& name, const std::string& path,
                         const std::array<float, 16>& col_major_4x4, bool is_static);
    bool scene_classes(const std::string& name, const std::vector<SceneClassEntry>& entries, bool is_static);
    bool scene_clear(const std::string& name, const std::string& path, bool recursive, bool is_static);

    // Controls
    std::shared_ptr<ParamImpl> param_double(const std::string& name, double v, const ParamOptions& opts);
    std::shared_ptr<ParamImpl> param_int(const std::string& name, int64_t v, const ParamOptions& opts);
    std::shared_ptr<ParamImpl> param_bool(const std::string& name, bool v, const ParamOptions& opts);
    std::shared_ptr<ParamImpl> param_string(const std::string& name, const std::string& v,
                                            const ParamOptions& opts);
    std::shared_ptr<ActionImpl> action(const std::string& name, std::function<std::string()> fn,
                                       const ActionOptions& opts);
    std::shared_ptr<ItemSpaceImpl> items(const std::string& name, const ItemSpaceOptions& opts);
    bool pause();
    void resume();
    bool paused() const;
    int64_t current_step() const;
    void step(std::optional<int64_t> step_number);
    void set_release_grace_ms(int ms);

private:
    static uint64_t mono_ns();
    static uint64_t wall_ns();
    static uint64_t wall_ms();
    static std::string random_hex(size_t bytes);
    static TensorView copy_cpu_owned(const TensorView& cpu);
#ifdef __linux__
    // Whether a call writes the CUDA slot of a local session. Every other call
    // prepares its host data on the caller thread.
    bool local_cuda(const TensorView& input) const;
#endif

    // A call can publish only while the local session generation and the view
    // epoch match the values it read before it prepared the input.
    struct CallEpoch {
        uint64_t local = 0;
        uint64_t view = 0;
    };
    struct InitialView {
        uint64_t epoch = 0;
        size_t callers = 0;
    };
    // First calls share an epoch while they prepare inputs for an absent view.
    // The first call to declare the view gives it this epoch. remove() cancels
    // the epoch even if there is no record yet.
    struct InitialViewCall {
        SessionImpl& session;
        const std::string& name;
        uint64_t epoch = 0;

        CallEpoch capture_locked(const ViewRecord* view);
        ~InitialViewCall();
    };
    CallEpoch call_epoch_locked(const std::string& name) const;
    bool call_current_locked(const std::string& name, const CallEpoch& call) const;
    void update_source(const std::string& view_name, const std::string& source_name, const TensorView& tensor,
                       const CallEpoch* started);

    std::string build_identity_json_locked() const;
    std::string build_software_json() const;
    std::function<const void*(void*)> mtl_contents_fn() const;

    void ensure_net_started_locked(int listen_port, const std::string& assets_dir, int max_connections,
                                   size_t series_retain);
    static void pump_loop_entry(std::weak_ptr<SessionImpl> weak);
    bool flush_scene_pending();
    void handle_ctl(const caliper_net::NetSender::Ctl& ctl);
    void handle_subscribe(caliper_net::ConnId conn, const caliper_net::wire::Subscribe& msg);
    void handle_unsubscribe(caliper_net::ConnId conn, const caliper_net::wire::Unsubscribe& msg);
    void handle_view_request(caliper_net::ConnId conn, const caliper_net::wire::ViewRequest& msg);
    void drop_sub_locked(caliper_net::ConnId conn, uint32_t sub);
    void drop_conn_locked(caliper_net::ConnId conn);
    void reconcile_groups_locked(const std::string& name, const OfferDesc& offer);

    bool effective_audio_locked() const;
    bool audio_publish_f32(const std::string& name, const float* samples, int64_t frames,
                           int64_t channels, int sample_rate, const AudioOptions& opts, uint64_t now);
    bool publish_audio_group_snapshot(int64_t group_id, const std::string& view_name);
    void sync_views();
    std::shared_ptr<caliper_net::NetSender::Snap> make_net_snap(const std::string& view_name, uint64_t seq,
                                                                uint64_t stamp_ns,
                                                                const PreparedSnapshot& ps) const;
    void publish_group_snapshot(int64_t group_id, const std::string& view_name,
                                const caliper_net::Json& resolved_dv);
    // Publish the group snapshots that waited for a slot write. Return whether
    // one still waits.
    bool retry_deferred_snapshots();
    bool emit_scene_batch(const std::string& scene_name, const std::string& path, const std::string& part,
                          bool is_static, std::optional<double> rate_hz,
                          const std::function<SceneBatch(int dims, const std::string& prog_id, uint64_t seq,
                                                         uint64_t stamp_ns, uint64_t step)>& builder);

    // Held by sync_views from the read of the views to their hand-off. The sender keeps only the last views list
    // that it receives, thus a list read before a view change but handed off after the newer list would hide the
    // change. Taken before mu_ and the ControlsState locks, never under them.
    std::mutex views_publish_mu_;
    mutable std::mutex mu_;
    LocalShmClient local_;
    std::unique_ptr<caliper_net::NetSender> net_;
    std::thread pump_thread_;
    std::atomic<bool> pump_stop_{false};
    std::atomic<bool> closing_{false};

    std::shared_ptr<ControlsState> controls_ = std::make_shared<ControlsState>();
    ProgramManager programs_;

    std::string session_id_;
    std::string script_ = "caliper-cpp";
    uint64_t start_unix_ms_ = 0;
    std::string token_;
    bool allow_control_ = true;
    bool programs_enabled_ = true;
    bool interventions_enabled_ = false;
    std::optional<bool> audio_override_;
    size_t series_retain_ = kSeriesNetworkRetain;

    uint64_t next_view_id_ = 1;
    uint64_t next_epoch_ = 1;
    uint64_t local_gen_ = 0;  // open_local(), close_local() and close() change it.
    int64_t next_group_id_ = 1;
    uint64_t next_scene_prog_ = 1;
    uint64_t next_split_version_ = 1;

    std::map<std::string, ViewRecord> views_;
    std::map<std::string, InitialView> initial_views_;
    std::vector<std::string> view_order_;
    std::map<int64_t, GroupRecord> groups_;
    std::map<std::pair<std::string, std::string>, int64_t> group_by_key_;
    std::map<std::pair<caliper_net::ConnId, uint32_t>, ActiveSub> subs_;
    std::map<caliper_net::ConnId, PeerInfo> peers_;
    // Group snapshots whose observation is not complete on the device: group
    // id to view name and data view. The pump tries them again at each pass.
    std::map<int64_t, std::pair<std::string, caliper_net::Json>> deferred_snaps_;
    bool deferred_snapshot_active_ = false;
};

}  // namespace caliper::detail
