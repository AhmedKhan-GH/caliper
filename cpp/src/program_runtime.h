#pragma once
// program_runtime.h: lazy dlopen loader for libcaliper_producer.dylib and GPU
// program lifecycle manager (one-pass compute programs and piece derive/draw).
#include "caliper/caliper.hpp"
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "net/ws.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace caliper::detail {

struct ProgramCallbacks {
    std::function<void(const std::string& view_name, const TensorView& tv)> publish_view;
    std::function<void(const std::string& view_name)> remove_view;
    std::function<void(const std::string& scene, const std::string& entity, const std::string& part,
                       const TensorView& positions, const std::optional<TensorView>& colors,
                       const std::optional<TensorView>& values, const std::optional<TensorView>& radii,
                       const std::string& cmap, std::optional<double> vmin, std::optional<double> vmax)>
        publish_geometry;
    std::function<void(const std::string& scene, const std::string& entity)> clear_geometry;
    std::function<void(caliper_net::ConnId, const caliper_net::wire::Message&)> send_peer;
    std::function<void(const caliper_net::wire::Message&, const std::string& cap)> broadcast;
    std::function<void(const caliper_net::SharedBytes&, const std::string& cap)> broadcast_frame;
    std::function<bool(caliper_net::ConnId)> peer_may_control;
    std::function<int64_t()> current_step;
};

class ProgramManager {
public:
    ProgramManager();
    ~ProgramManager();

    ProgramManager(const ProgramManager&) = delete;
    ProgramManager& operator=(const ProgramManager&) = delete;

    void set_callbacks(ProgramCallbacks cbs);
    void set_pre_sync(std::function<void()> fn);

    // Register / remove named live:<name> tensor publications.
    void publish_tensor(const std::string& name, const TensorView& tensor);
    void unpublish_tensor(const std::string& name);
    void clear_publications();

    // Whether libcaliper_producer.dylib has been lazily loaded.
    bool is_producer_loaded() const;

    // Read MTLBuffer contents only if producer runtime is already loaded.
    const void* mtl_buffer_contents_if_loaded(void* mtl_buffer) const;

    // Wire handlers (pump thread).
    void on_program(caliper_net::ConnId conn, const caliper_net::wire::Program& msg);
    void on_peer_attached(caliper_net::ConnId conn, bool cap_programs, bool cap_resources);

    // Training-thread checkpoint hook (runs inside Session::step()).
    void run_at_step(int64_t step);

    // Remove all programs and release runtime resources.
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper::detail
