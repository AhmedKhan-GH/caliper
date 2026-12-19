// caliper._netio: nanobind wrapper over caliper_net::NetSender (src/host/net/net_sender.h).
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "net/net_sender.h"
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include "renderer/cuda_driver.h"
#endif

namespace nb = nanobind;
using caliper_net::ConnId;
using caliper_net::NetSender;

namespace {

nb::dict stats_to_dict(const NetSender::Stats& st) {
    nb::dict d;
    nb::list conns;
    size_t k = 0;
    for (const auto& t : st.ls) {
        nb::dict c;
        c["control_frames"] = st.queued[k].first;
        c["control_bytes"] = st.queued[k].second;
        ++k;
        c["id"] = std::get<0>(t);
        c["attached"] = std::get<1>(t);
        c["subscriptions"] = std::get<2>(t);
        c["frames_out"] = std::get<3>(t);
        c["bytes_out"] = std::get<4>(t);
        c["superseded"] = std::get<5>(t);
        c["snapshots_sent"] = std::get<6>(t);
        c["series_sent"] = std::get<7>(t);
        conns.append(c);
    }
    d["connections"] = conns;
    d["published"] = st.published;
    d["http_requests"] = st.http;
    d["refused"] = st.refused;
    d["overflow_closed"] = st.overflow;
    d["encode_failed"] = NetSender::encode_failed_count();
    d["series_values"] = st.values;
    nb::dict s;
    for (const auto& [v, n] : st.totals) s[nb::str(v.c_str())] = n;
    d["series"] = s;
    return d;
}

}  // namespace

NB_MODULE(_netio, m) {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    m.def("_cuda_device_capabilities", [](int ordinal) {
        const auto probe = caliper_host::cudadrv::query_device(ordinal);
        return nb::make_tuple(probe.ats_access, probe.shared_physical_memory);
    }, nb::arg("ordinal"));
#endif
    m.doc() = "The native sender of caliper.serve() (Caliper Net wire protocol v3); internal.";
    m.attr("MAX_CONTROL_PER_CONNECTION") = caliper_net::kMaxControlPerConn;
    m.attr("MAX_CONTROL_FRAMES") = caliper_net::kMaxControlFrames;
    m.attr("MAX_CONTROL_BYTES") = caliper_net::max_control_bytes();
    m.attr("MAX_SCENE_BYTES") = caliper_net::kMaxSceneBytes;
    m.def("set_watch_capabilities", [](bool on) { NetSender::set_global_watch_capabilities(on); }, nb::arg("on"),
          "Whether a caliper.watch(model, optimizer) is on, so that a server with controls announces "
          "programs and interventions to the peers that connect from now on.");
    using R = nb::call_guard<nb::gil_scoped_release>;
    // Bind the shared pointer as an opaque value. The native queue can release its copy
    // on the I/O thread without touching the Python object.
    nb::class_<NetSender::Snapshot>(m, "_Snapshot");
    nb::class_<NetSender>(m, "Server")
        .def(nb::init<int, std::string, std::string, std::string,
                      std::vector<std::tuple<std::string, std::string, std::string>>, int, size_t, int, int,
                      int>(),
             nb::arg("port"), nb::arg("token"), nb::arg("identity"), nb::arg("software"), nb::arg("assets"),
             nb::arg("max_connections"), nb::arg("series_retain"), nb::arg("handshake_ms"),
             nb::arg("ping_ms"), nb::arg("idle_ms"), R())
        .def_prop_ro("port", &NetSender::port)
        .def_prop_ro("listening", &NetSender::listening)
        .def("listen", &NetSender::listen, R())
        .def("connect_upstream", &NetSender::connect_upstream, R())
        .def("disconnect_upstream", &NetSender::disconnect_upstream, R())
        .def("upstream", [](NetSender& self) {
                 NetSender::UpState u;
                 {
                     nb::gil_scoped_release release;
                     u = self.upstream();
                 }
                 nb::dict d;
                 d["state"] = u.state;
                 d["session"] = u.session;
                 d["error"] = u.error;
                 d["attempts"] = u.attempts;
                 d["connects"] = u.connects;
                 d["connected"] = u.connected;
                 d["url"] = u.url;
                 return d;
             })
        .def("attached", &NetSender::attached)
        .def("close", &NetSender::close, R())
        .def("wake", &NetSender::wake, R())
        .def("control",
             [](NetSender& self, int timeout_ms) {
                 std::vector<NetSender::Ctl> got;
                 {
                     nb::gil_scoped_release release;
                     got = self.wait_control(timeout_ms);
                 }
                 nb::list out;
                 for (auto& c : got)
                     out.append(nb::make_tuple(nb::str(c.kind.c_str()), c.conn,
                                               nb::bytes(reinterpret_cast<const char*>(c.frame.data()),
                                                         c.frame.size())));
                 return out;
             },
             nb::arg("timeout_ms"))
        .def("set_views", &NetSender::set_views, nb::arg("views"), nb::arg("selection_views") = "", R())
        .def("send", [](NetSender& self, ConnId c, nb::bytes frame, bool scene) {
                 std::string f(frame.c_str(), frame.size());
                 nb::gil_scoped_release release;
                 return self.send(c, std::move(f), scene);
             }, nb::arg("conn"), nb::arg("frame"), nb::arg("scene") = false)
        .def("send_after_views", [](NetSender& self, ConnId c, nb::bytes frame) {
                 std::string f(frame.c_str(), frame.size());
                 nb::gil_scoped_release release;
                 return self.send_after_views(c, std::move(f));
             })
        .def("send_required", [](NetSender& self, ConnId c, nb::bytes frame, std::string view,
                                  uint64_t view_id, uint32_t request_id) {
                 std::string f(frame.c_str(), frame.size());
                 nb::gil_scoped_release release;
                 return self.send_required(c, std::move(f), std::move(view), view_id, request_id);
             })
        .def("close_link", &NetSender::close_link, R())
        .def("enable_interpretation", &NetSender::enable_interpretation, nb::arg("enabled"), R())
        .def("enable_eval_full_occlude", &NetSender::enable_eval_full_occlude, nb::arg("enabled"), R())
        .def("enable_controls", &NetSender::enable_controls, nb::arg("allow"), R())
        .def("enable_audio", &NetSender::enable_audio, nb::arg("enabled"), R())
        .def("begin_data_wait", &NetSender::begin_data_wait, nb::arg("series_ends"), R())
        .def("data_pending", &NetSender::data_pending, nb::arg("ordered") = false, R())
        .def("reset_data_wait", &NetSender::reset_data_wait, R())
        .def("queued", &NetSender::queued, R())
        .def("control_bytes", &NetSender::control_bytes, nb::arg("conn"), R())
        .def("sub_open", [](NetSender& self, ConnId c, uint32_t sub, std::string view, int64_t kind,
                             int64_t group, std::string data_view, double rate, int64_t backfill,
                             const NetSender::Snapshot* initial, nb::bytes confirmation) {
                 std::string reply(confirmation.c_str(), confirmation.size());
                 nb::gil_scoped_release release;
                 return self.sub_open(c, sub, std::move(view), kind, group, std::move(data_view),
                                      rate, backfill, initial, std::move(reply));
             }, nb::arg("conn"), nb::arg("sub"), nb::arg("view"), nb::arg("kind"),
             nb::arg("group"), nb::arg("data_view"), nb::arg("max_rate"), nb::arg("backfill"),
             nb::arg("initial").none() = nb::none(), nb::arg("confirmation") = nb::bytes("", 0))
        .def("sub_close", &NetSender::sub_close, R())
        .def("series_drop", &NetSender::series_drop, R())
        .def("publish",
             [](NetSender& self, int64_t group, std::string view, uint64_t seq, uint64_t stamp_ns, int64_t kind,
                std::string axes_json, std::string tile_json, int64_t colormap, uint64_t flags, double vmin,
                double vmax, uint64_t stats_ptr, size_t stats_n, int64_t points_dims, int64_t label_count,
                int64_t dtype, std::vector<int64_t> shape, uint64_t data_ptr, size_t data_nbytes,
                uint64_t aux_ptr, size_t aux_n, std::string cadence_json, bool has_stamp, int64_t stamp_step,
                int64_t stamp_wall_ns, uint32_t sample_rate) {
                 self.publish(group, std::move(view), seq, stamp_ns, kind, std::move(axes_json),
                              std::move(tile_json), colormap, flags, vmin, vmax, stats_ptr, stats_n, points_dims,
                              label_count, dtype, std::move(shape), data_ptr, data_nbytes, aux_ptr, aux_n,
                              std::move(cadence_json), has_stamp, stamp_step, stamp_wall_ns, sample_rate);
             },
             nb::arg("group"), nb::arg("view"), nb::arg("seq"), nb::arg("stamp_ns"), nb::arg("kind"),
             nb::arg("axes_json"), nb::arg("tile_json"), nb::arg("colormap"), nb::arg("flags"), nb::arg("vmin"),
             nb::arg("vmax"), nb::arg("stats_ptr"), nb::arg("stats_n"), nb::arg("points_dims"),
             nb::arg("label_count"), nb::arg("dtype"), nb::arg("shape"), nb::arg("data_ptr"),
             nb::arg("data_nbytes"), nb::arg("aux_ptr"), nb::arg("aux_n"), nb::arg("cadence_json"),
             nb::arg("has_stamp"), nb::arg("stamp_step"), nb::arg("stamp_wall_ns"), nb::arg("sample_rate") = 0u,
             R())
        .def_static("_copy_snapshot", &NetSender::copy_snapshot, R())
        .def("_publish_snapshot", &NetSender::publish_snap, nb::arg("group"), nb::arg("snapshot"),
             nb::arg("eval_id") = "", R())
        .def("series_append", &NetSender::series_append, nb::arg("view"), nb::arg("ptr"), nb::arg("n"),
             nb::arg("stamp_ns"), nb::arg("stamps_ptr") = 0, R())
        .def("stats", [](NetSender& self) {
                 NetSender::Stats st;
                 {
                     nb::gil_scoped_release release;
                     st = self.collect();
                 }
                 return stats_to_dict(st);
             });
}
