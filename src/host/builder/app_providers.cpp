// The catalog providers of the sources the app serves (app_providers.h).
#include "builder/app_providers.h"
#include "stderr_line.h"

#include "builder/app_session.h"

#if CALIPER_WITH_BUILDER
#include "catalog_providers/catalog_providers.h"
#include "host_services.h"
#include "live/live_attach.h"
#include "live/live_programs.h"
#include "runner/model_runner.h"

#include <caliper_builder/session/session.h>

#include <iostream>
#endif

namespace caliper_host {

#if CALIPER_WITH_BUILDER

struct AppProviders::Impl {
    caliper_builder::Session* session = nullptr;   // the session the providers are registered with
    CatalogProviders providers;
    bool awaiting_attachment = false;
    std::shared_ptr<caliper_live::Retention> retention;
};

AppProviders::AppProviders() : impl_(std::make_unique<Impl>()) {}

AppProviders::~AppProviders() = default;

std::string AppProviders::next_run(caliper_runner::ModelRunner& runner, const caliper_live::Attachment& live,
                                   const std::string& link) {
    return runner.frame(live.attached(), link, &impl_->awaiting_attachment);
}

void AppProviders::frame(AppSession& session, const caliper_live::Attachment& live,
                         const caliper_live::AppProgramHost& programs) {
    Impl& im = *impl_;
    if (!im.session) {
        caliper_builder::Session* s = session.session();
        if (!s || session.worker_busy()) return;
        im.providers = register_catalog_providers(*s, &host_metrics_store(), &host_feed_store());
        im.session = s;
        if (!im.providers.error.ok())
            caliper_host::StderrLine() << "[session] catalog providers: " << im.providers.error.message;
    }
    if (im.providers.live) im.providers.live->update(live, im.awaiting_attachment, programs.stopped_programs());
}

void AppProviders::connect(AppSession& session, caliper_live::Attachment& live,
                           caliper_live::AppProgramHost& programs, const std::string& run) {
    frame(session, live, programs);
    if (!impl_->session || !impl_->providers.live) return;
    if (impl_->retention) impl_->retention->close();
    impl_->providers.live->reset_probe();
    impl_->session->history().select_run(run);
    impl_->retention = std::make_shared<caliper_live::Retention>();
    impl_->providers.live->connect_evaluations(*impl_->retention, run);
    impl_->retention->session = [catalog = impl_->providers.live](const auto& wire_session, auto probe_rows,
                                                                  const auto& series_ids) {
        catalog->set_probe_offer(wire_session, probe_rows, series_ids);
    };
    impl_->retention->snapshot = [catalog = impl_->providers.live](const auto& name, const auto& snapshot) {
        catalog->retain_snapshot(name, snapshot);
    };
    impl_->retention->series = [catalog = impl_->providers.live](const auto& wire_session, const auto& name,
                                                                 std::uint64_t view_id, std::uint64_t start,
                                                                 std::uint64_t, const auto& values,
                                                                 const auto& steps) {
        catalog->retain_column(wire_session, name, view_id, start, values, steps);
    };
    refresh_retention(programs);
    live.set_retention(impl_->retention);
}

void AppProviders::detach(caliper_live::Attachment& live) {
    live.set_retention({});
    if (impl_->retention) impl_->retention->close();
    impl_->retention.reset();
    // A frame without a core can still serve a finished run. Explicit Detach
    // removes its live views and leaves the selected run's history for restore.
    if (impl_->providers.live) impl_->providers.live->apply(false, {}, {});
}

void AppProviders::refresh_retention(caliper_live::AppProgramHost& programs) {
    if (!impl_->retention || !impl_->session) return;
    std::lock_guard<std::mutex> lock(impl_->retention->mutex);
    impl_->retention->resource = programs.resource_retainer(impl_->session->history());
}

void AppProviders::restore(const std::string& run) {
    if (!impl_->session || !impl_->providers.live) return;
    if (impl_->retention) impl_->retention->close();
    impl_->providers.live->reset_probe();
    impl_->session->history().select_run(run);
    impl_->providers.live->restore();
}

std::vector<std::string> AppProviders::dim_names(const std::string& catalog_id) const {
    const Impl& im = *impl_;
    return im.providers.live ? im.providers.live->dim_names(catalog_id) : std::vector<std::string>();
}

std::shared_ptr<const MetricsRunSnapshot> AppProviders::metrics_runs() const {
    const auto& metrics = impl_->providers.metrics;
    return metrics ? metrics->run_snapshot() : nullptr;
}

void AppProviders::close(AppSession& session) {
    Impl& im = *impl_;
    if (im.retention) im.retention->close();
    im.retention.reset();
    if (im.session && im.session == session.session()) {
        if (im.providers.live) im.providers.live->reset_probe();
        unregister_catalog_providers(*im.session);
    }
    im.providers = {};   // joins the metrics summary's thread
    im.session = nullptr;
}

#else  // !CALIPER_WITH_BUILDER

struct AppProviders::Impl {};
AppProviders::AppProviders() : impl_(std::make_unique<Impl>()) {}
AppProviders::~AppProviders() = default;
std::string AppProviders::next_run(caliper_runner::ModelRunner&, const caliper_live::Attachment&, const std::string&) { return {}; }
void AppProviders::frame(AppSession&, const caliper_live::Attachment&, const caliper_live::AppProgramHost&) {}
void AppProviders::close(AppSession&) {}
void AppProviders::connect(AppSession&, caliper_live::Attachment&, caliper_live::AppProgramHost&, const std::string&) {}
void AppProviders::detach(caliper_live::Attachment&) {}
void AppProviders::refresh_retention(caliper_live::AppProgramHost&) {}
void AppProviders::restore(const std::string&) {}
std::vector<std::string> AppProviders::dim_names(const std::string&) const { return {}; }
std::shared_ptr<const MetricsRunSnapshot> AppProviders::metrics_runs() const { return {}; }

#endif

}  // namespace caliper_host
