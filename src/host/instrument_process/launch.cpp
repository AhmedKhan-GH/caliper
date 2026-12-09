#include "launch.h"
#include "api/app_api.h"
#include "builder/app_session.h"
#include "../../caliper_codes.gen.h"
#include "instrument_loader.h"
#include "net/json.h"

namespace caliper_host {

std::string launch_pending_json(const std::string& id, const std::string& version, const std::string& status,
                                const std::string& note) {
    caliper_net::Json j = caliper_net::Json::object();
    j.set("id", id);
    j.set("version", version);
    j.set("status", status);
    j.set("already_open", false);
    j.set("note", note);
    return j.dump();
}

std::string launched_json(const std::string& id, const std::string& version, bool already_open) {
    caliper_net::Json j = caliper_net::Json::object();
    j.set("id", id);
    j.set("version", version);
    j.set("status", "ACTIVE");
    j.set("already_open", already_open);
    return j.dump();
}

LaunchOutcome launch_library(const InstrumentEntry& entry, bool on_page, const std::function<bool()>& open_page) {
    const auto& id = entry.manifest.id;
    const auto& version = entry.manifest.version;
    const bool already_open = on_page && entry.status == InstrumentStatus::Active;
    if (!already_open) {
        const bool process_closing = entry.status == InstrumentStatus::Quarantined && entry.process_fault &&
                                     entry.process && !entry.process->reaped();
        const bool can_restart =
            entry.status == InstrumentStatus::Quarantined && entry.process_fault && !process_closing;
        if (entry.status != InstrumentStatus::Ready && !can_restart) {
            if (process_closing) {
                return {409, id + " cannot be launched (QUARANTINED): The previous instrument process is still closing.",
                        caliper_codes::kAppLaunchRefused};
            }
            return {409, id + " cannot be launched (" + instrument_status_word(entry.status) + "): " + entry.status_text,
                    entry.refusal_code.empty() ? caliper_codes::kAppLaunchRefused : entry.refusal_code};
        }
        if (!open_page())
            return {409, id + " failed to launch: " + entry.status_text, caliper_codes::kAppLaunchFailed};
    }
    if (entry.process && entry.process->waiting())
        return {200, launch_pending_json(id, version, "PENDING", "The app is waiting for an instrument frame."), ""};
    return {200, launched_json(id, version, already_open), ""};
}

} // namespace caliper_host
