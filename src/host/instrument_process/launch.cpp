#include "launch.h"
#include "api/app_api.h"
#include "builder/app_session.h"
#include "caliper_codes.gen.h"
#include "instrument_loader.h"

namespace caliper_host {

LaunchOutcome launch_library(const InstrumentEntry& entry, bool on_page, const std::function<bool()>& open_page) {
    const auto& id = entry.manifest.id;
    const auto& version = entry.manifest.version;
    const bool already_open = on_page && entry.status == InstrumentStatus::Active;
    if (!already_open) {
        if (entry.status != InstrumentStatus::Ready && !entry.process_fault) {
            return {409, id + " cannot be launched (" + instrument_status_word(entry.status) + "): " + entry.status_text,
                    entry.refusal_code.empty() ? caliper_codes::kAppLaunchRefused : entry.refusal_code};
        }
        if (entry.process_fault && entry.process && !entry.process->reaped())
            return {409, "The previous instrument process is still closing.", caliper_codes::kAppLaunchRefused};
        if (!open_page())
            return {409, id + " failed to launch: " + entry.status_text, caliper_codes::kAppLaunchFailed};
    }
    if (entry.process && entry.process->waiting())
        return {200, launch_pending_json(id, version, "PENDING", "The app is waiting for an instrument frame."), ""};
    return {200, launched_json(id, version, already_open), ""};
}

} // namespace caliper_host
