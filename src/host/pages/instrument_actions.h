#pragma once

#include "pages/landing_screen.h"

#if CALIPER_WITH_BUILDER
#include <caliper_builder/blueprint/blueprint.h>

#include <array>
#include <optional>
#include <cstdint>

namespace caliper_host {

class AppSession;
class SavePrompt;

class InstrumentActions {
public:
    void set_catalog(const InstrumentLoader& loader) { loader_ = &loader; journal_.reset(); }
    void bind(LandingScreen::Context& ctx, AppSession& app, SavePrompt& prompt);
    bool original(AppSession& app, const std::string& id);
    bool offer_save(AppSession& app, const std::string& id, std::function<void(bool)> done = {});
    bool active() const { return action_.has_value(); }
    void draw(AppSession& app);

private:
    using Action = LandingScreen::FileAction;
    void refresh(AppSession& app);
    bool name_in_use(const std::string& id) const;
    void begin(Action action, const std::string& id);
    bool apply(AppSession& app);
    std::optional<std::uint64_t> journal_;
    LandingScreen::SavedRows rows_;
    const InstrumentLoader* loader_ = nullptr;
    std::optional<Action> action_;
    std::string source_, error_;
    bool published_ = false;  // If Open fails, retry it without a second file change.
    std::array<char, caliper_builder::blueprint::limits::kIdChars + 1> target_{};
    std::function<void(bool)> done_;
};

}  // namespace caliper_host
#endif
