// The shared helper of the validator's entry points for the keys of
// design/instrument-interface.md (validate_additions.h).
#include "validate_additions.h"
#include "../../caliper_codes.gen.h"

namespace caliper_builder::blueprint::detail {

void not_built(Sink& sink, const std::string& what, const std::string& path) {
    sink.error(caliper_codes::kBlueprintNotBuilt, "Caliper reads " + what + " but does not build it yet.", path);
}

}  // namespace caliper_builder::blueprint::detail
