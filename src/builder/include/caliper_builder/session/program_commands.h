#pragma once
// The program commands (design/gpu-programs.md, Commands).
//
// program.create, program.patch and program.remove are edits of the open
// blueprint: apply_blueprint_edit() hands them to apply_program_edit(), which follows the rules of the panel edits (a dry
// run, the validator's codes, the result fields of the command table) and
// runs the sandbox checks of the editor first (programs/sandbox.h).
// program.status reads: program_command() answers it.
// program.read and the piece commands of design/programmable-graphics.md
// are in resource_commands.h and piece_commands.h.
#include <caliper_builder/commands/registry.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/blueprint_edit.h>

#include <nlohmann/json.hpp>

#include <string_view>

namespace caliper_builder {

// program.create, program.patch and program.remove, by name. Defined in program_edit.cpp.
BlueprintEdit apply_program_edit(const blueprint::Blueprint& blueprint, std::string_view name, const nlohmann::json& args,
                            const blueprint::SourceResolver& resolver);

// program.status, by the invocation's name. `blueprint` is the open blueprint
// (program.status lists its programs, with host none for an item that no
// host reports); `programs` and `draws` are the session's hosts, or null. An instance of a piece has the kind piece, its
// pin and, when its piece draws, the object `draw`; one that no host reports
// is refused with piece.missing or piece.hash_mismatch when its pin does not
// resolve in `workspace`, the library or the blueprint. Defined in
// program_commands.cpp.
CommandOutput program_command(const CommandContext& context, const blueprint::Blueprint& blueprint, const ProgramHost* programs,
                              const DrawStatusHost* draws, const std::string& workspace = {});

}  // namespace caliper_builder
