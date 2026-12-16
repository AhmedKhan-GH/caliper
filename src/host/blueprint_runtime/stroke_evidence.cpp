#include "blueprint_runtime/stroke_evidence.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "../../caliper_codes.gen.h"

#include <caliper_builder/session/values.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>

namespace caliper_host::stroke {
namespace cb = caliper_builder;
using namespace caliper_ui;
using nlohmann::json;
namespace {

struct Role {
    const char* name;
    std::vector<std::int64_t> shape;
};

// Shapes after the MNIST producer removes the single image's batch dimension.
const std::map<std::string, Role> roles{
    {"eval_input", {"single.input", {28, 28}}},
    {"eval_result", {"single.classification", {1, 795}}},
    {"eval_probs", {"single.probs", {1, 10}}},
    {"eval_conv1", {"single.conv1.act", {32, 26, 26}}},
    {"eval_conv2", {"single.conv2.act", {64, 24, 24}}},
    {"eval_pool1", {"single.dropout1.act", {64, 12, 12}}},
    {"eval_fc1_pre", {"single.fc1.act", {1, 128}}},
    {"eval_fc1", {"single.dropout2.act", {1, 128}}},
    {"eval_fc2", {"single.fc2.act", {1, 10}}},
};

bool finite(const cb::TensorData& t) {
    for (std::uint64_t i = 0; i < t.numel(); ++i)
        if (!std::isfinite(t.element(i))) return false;
    return true;
}

}  // namespace

std::optional<Bindings> Bindings::from(const cb::blueprint::Blueprint& bp) {
    if (bp.evaluation_owner.empty()) return {};
    struct Piece {
        std::uint32_t version;
        std::vector<std::string> slots;
        bool found = false;
    };
    std::map<std::string, Piece> pieces{
        {"digit_draw_pad", {5, {"eval_input", "eval_probs"}}},
        {"stroke_evidence", {2, {"eval_reply"}}},
        {"conv_layer_maps", {3, {"eval_conv1", "eval_conv2", "eval_probs"}}},
        {"pool_and_channel_detail", {3, {"eval_conv1", "eval_conv2", "eval_pool1", "eval_probs"}}},
        {"dense_layer_response", {3, {"eval_conv1", "eval_conv2", "eval_pool1", "eval_probs",
                                      "eval_fc1_pre", "eval_fc1", "eval_fc2"}}},
    };
    Bindings result;
    result.combined = std::any_of(bp.programs.begin(), bp.programs.end(), [](const auto& program) {
        return program.piece && program.piece->name == "digit_draw_pad" && program.piece->version == 6;
    });
    if (result.combined) {
        for (auto& item : pieces) ++item.second.version;
        pieces.at("stroke_evidence").slots.push_back("eval_reply_legacy");
    }
    for (const auto& program : bp.programs) {
        if (!program.piece || !program.panel) continue;
        const auto& ref = *program.piece;
        auto piece = pieces.find(ref.name);
        if (piece == pieces.end()) continue;
        const auto* panel = bp.find_panel(*program.panel);
        if (piece->second.found || !panel || panel->primitive != cb::blueprint::Primitive::ui ||
            ref.from != cb::blueprint::PieceFrom::workspace || ref.version != piece->second.version ||
            !result.programs.emplace(panel->id, program.id).second) return {};
        if (ref.name == "digit_draw_pad") result.pad = panel->id;
        if (ref.name == "stroke_evidence") result.evidence = panel->id;
        piece->second.slots.push_back("eval_result");
        for (const auto& slot : piece->second.slots) {
            const auto binding = panel->bind.find(slot);
            if (binding == panel->bind.end() || binding->second.bindings.size() != 1) return {};
            const auto* source = bp.find_source(binding->second.bindings.front());
            if (!source || !source->transforms.empty() || source->evaluation_catalog.empty()) return {};
            const bool scores = slot == (result.combined ? "eval_reply_legacy" : "eval_reply");
            const auto role = scores ? "reply" : slot == "eval_reply" ? "single.occlusion" : roles.at(slot).name;
            if (source->evaluation_role != role || (scores && source->catalog != "live:eval.reply.evidence"))
                return {};
            auto& lane = scores ? result.scores : result.full;
            const auto depth = cb::history_depth(bp, *source);
            if (depth <= 0 || (!lane.catalog.empty() && lane.catalog != source->evaluation_catalog)) return {};
            lane.catalog = source->evaluation_catalog;
            const auto limit = static_cast<std::size_t>(depth);
            lane.depth = lane.depth ? std::min(lane.depth, limit) : limit;
        }
        piece->second.found = true;
    }
    if (result.programs.size() != pieces.size()) return {};
    return result;
}

Parent read_full(const cb::TensorData& frame, bool allow_unstamped) {
    auto full = std::make_shared<Full>();
    for (const auto& [slot, role] : roles) {
        auto value = cb::read_evaluation_tensor(frame, role.name);
        if (!value.step || *value.step < (allow_unstamped ? -1 : 0) || !value.parent_id.empty() ||
            value.tensor.shape() != role.shape || !finite(value.tensor)) return {};
        full->id = value.id;
        full->step = *value.step;
        full->slots.emplace(slot, std::move(value.tensor));
    }
    const auto& row = full->slots.at("eval_result");
    const auto& input = full->slots.at("eval_input");
    const auto& probs = full->slots.at("eval_probs");
    if (row.element(0) != static_cast<float>(full->step) ||
        std::memcmp(row.data() + sizeof(float), input.data(), input.nbytes()) ||
        std::memcmp(row.data() + 785 * sizeof(float), probs.data(), probs.nbytes())) return {};
    for (int i = 0; i < 10; ++i)
        if (probs.element(i) < 0 || probs.element(i) > 1) return {};
    full->frame = frame;
    return full;
}

Selection match(Parent full, const cb::TensorData& frame) {
    if (!full) return {};
    // A combined result is one immutable publication. An equal ID on a
    // second packet cannot establish that the activations and table agree.
    const bool combined = full->frame.data() == frame.data();
    auto scores = cb::read_evaluation_tensor(frame, combined ? "single.occlusion" : "reply");
    const auto& table = scores.tensor;
    if (!scores.step || table.rank() != 2 || table.shape()[1] != 12) return {};
    if (combined) {
        if (scores.id != full->id || !scores.parent_id.empty() || *scores.step != full->step) return {};
    } else if (*scores.step < 0 || scores.parent_id != full->id || scores.id == full->id) return {};
    for (int square : {1, 3, 5, 6}) {
        const int rows = 1 + (29 - square) * (29 - square);
        if (table.shape()[0] != rows) continue;
        if (!finite(table) || table.element(0) < 1 || table.element(0) > 16777215 ||
            table.element(0) != std::floor(table.element(0))) return {};
        for (int i = 0; i < rows; ++i) {
            if (table.element(i * 12) != table.element(0) ||
                table.element(i * 12 + 1) != static_cast<float>(*scores.step)) return {};
            if (combined) {
                // Use the Finished Stock tolerances for probability rows and
                // the original prediction. Legacy scores can use later weights.
                double sum = 0;
                for (int j = 0; j < 10; ++j) {
                    const auto p = std::exp(table.element(i * 12 + 2 + j));
                    if (!i && std::abs(p - full->slots.at("eval_probs").element(j)) > 1e-6) return {};
                    sum += p;
                }
                if (std::abs(sum - 1) > 1e-5) return {};
            }
        }
        return std::make_shared<Pair>(Pair{std::move(full), std::move(scores), frame, square});
    }
    return {};
}

std::int64_t Pair::position() const {
    return std::max(full->step, *scores.step);
}

static cb::AcceptedEvaluations::Record record(const Pair& pair) {
    return {pair.full->step, *pair.scores.step, pair.full->id, pair.scores.id, pair.full->frame, pair.frame};
}

bool History::claim(const std::string& run) {
    if (!baseline_.claim(source_, run)) return false;
    parents_.clear();
    children_.clear();
    baseline_.records.clear();
    return true;
}

void History::publish(const std::string& run, const Pair& pair) {
    baseline_.accept(source_, run, record(pair));
}

void History::accept(Selection pair) {
    if (!parents_.count(pair->full->step) || (!pair->combined() && !children_.count(*pair->scores.step))) return;
    baseline_.replace(record(*pair));
}

Selection History::at(std::int64_t cursor, const Selection& current) const {
    auto held = cb::AcceptedEvaluations::select(source_, baseline_.scores.catalog, cursor);
    if (held && (!held->pair || held->full != baseline_.full.catalog)) return {};
    const auto* best = held ? &*held->pair : baseline_.at(cursor);
    if (!best) return {};
    if (current && current->full->frame.data() == best->full.data() &&
        current->frame.data() == best->scores.data()) return current;
    return match(read_full(best->full), best->scores);
}

void History::refresh(const Bindings& bindings, cb::DataSources* sources) {
    if (cb::AcceptedEvaluations::select(source_, bindings.scores.catalog, -1)) return;
    auto read = [&](const Bindings::Lane& lane, Ring& ring) {
        Ring retained;
        auto cursor = std::numeric_limits<std::int64_t>::max();
        bool changed = false;
        while (retained.size() < lane.depth) {
            auto item = sources ? sources->read_evaluation(source_, lane.catalog, cursor)
                                : source_.evaluation_at(lane.catalog, cursor);
            if (!item || item->rank > lane.depth || item->step < 0 || item->step > cursor) break;
            auto prior = ring.find(item->step);
            changed |= prior == ring.end() || prior->second.data() != item->frame.data();
            retained.emplace(item->step, std::move(item->frame));
            cursor = item->step - 1;
        }
        changed |= retained.size() != ring.size();
        ring.swap(retained);
        return changed;
    };
    const bool full_changed = read(bindings.full, parents_);
    const bool scores_changed = read(bindings.scores, children_);
    if (!full_changed && !scores_changed) return;
    auto& saved = baseline_.records;
    saved.erase(std::remove_if(saved.begin(), saved.end(), [&](const auto& r) {
        return !parents_.count(r.full_step) || (!r.combined() && !children_.count(r.scores_step));
    }), saved.end());
    // On open and in read-only views, reconstruct the pairs from the two rings.
    std::map<std::string, const cb::TensorData*> by_id;
    for (const auto& [step, frame] : parents_) {
        auto row = cb::read_evaluation_tensor(frame, "single.classification");
        if (row.step != step) continue;
        by_id.emplace(row.id, &frame);
        if (bindings.combined && std::none_of(saved.begin(), saved.end(),
                [&](const auto& r) { return r.combined() && r.full_id == row.id; }) &&
            cb::read_evaluation_tensor(frame, "single.occlusion").tensor.valid()) {
            if (auto pair = match(read_full(frame), frame)) accept(std::move(pair));
        }
    }
    std::map<std::string, Parent> decoded;
    for (const auto& [step, frame] : children_) {
        auto reply = cb::read_evaluation_tensor(frame, "reply");
        if (reply.step != step) continue;
        if (std::any_of(saved.begin(), saved.end(),
                        [&](const auto& r) { return r.scores_id == reply.id; })) continue;
        const auto it = by_id.find(reply.parent_id);
        if (it == by_id.end()) continue;
        auto& parent = decoded[it->first];
        if (!parent) parent = read_full(*it->second);
        if (auto pair = match(parent, frame)) accept(std::move(pair));
    }
}

namespace {

bool square_size(int size) {
    return size == 1 || size == 3 || size == 5 || size == 6;
}

const cb::blueprint::Reference target_class{cb::blueprint::Reference::Kind::state, "target_class", {}, {}, {}};

bool same_pair(const Selection& a, const Selection& b) {
    return a == b || (a && b && a->full->id == b->full->id && a->scores.id == b->scores.id);
}

std::vector<float> pixels(const UiCommandCall& command, const char* key) {
    const auto buffer = command.buffers.find(key);
    if (command.buffers.size() != 1 || buffer == command.buffers.end() || !buffer->second ||
        buffer->second->size() != 784 * sizeof(float)) return {};
    std::vector<float> values(784);
    std::memcpy(values.data(), buffer->second->data(), buffer->second->size());
    for (float value : values)
        if (!std::isfinite(value)) return {};
    return values;
}

bool echoes(const UiCommandCall& command, const Full& full) {
    const auto& input = full.slots.at("eval_input");
    const auto& bytes = *command.buffers.at("values");
    return input.nbytes() == bytes.size() && !std::memcmp(input.data(), bytes.data(), bytes.size());
}

// Remove only the controller's inputs. Other effects stay with the replay
// until the display checks the dispatch snapshot at publication.
template<class T, class Predicate>
std::vector<T> take_inputs(std::vector<T>& output, Predicate owned) {
    const auto first = std::stable_partition(output.begin(), output.end(),
                                             [&](const auto& value) { return !owned(value); });
    std::vector<T> inputs(std::make_move_iterator(first), std::make_move_iterator(output.end()));
    output.erase(first, output.end());
    return inputs;
}

void bind_pair(UiFrameInput& input, const Selection& pair) {
    // Do not leave a second route to the independently resolved live slots.
    input.source_resolver = {};
    input.raw_sources.clear();
    input.bound_sources.clear();
    input.slot_to_source.erase("eval_reply_legacy");
    input.tensors.erase("eval_reply_legacy");
    for (const auto& [slot, source] : input.slot_to_source) {
        if (slot == "conv1_filters") continue;
        if (!roles.count(slot) && slot != "eval_reply") continue;
        input.tensors.erase(slot);
        caliper::BoundSource bound{source, slot, caliper::SourceState::pending, {}, true, false, {}, {}};
        if (pair) {
            const bool child = slot == "eval_reply";
            const auto& t = child ? pair->scores.tensor : pair->full->slots.at(slot);
            bound.state = caliper::SourceState::ready;
            const auto step = child ? *pair->scores.step : pair->full->step;
            if (step >= 0) bound.step = step;
            bound.evaluation_id = child ? pair->scores.id : pair->full->id;
            if (child) bound.parent_evaluation = pair->scores.parent_id;
            auto& raw = input.raw_sources[slot];
            raw.source_id = source;
            raw.serial = input.source_revision;
            raw.step = step;
            raw.dtype = UiRawDType::f32;
            raw.shape = t.shape();
            raw.data = t.data();
            raw.byte_len = t.nbytes();
            raw.owner = t.storage_owner();
        }
        input.bound_sources.push_back(std::move(bound));
    }
}

}  // namespace

bool advance_evaluation(cb::CommandInvocation& poll, const Receipt& receipt, const cb::CommandResult& result) {
    if (result.ok && result.result.value("pending", false)) {
        poll.args = {{"request_id", result.result.at("request_id")}};
        return true;
    }
    if (receipt) {
        // Only a poll has a transport ID. A full queue never ran that poll.
        if (result.error.code == caliper_codes::kCommandQueueFull && poll.args.contains("request_id")) return true;
        *receipt = result.ok;
    }
    return false;
}

CommandState Controller::command_state(const BlueprintRuntime& runtime, const cb::CommandInvocation& poll,
                                       const Receipt& receipt, std::uint64_t generation) {
    const bool same_generation = runtime.blueprint_generation() == generation;
    if (!receipt) return same_generation ? CommandState::current : CommandState::retired;
    const auto* owner = runtime.stroke_owner(poll);
    const auto& panel = poll.source_panel;
    if (!owner || (panel != owner->bindings.pad && panel != owner->bindings.evidence)) return CommandState::retired;
    const auto& lane = panel == owner->bindings.pad ? owner->full_ : owner->scores_;
    if (!lane || lane->request.receipt != receipt) return CommandState::retired;
    // A catalog revision can invalidate the notice while the flight still needs its receipt.
    return lane->revoked || !same_generation ? CommandState::drain : CommandState::current;
}

void Controller::poll(std::optional<Flight>& lane, cb::DataSources* sources, float dt) {
    if (!lane) return;
    auto& flight = *lane;
    const auto& request = flight.request.command;
    const bool child = bool(flight.parent);
    const auto& receipt = *flight.request.receipt;
    if (!flight.revoked && !flight.frame.valid()) {
        const auto& catalog = child ? bindings.scores.catalog : bindings.full.catalog;
        const auto latest = std::numeric_limits<std::int64_t>::max();
        auto frame = sources ? sources->read_evaluation(source_, catalog, latest)
                             : source_.evaluation_at(catalog, latest);
        const auto take = [&](const cb::TensorData& packed) {
            if (!packed.valid()) return;
            const auto role = cb::read_evaluation_tensor(packed, child ? "reply" : "single.classification");
            if (role.id == request.evaluation_id) flight.frame = packed;
        };
        if (frame) take(frame->frame);
        if (!flight.frame.valid() && sources) {
            const auto served = sources->read(catalog, {});
            if (!served.error && !served.truncated) take(served.tensor);
        }
    }
    if (!receipt) return;
    if (flight.revoked) {
        lane.reset();
        return;
    }
    // Preserve the legacy retry interval for a lost publication. A pending
    // control is still in flight and cannot start a second request.
    auto& retry = child ? scores_retry_ : full_retry_;
    flight.age += dt;
    bool accepted = false;
    if (*receipt && flight.frame.valid()) {
        if (child) {
            auto pair = match(flight.parent, flight.frame);
            if (pair && pair->square == square_ &&
                pair->scores.tensor.element(0) == request.args.at("tag").get<double>()) {
                // Prepare the draw now. A routed action can still supersede this pair.
                received_ = Completion{std::move(pair), request.evaluation_run, flight.latest};
                accepted = true;
            }
        } else if (auto full = read_full(flight.frame); full && echoes(request, *full)) {
            work_ = std::move(full);
            accepted = true;
        }
    }
    if (!accepted && flight.age < retry) return;
    if (!accepted && !child && has_ink_ && !waiting_) need_full_ = true;
    retry = accepted ? 1 : std::min(30.0, 2 * retry);
    lane.reset();
}

void Controller::accept_scores() {
    history_.publish(received_->run, *received_->pair);
    live_ = std::move(received_->pair);
    scored_latest_ = received_->latest;
    received_.reset();
}

void Controller::revoke_scores() {
    child_.reset();
    if (scores_) scores_->revoked = true;
    if (received_) {
        received_.reset();
        next_ = shown_;
        wanted = current;
    }
}

bool Controller::needs_scores() const {
    // A replacement can need scores while the previous request still occupies the lane.
    if (!work_) return false;
    const auto& pair = received_ ? received_->pair : live_;
    if (!pair || pair->full->id != work_->id || square_ != pair->square) return true;
    // The scores reply can itself advance the cursor to the step it covers.
    const auto latest = received_ ? received_->latest : scored_latest_;
    return latest != cursor_.latest && pair->scores.step != cursor_.latest;
}

void Controller::change_square(int square) {
    square_ = square;
    revoke_scores();
    if (!cursor_.live || !live_ || !writable_ || pad_stopped_ || evidence_stopped_) return;
    // Reopen alone needs no command. The first Square change can reuse
    // the retained model input without creating a pad edit.
    if (!revision_ && !work_) {
        work_ = live_->full;
    } else if (wanted != current) {
        live_ = next_ = shown_;
        wanted = current;
    }
}

bool Controller::updating() const {
    return writable_ && cursor_.live && !pad_stopped_ &&
        (need_full_ || waiting_ || (full_ && !full_->revoked) || (scores_ && !scores_->revoked) ||
         (!evidence_stopped_ && needs_scores()));
}

void Controller::replace() {
    if (full_) full_->revoked = true;
    revoke_scores();
    work_.reset();
    waiting_.reset();
    need_full_ = false;
    invalidated = true;
}

bool Controller::begin(cb::DataSources* sources,
                       int square, bool writable, bool pad_stopped, bool evidence_stopped, float dt) {
    writes.clear();
    follow.clear();
    edit_.reset();
    invalidated = false;
    const auto cursor = source_.cursor();
    const bool moved = !same_cursor(cursor);
    cursor_ = cursor;
    if (moved) {
        ++epoch_;
        child_.reset();
    }
    writable_ = writable;
    if (pad_stopped && !pad_stopped_) {
        // The stopped host retains its own body. The group can show a
        // historical pair here, independently of the last live result.
        replace();
        ++epoch_;
    }
    if (!pad_stopped && pad_stopped_) need_full_ = has_ink_;
    pad_stopped_ = pad_stopped;
    evidence_stopped_ = evidence_stopped;
    if (evidence_stopped) revoke_scores();
    if (square_size(square) && square_ != square) change_square(square);
    // A scores request can own the live result before the first pad edit.
    const bool discover = !revision_ && !work_;
    if (discover) history_.refresh(bindings, sources);
    if (discover && !pad_stopped) {
        if (auto previous = history_.at(std::numeric_limits<std::int64_t>::max(), live_)) live_ = previous;
    }
    poll(full_, sources, dt);
    poll(scores_, sources, dt);
    // Scrub retires live actions. A valid completion still belongs to the run.
    if (!cursor.live && received_) accept_scores();
    auto selected = cursor.live ? (received_ ? received_->pair : live_) : history_.at(cursor.step, next_);
    const bool missing = !cursor.live && !selected;
    if (missing) selected = shown_;
    // Pin the candidate across draws. New live work cannot outrun its upload.
    if (moved || missing != missing_ || (!cursor.live && !same_pair(selected, next_)) ||
        (wanted == current && !same_pair(selected, shown_))) {
        next_ = std::move(selected);
        wanted = !moved && missing == missing_ && same_pair(next_, shown_) ? current : ++serial_;
        missing_ = missing;
    }
    return moved;
}

bool Controller::same_cursor(const cb::CursorState& cursor) const {
    return cursor.live == cursor_.live && (cursor.live || cursor.step == cursor_.step);
}

void Controller::prepare(UiFrameInput& input, bool previous, const cb::ValueStore* store) const {
    const auto& pair = previous ? shown_ : next_;
    const bool request = writable_ && input.can_evaluate && !input.viewer_only && cursor_.live && !pad_stopped_;
    input.source_revision = previous ? current : wanted;
    auto& pen = input.props["stroke"];
    pen = {{"epoch", epoch_}, {"updating", updating() || missing_ || (previous && current != wanted)}, {"missing", missing_}};
    const auto filter = std::find_if(input.bound_sources.begin(), input.bound_sources.end(),
        [](const auto& s) { return s.slot == "conv1_filters"; });
    std::optional<caliper::BoundSource> inset;
    if (filter != input.bound_sources.end() && filter->state == caliper::SourceState::ready &&
        input.tensors.count(filter->slot) && !input.tensors.at(filter->slot).truncated &&
        input.tensors.at(filter->slot).values.size() == 32 * 9 &&
        (cursor_.live || !filter->step || *filter->step <= cursor_.step)) inset = *filter;
    bind_pair(input, pair);
    pen["filter"] = bool(inset);
    if (inset) input.bound_sources.push_back(std::move(*inset));
    if (input.panel_id == bindings.pad) {
        pen["revision"] = revision_;
        pen["pixels"] = pixels_;
        pen["request_full"] = request && need_full_ && !full_ && !waiting_;
    } else if (input.panel_id == bindings.evidence) {
        pen["target_version"] = store ? store->version(target_class) : 0;
        if (local_target_) input.states["target_class"] = *local_target_;
        if (request && !evidence_stopped_ && !scores_ && needs_scores()) {
            const auto& tensor = work_->slots.at("eval_input");
            std::vector<float> values(784);
            std::memcpy(values.data(), tensor.data(), tensor.nbytes());
            pen["work"] = {{"id", work_->id}, {"size", square_}, {"values", values}};
        }
    }
}

void Controller::intake(const UiFrameInput& input, UiPanelDrawOutput& out, int stamp, const cb::ValueStore* store) {
    const bool pad = input.panel_id == bindings.pad;
    if (!pad && input.panel_id != bindings.evidence) return;
    auto commands = take_inputs(out.commands, [](const auto& cmd) {
        return cmd.name == "stroke.edit" ||
               (cmd.name == "run.eval" && cmd.buffers.count("values") && cmd.args.contains("shape"));
    });
    out.commands_queued = out.commands.size();
    auto changes = take_inputs(out.state_writes, [pad](const auto& write) {
        return pad ? write.id == "stamp_digit" : write.id == "square_size" || write.id == "target_class";
    });
    auto cursor = take_inputs(out.cursor_writes, [pad](const auto& write) {
        return pad && write.kind == UiCursorWrite::Kind::set && write.live == true &&
               !write.step && !write.speed && write.playing != true;
    });
    if (!out.error.ok() || !input.props.contains("stroke") || input.run != source_.run() ||
        input.cursor.live != cursor_.live ||
        (!cursor_.live && input.cursor.step != cursor_.step)) return;
    const auto& pen = input.props.at("stroke");
    if (pen.at("epoch") != epoch_) return;
    const bool writable = writable_ && input.can_evaluate && !input.viewer_only && !pad_stopped_;
    if (pad) {
        if (!writable || pen.at("revision") != revision_) return;
        for (const auto& command : commands) {
            if (command.name != "stroke.edit") continue;
            const auto& args = command.args;
            if (!args.contains("revision") || args.at("revision") != revision_ + 1 ||
                !args.contains("action") || !args.at("action").is_string() ||
                !args.contains("gesture") || !args.at("gesture").is_number_integer() || args.at("gesture") < 0)
                return;
            const auto action = args.at("action").get<std::string>();
            const bool button = action == "stamp" || action == "clear" || action == "center";
            if (!button && action != "ink" && action != "release" && action != "cancel") return;
            if (button != (args.at("gesture") == 0)) return;
            auto raw = pixels(command, "raw");
            if (raw.empty() || std::any_of(raw.begin(), raw.end(), [](float v) { return v < 0 || v > 1; })) return;
            if (action == "clear" && std::any_of(raw.begin(), raw.end(), [](float v) { return v != 0; })) return;
            if (!cursor_.live) {
                if (cursor.size() != 1) return;
                follow = std::move(cursor);
            }
            const bool reset = std::any_of(changes.begin(), changes.end(),
                [](const auto& w) { return w.id == "stamp_digit" && w.value == -1; });
            // A newer external stamp supersedes the dispatched one.
            if (reset && input.states.value("stamp_digit", -1) != stamp) {
                follow.clear();
                invalidated = true;
                return;
            }
            if (action == "release" && raw == pixels_ && cursor_.live) return;
            edit_ = Edit{std::move(raw), action, reset, {}};
            break;
        }
    } else {
        if (evidence_stopped_) return;
        for (const auto& write : changes) {
            // state.set records Luau numbers as doubles.
            if (!write.value.is_number() || write.value < -1 || write.value > 9) continue;
            const int value = write.value.get<int>();
            if (write.value != value) continue;
            if (write.id == "target_class" && input.source_revision == current) {
                // Drop the worker's map as well as its write if the visible pin is obsolete.
                invalidated = true;
                if (writable && cursor_.live) {
                    if (store && pen.at("target_version") != store->version(target_class)) continue;
                    if (store && !local_target_ && input.states.value("target_class", -1) != store->value(target_class))
                        continue;
                    local_target_.reset();
                    writes.push_back(write);
                } else local_target_ = value;
            }
            if (write.id == "square_size" && writable && cursor_.live && square_size(value) &&
                input.states.contains("square_size") && input.states.at("square_size") == square_ && value != square_) {
                writes.push_back(write);
                change_square(value);
                invalidated = true;
            }
        }
    }
    if (!writable || !cursor_.live) return;
    for (auto& cmd : commands) {
        if (cmd.name != "run.eval" || cmd.evaluation_id.empty() || cmd.evaluation_run != input.run ||
            !cmd.args.contains("shape") || cmd.args.at("shape") != json::array({1, 1, 28, 28}) ||
            pixels(cmd, "values").empty()) continue;
        if (pad) {
            if (cmd.args.size() != 1 || !cmd.parent_evaluation.empty()) continue;
            if (edit_) edit_->intent = std::move(cmd);
            else if (need_full_ && pen.at("request_full") == true) {
                waiting_ = std::move(cmd);
                need_full_ = false;
            }
        } else if (pen.contains("work") && !scores_ && needs_scores() && cmd.parent_evaluation == work_->id &&
                   echoes(cmd, *work_) &&
                   cmd.args.contains("tag") && cmd.args.at("tag").is_number_integer() &&
                   cmd.args.contains("key") && cmd.args.at("key") == "evidence" &&
                   cmd.args.contains("reply") && cmd.args.at("reply") == "scores" &&
                   cmd.args.contains("expand") && cmd.args.at("expand") ==
                       json{{"occlude", {{"size", square_}, {"stride", 1}, {"fill", 0}}}}) {
            child_ = std::move(cmd);
        }
    }
}

void Controller::accept_input(bool followed) {
    if (!edit_ || (!cursor_.live && !followed)) return;
    auto& edit = *edit_;
    if (followed) {
        cursor_.live = true;
        next_ = shown_;
        wanted = current;
        invalidated = true;
    }
    if (edit.reset_stamp) writes.push_back({"stamp_digit", -1});
    ++revision_;
    pixels_ = std::move(edit.pixels);
    has_ink_ = std::any_of(pixels_.begin(), pixels_.end(), [](float v) { return v > 0; });
    if (!has_ink_ || edit.action == "stamp" || edit.action == "center" || edit.action == "cancel") {
        replace();
        if (!has_ink_) live_.reset();
        else if (!followed) live_ = shown_;
        next_ = shown_;
        wanted = current;
    }
    waiting_ = has_ink_ && !followed ? std::move(edit.intent) : std::nullopt;
    need_full_ = has_ink_ && !waiting_;
    edit_.reset();
}

void Controller::fail(const std::string& panel) {
    if (panel == bindings.pad) {
        ++epoch_;
        edit_.reset();
        follow.clear();
    }
    if (panel == bindings.evidence) child_.reset();
}

bool Controller::ready(const Placements& places) const {
    for (const auto& [id, place] : places)
        if (place.active() && (place.pending() || !place.ready(wanted))) return false;
    return true;
}

void Controller::stage(Placements& places) {
    // Intake can span frames. Wait for the input decision, independent of uploads.
    if (received_ && std::none_of(places.begin(), places.end(), [](const auto& item) {
            return item.second.active() && item.second.pending();
        })) accept_scores();
    if (invalidated) {
        for (auto& [id, place] : places) place.discard();
    } else if (ready(places) && std::any_of(places.begin(), places.end(),
                                           [](const auto& item) { return item.second.active(); })) {
        shown_ = next_;
        current = wanted;
    }
    // Install every replay before committing even the first panel's effects.
    for (auto& [id, place] : places) {
        const auto* retained = place.stage(current);
        // The piece supplies its own absence text once it draws the miss.
        if (retained && (place.mark_previous || (missing_ && shown_)))
            place.mark_previous = !retained->props.at("stroke").at("missing").get<bool>();
    }
}

std::optional<Request> Controller::submit(const std::string& panel) {
    if (received_ || invalidated || current != wanted || !writable_ || !cursor_.live || pad_stopped_) return {};
    const bool child = panel == bindings.evidence;
    if (!child && panel != bindings.pad) return {};
    auto& lane = child ? scores_ : full_;
    auto& intent = child ? child_ : waiting_;
    if (lane || !intent) return {};
    if (child && (evidence_stopped_ || !needs_scores() || intent->parent_evaluation != work_->id)) return {};
    if (!history_.claim(intent->evaluation_run)) return {};
    Request request{std::move(*intent), std::make_shared<std::optional<bool>>()};
    intent.reset();
    lane = Flight{request, child ? work_ : Parent{}, cursor_.latest, {}};
    return request;
}

}  // namespace caliper_host::stroke
