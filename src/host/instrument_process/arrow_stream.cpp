#include "arrow_stream.h"
#include "../../caliper_codes.gen.h"

#include <arrow/buffer.h>
#include <arrow/c/bridge.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <algorithm>
#include <array>

namespace caliper_surface::service {
namespace {
class TableOutput final : public arrow::io::OutputStream {
public:
    arrow::Status Close() override { closed_ = true; return arrow::Status::OK(); }
    bool closed() const override { return closed_; }
    arrow::Result<int64_t> Tell() const override { return bytes.size(); }
    arrow::Status Write(const void* data, int64_t count) override {
        if (count < 0 || uint64_t(count) > kMessageBytes - bytes.size())
            return arrow::Status::CapacityError(caliper_codes::kAppInstrumentProcessResultLimit, ": The table exceeds the instrument service message limit.");
        if (count) {
            const auto required = bytes.size() + static_cast<size_t>(count);
            if (required > bytes.capacity())
                bytes.reserve(std::min<size_t>(kMessageBytes, std::max(required, bytes.capacity() * 2)));
            const auto* begin = static_cast<const uint8_t*>(data);
            bytes.insert(bytes.end(), begin, begin + count);
        }
        return arrow::Status::OK();
    }
    std::vector<uint8_t> bytes;
private:
    bool closed_ = false;
};
} // namespace

Message encode_table(ArrowArrayStream& input, size_t* remaining) {
    auto reader = arrow::ImportRecordBatchReader(&input);
    if (!reader.ok()) return failure(reader.status().ToString());
    TableOutput output;
    auto writer = arrow::ipc::MakeStreamWriter(&output, (*reader)->schema());
    if (!writer.ok()) return failure(writer.status().ToString());
    for (;;) {
        if (remaining) *remaining = kMessageBytes - output.bytes.size();
        auto batch = (*reader)->Next();
        if (!batch.ok()) return failure(batch.status().ToString());
        if (!*batch) break;
        auto status = (*writer)->WriteRecordBatch(**batch);
        if (!status.ok()) return failure(status.ToString());
    }
    auto status = (*writer)->Close();
    if (!status.ok()) return failure(status.ToString());
    Message reply{Op::ok};
    reply.bytes = std::move(output.bytes);
    return reply;
}

bool decode_table(Message result, ArrowArrayStream* out, std::string& error) {
    if (result.op == Op::error || !out) {
        error = result.op == Op::error ? std::move(result.text) : "Missing Arrow stream output.";
        return false;
    }
    // Our IPC writer emits the Arrow continuation marker and a zero-length
    // message at end of stream. Arrow also accepts a bare EOF.
    constexpr std::array<uint8_t, 8> end_marker{255, 255, 255, 255, 0, 0, 0, 0};
    if (result.op != Op::ok || !result.name.empty() || !result.text.empty() ||
        !fits(result) || result.bytes.size() < end_marker.size() ||
        !std::equal(end_marker.rbegin(), end_marker.rend(), result.bytes.rbegin())) {
        error = "Invalid Arrow IPC reply.";
        return false;
    }
    auto buffer = arrow::Buffer::FromVector(std::move(result.bytes));
    auto source = std::make_shared<arrow::io::BufferReader>(buffer);
    auto reader = arrow::ipc::RecordBatchStreamReader::Open(source);
    if (!reader.ok()) { error = reader.status().ToString(); return false; }
    arrow::RecordBatchVector batches;
    for (;;) {
        auto before = source->Tell();
        if (!before.ok()) { error = before.status().ToString(); return false; }
        auto batch = (*reader)->Next();
        if (!batch.ok()) { error = batch.status().ToString(); return false; }
        if (!*batch) {
            if (*before != buffer->size() - static_cast<int64_t>(end_marker.size())) {
                error = "Missing or misplaced Arrow IPC end marker.";
                return false;
            }
            break;
        }
        const auto valid = (*batch)->ValidateFull();
        if (!valid.ok()) { error = valid.ToString(); return false; }
        batches.push_back(std::move(*batch));
    }
    if (source->Tell().ValueOr(-1) != buffer->size()) {
        error = "Unexpected bytes after the Arrow IPC stream.";
        return false;
    }
    auto checked = arrow::RecordBatchReader::Make(std::move(batches), (*reader)->schema());
    if (!checked.ok()) { error = checked.status().ToString(); return false; }
    ArrowArrayStream stream{};
    auto status = arrow::ExportRecordBatchReader(*checked, &stream);
    if (!status.ok()) { error = status.ToString(); return false; }
    *out = stream;
    return true;
}

} // namespace caliper_surface::service
