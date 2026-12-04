#include "arrow_stream.h"

#include <arrow/buffer.h>
#include <arrow/c/bridge.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>

namespace caliper_surface::service {
namespace {
class TableOutput final : public arrow::io::OutputStream {
public:
    arrow::Status Close() override { closed_ = true; return arrow::Status::OK(); }
    bool closed() const override { return closed_; }
    arrow::Result<int64_t> Tell() const override { return bytes.size(); }
    arrow::Status Write(const void* data, int64_t count) override {
        if (count < 0 || uint64_t(count) > kMessageBytes - bytes.size())
            return arrow::Status::CapacityError("The table exceeds the instrument service message limit.");
        if (count) {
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

Message encode_table(ArrowArrayStream& input) {
    auto reader = arrow::ImportRecordBatchReader(&input);
    if (!reader.ok()) return failure(reader.status().ToString());
    TableOutput output;
    auto writer = arrow::ipc::MakeStreamWriter(&output, (*reader)->schema());
    if (!writer.ok()) return failure(writer.status().ToString());
    for (;;) {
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
    auto buffer = arrow::Buffer::FromVector(std::move(result.bytes));
    auto source = std::make_shared<arrow::io::BufferReader>(std::move(buffer));
    auto reader = arrow::ipc::RecordBatchStreamReader::Open(std::move(source));
    if (!reader.ok()) { error = reader.status().ToString(); return false; }
    ArrowArrayStream stream{};
    auto status = arrow::ExportRecordBatchReader(*reader, &stream);
    if (!status.ok()) { error = status.ToString(); return false; }
    *out = stream;
    error.clear();
    return true;
}

} // namespace caliper_surface::service
