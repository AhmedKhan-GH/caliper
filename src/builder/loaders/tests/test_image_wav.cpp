// Tests of the image and WAV readers and the HDF5 refusal, on files made in
// code: PNGs through stb_image_write, a baseline JPEG fixture, and WAV files byte by byte.
#include <caliper_builder/loaders/tensor_readers.h>

#include <doctest/doctest.h>

#include <cstdlib>
#include <iterator>

#include "test_formats.h"

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#endif
#include <stb_image_write.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

using namespace caliper_builder;
using namespace loaders_test;

namespace {

std::vector<double> values(const TensorData& t) {
    std::vector<double> v;
    for (uint64_t i = 0; i < t.numel(); ++i) v.push_back(t.element(i));
    return v;
}

void collect(void* context, void* data, int size) {
    auto* out = static_cast<std::vector<uint8_t>*>(context);
    append(*out, data, static_cast<std::size_t>(size));
}

std::vector<uint8_t> png(int w, int h, int comp, const std::vector<uint8_t>& pixels) {
    std::vector<uint8_t> out;
    stbi_write_png_to_func(collect, &out, w, h, comp, pixels.data(), w * comp);
    return out;
}

// Valid baseline 8x8 RGB (200, 100, 50) quality-100 4:4:4 JFIF fixture, used instead of
// stbi_write_jpg_to_func (which shifts a negative signed int in stb_image_write.h:1263).
constexpr uint8_t kFlatRgb8x8Jpeg[] = {
    0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0xFF, 0xC0,
    0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
    0x01, 0xFF, 0xC4, 0x00, 0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
    0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
    0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
    0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23,
    0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17,
    0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A,
    0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
    0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
    0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5,
    0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1,
    0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xC4, 0x00, 0x1F, 0x01, 0x00, 0x03,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x11, 0x00,
    0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
    0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
    0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15,
    0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27,
    0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
    0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6,
    0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4,
    0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9,
    0xFA, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0xE7,
    0xEB, 0xFC, 0xAF, 0x3F, 0xDB, 0x03, 0xFF, 0xD9,
};

std::vector<uint8_t> be32(uint32_t v) {
    return {static_cast<uint8_t>(v >> 24), static_cast<uint8_t>(v >> 16), static_cast<uint8_t>(v >> 8),
            static_cast<uint8_t>(v)};
}

// A PNG signature, an IHDR chunk that claims w x h, and an empty IDAT chunk.
std::vector<uint8_t> png_header_only(uint32_t w, uint32_t h) {
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    append(out, be32(13));
    append(out, std::string("IHDR"));
    append(out, be32(w));
    append(out, be32(h));
    append(out, std::vector<uint8_t>{8, 2, 0, 0, 0});
    append(out, be32(0));
    append(out, be32(0));
    append(out, std::string("IDAT"));
    append(out, be32(0));
    return out;
}

}  // namespace

TEST_CASE("PNG decodes exactly, with channel conversion") {
    const std::string dir = fresh_dir("image_png");
    // 3 wide, 2 high, RGB.
    const std::vector<uint8_t> pixels = {255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90};
    write_bytes(dir + "/rgb.png", png(3, 2, 3, pixels));
    TensorReadResult r = read_image(dir + "/rgb.png");
    REQUIRE_MESSAGE(r.error.ok(), r.error.message);
    REQUIRE(r.tensors.size() == 1);
    CHECK(r.tensors[0].name == "rgb");
    CHECK(r.tensors[0].data.dtype() == DType::u8);
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{2, 3, 3});
    CHECK(r.tensors[0].derived);
    std::vector<double> want(pixels.begin(), pixels.end());
    CHECK(values(r.tensors[0].data) == want);

    r = read_image(dir + "/rgb.png", 4);
    REQUIRE(r.error.ok());
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{2, 3, 4});
    CHECK(r.tensors[0].data.element(3) == 255);  // alpha
    r = read_image(dir + "/rgb.png", 1);
    REQUIRE(r.error.ok());
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{2, 3, 1});

    write_bytes(dir + "/grey.png", png(2, 2, 1, {0, 64, 128, 255}));
    r = read_image(dir + "/grey.png");
    REQUIRE(r.error.ok());
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{2, 2, 1});
    CHECK(values(r.tensors[0].data) == std::vector<double>{0, 64, 128, 255});
}

TEST_CASE("JPEG decodes close to its source") {
    const std::string dir = fresh_dir("image_jpeg");
    std::vector<uint8_t> pixels;
    for (int i = 0; i < 64; ++i) append(pixels, std::vector<uint8_t>{200, 100, 50});
    // flat.jpg uses a valid baseline 8x8 RGB (200, 100, 50) JFIF fixture rather than
    // stbi_write_jpg_to_func (which shifts a negative signed int in stb_image_write.h:1263).
    write_bytes(dir + "/flat.jpg", std::vector<uint8_t>(std::begin(kFlatRgb8x8Jpeg), std::end(kFlatRgb8x8Jpeg)));
    TensorReadResult r = read_image(dir + "/flat.jpg");
    REQUIRE_MESSAGE(r.error.ok(), r.error.message);
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{8, 8, 3});
    // stbi_load on a flat 8x8 quality-100 baseline 4:4:4 JFIF block is deterministic on CPU.
    const std::vector<double> want(pixels.begin(), pixels.end());
    CHECK(values(r.tensors[0].data) == want);
}

TEST_CASE("the image reader refuses hostile files") {
    const std::string dir = fresh_dir("image_hostile");
    write_bytes(dir + "/x.png", {'n', 'o', 't', ' ', 'a', 'n', ' ', 'i', 'm', 'a', 'g', 'e'});
    CHECK(read_image(dir + "/x.png").error.code == "loader.malformed");
    write_bytes(dir + "/huge.png", png_header_only(17000, 17000));  // passes stb's own check, not the pixel limit
    Error e = read_image(dir + "/huge.png").error;
    CHECK_MESSAGE(e.code == "loader.too_large", e.message);
    write_bytes(dir + "/huger.png", png_header_only(30000, 30000));  // refused by stb as too large
    e = read_image(dir + "/huger.png").error;
    CHECK_MESSAGE(e.code == "loader.too_large", e.message);
    write_bytes(dir + "/wide.png", png_header_only(100000, 1));
    CHECK(read_image(dir + "/wide.png").error.code != "");
    std::vector<uint8_t> good = png(16, 16, 3, std::vector<uint8_t>(16 * 16 * 3, 7));
    write_bytes(dir + "/cut.png", std::vector<uint8_t>(good.begin(), good.begin() + static_cast<long>(good.size() * 6 / 10)));
    CHECK(read_image(dir + "/cut.png").error.code == "loader.malformed");
    write_bytes(dir + "/ok.png", good);
    CHECK(read_image(dir + "/ok.png", 5).error.code == "loader.bad_value");
    ReaderLimits limits;
    limits.max_image_side = 8;
    CHECK(read_image(dir + "/ok.png", 0, limits).error.code == "loader.too_large");
    limits = ReaderLimits{};
    limits.max_image_file = 10;
    CHECK(read_image(dir + "/ok.png", 0, limits).error.code == "loader.too_large");
    limits = ReaderLimits{};
    limits.max_derived_bytes = 100;
    CHECK(read_image(dir + "/ok.png", 0, limits).error.code == "loader.too_large");
}

TEST_CASE("WAV encodings") {
    const std::string dir = fresh_dir("wav");
    SUBCASE("16-bit PCM stereo is mapped with its rate") {
        WavSpec s;
        s.channels = 2;
        s.rate = 44100;
        s.list_chunk = true;
        write_bytes(dir + "/a.wav", make_wav(s, raw(std::vector<int16_t>{1, -1, 2, -2, 32767, -32768})));
        TensorReadResult r = read_wav(dir + "/a.wav");
        REQUIRE_MESSAGE(r.error.ok(), r.error.message);
        const ReadTensor& t = r.tensors[0];
        CHECK(t.name == "a");
        CHECK(t.data.dtype() == DType::i16);
        CHECK(t.data.shape() == std::vector<int64_t>{3, 2});
        CHECK(t.data.is_mapped());
        CHECK(*t.rate_hz == 44100);
        CHECK(values(t.data) == std::vector<double>{1, -1, 2, -2, 32767, -32768});
    }
    SUBCASE("8-bit PCM is unsigned") {
        WavSpec s;
        s.bits = 8;
        write_bytes(dir + "/b.wav", make_wav(s, {0, 128, 255}));
        TensorReadResult r = read_wav(dir + "/b.wav");
        REQUIRE(r.error.ok());
        CHECK(r.tensors[0].data.dtype() == DType::u8);
        CHECK(values(r.tensors[0].data) == std::vector<double>{0, 128, 255});
    }
    SUBCASE("24-bit PCM is sign-extended into i32") {
        WavSpec s;
        s.bits = 24;
        write_bytes(dir + "/c.wav", make_wav(s, {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00}));
        TensorReadResult r = read_wav(dir + "/c.wav");
        REQUIRE(r.error.ok());
        CHECK(r.tensors[0].data.dtype() == DType::i32);
        CHECK(r.tensors[0].derived);
        CHECK(values(r.tensors[0].data) == std::vector<double>{-1, 8388607, -8388608, 1});
    }
    SUBCASE("32-bit PCM and float 32 and 64") {
        WavSpec s;
        s.bits = 32;
        write_bytes(dir + "/d.wav", make_wav(s, raw(std::vector<int32_t>{-5, 2000000000})));
        TensorReadResult r = read_wav(dir + "/d.wav");
        REQUIRE(r.error.ok());
        CHECK(r.tensors[0].data.dtype() == DType::i32);
        CHECK(values(r.tensors[0].data) == std::vector<double>{-5, 2000000000});
        s.format = 3;
        write_bytes(dir + "/e.wav", make_wav(s, raw(std::vector<float>{0.5f, -0.25f})));
        r = read_wav(dir + "/e.wav");
        REQUIRE(r.error.ok());
        CHECK(r.tensors[0].data.dtype() == DType::f32);
        CHECK(values(r.tensors[0].data) == std::vector<double>{0.5, -0.25});
        s.bits = 64;
        write_bytes(dir + "/f.wav", make_wav(s, raw(std::vector<double>{0.125})));
        r = read_wav(dir + "/f.wav");
        REQUIRE(r.error.ok());
        CHECK(r.tensors[0].data.dtype() == DType::f64);
    }
    SUBCASE("WAVE_FORMAT_EXTENSIBLE with PCM and float sub-formats") {
        WavSpec s;
        s.extensible = true;
        s.channels = 2;
        write_bytes(dir + "/g.wav", make_wav(s, raw(std::vector<int16_t>{3, 4})));
        TensorReadResult r = read_wav(dir + "/g.wav");
        REQUIRE_MESSAGE(r.error.ok(), r.error.message);
        CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{1, 2});
        s.sub_format = 3;
        s.bits = 32;
        s.channels = 1;
        write_bytes(dir + "/h.wav", make_wav(s, raw(std::vector<float>{1.5f})));
        r = read_wav(dir + "/h.wav");
        REQUIRE(r.error.ok());
        CHECK(r.tensors[0].data.dtype() == DType::f32);
    }
}

TEST_CASE("the WAV reader refuses hostile files") {
    const std::string dir = fresh_dir("wav_hostile");
    auto code = [&](const WavSpec& s, const std::vector<uint8_t>& samples) {
        write_bytes(dir + "/x.wav", make_wav(s, samples));
        return read_wav(dir + "/x.wav");
    };
    WavSpec s;
    s.format = 2;  // ADPCM
    CHECK(code(s, {0, 0}).error.code == "loader.unsupported");
    s = WavSpec{};
    s.extensible = true;
    s.bad_guid = true;
    CHECK(code(s, {0, 0}).error.code == "loader.unsupported");
    s = WavSpec{};
    s.block_align = 3;
    CHECK(code(s, {0, 0}).error.code == "loader.malformed");
    s = WavSpec{};
    s.channels = 0;
    CHECK(code(s, {}).error.code == "loader.malformed");
    s = WavSpec{};
    s.rate = 0;
    CHECK(code(s, {0, 0}).error.code == "loader.malformed");
    s = WavSpec{};
    s.bits = 12;
    CHECK(code(s, {0, 0}).error.code == "loader.unsupported");
    // A data chunk that claims more than the file holds is cut to what is there.
    s = WavSpec{};
    s.data_size = 1000000;
    TensorReadResult r = code(s, raw(std::vector<int16_t>{1, 2, 3}));
    REQUIRE(r.error.ok());
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{3, 1});
    CHECK(r.warnings.size() == 1);
    // A partial frame is dropped.
    s = WavSpec{};
    s.channels = 2;
    r = code(s, raw(std::vector<int16_t>{1, 2, 3}));
    REQUIRE(r.error.ok());
    CHECK(r.tensors[0].data.shape() == std::vector<int64_t>{1, 2});

    write_bytes(dir + "/rifx.wav", {'R', 'I', 'F', 'X', 0, 0, 0, 0, 'W', 'A', 'V', 'E'});
    CHECK(read_wav(dir + "/rifx.wav").error.code == "loader.unsupported");
    write_bytes(dir + "/riff.wav", {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'A', 'V', 'I', ' '});
    CHECK(read_wav(dir + "/riff.wav").error.code == "loader.malformed");
    write_bytes(dir + "/nodata.wav", {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'A', 'V', 'E'});
    CHECK(read_wav(dir + "/nodata.wav").error.code == "loader.malformed");
    write_bytes(dir + "/short.wav", {'R', 'I', 'F'});
    CHECK(read_wav(dir + "/short.wav").error.code == "loader.truncated");
    ReaderLimits limits;
    limits.max_wav_channels = 1;
    s = WavSpec{};
    s.channels = 2;
    write_bytes(dir + "/y.wav", make_wav(s, raw(std::vector<int16_t>{1, 2})));
    CHECK(read_wav(dir + "/y.wav", limits).error.code == "loader.malformed");
}

TEST_CASE("HDF5 is a refusal in this build") {
    CHECK_FALSE(hdf5_available());
    Error e = read_hdf5("any.h5").error;
    CHECK(e.code == "loader.hdf5_not_available");
    CHECK(e.message.find("Python loader") != std::string::npos);
}
