// Reader of the WebAssembly binary format for the module ABI (ui_wasm_module.h). It reads only
// the sections the ABI needs and skips the others by their size. The engine validates the full
// module before this reader runs; the reader still checks every bound, so it never reads past
// the end of malformed input.

#include "ui_piece/ui_wasm_module.h"

#include <string>

namespace caliper_ui::wasm {
namespace {

struct Cursor {
    const unsigned char* p;
    const unsigned char* end;
    bool ok = true;

    std::size_t left() const { return static_cast<std::size_t>(end - p); }

    std::uint8_t byte() {
        if (!ok || p >= end) {
            ok = false;
            return 0;
        }
        return *p++;
    }

    // Unsigned LEB128 of at most 32 bits: at most five bytes, and the fifth byte carries only
    // the top four bits.
    std::uint32_t u32() {
        std::uint32_t value = 0;
        for (int i = 0; i < 5; ++i) {
            const std::uint8_t b = byte();
            if (!ok) return 0;
            if (i == 4 && (b & 0xF0) != 0) {
                ok = false;
                return 0;
            }
            value |= static_cast<std::uint32_t>(b & 0x7F) << (7 * i);
            if ((b & 0x80) == 0) return value;
        }
        ok = false;
        return 0;
    }

    std::string_view name() {
        const std::uint32_t n = u32();
        if (!ok || n > left()) {
            ok = false;
            return {};
        }
        std::string_view s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }

    void skip(std::size_t n) {
        if (!ok || n > left()) {
            ok = false;
            return;
        }
        p += n;
    }
};

bool val_type(std::uint8_t b, ValType& out) {
    switch (b) {
        case 0x7F: out = ValType::I32; return true;
        case 0x7E: out = ValType::I64; return true;
        case 0x7D: out = ValType::F32; return true;
        case 0x7C: out = ValType::F64; return true;
        case 0x7B: out = ValType::V128; return true;
        case 0x70: out = ValType::FuncRef; return true;
        case 0x6F: out = ValType::ExternRef; return true;
        default: return false;
    }
}

ReadResult refuse(std::string text) {
    ReadResult r;
    r.error = std::move(text);
    return r;
}

const char* kMalformed = "The module is not a well-formed WebAssembly binary.";

}  // namespace

ReadResult read_module(std::string_view bytes) {
    Cursor c{reinterpret_cast<const unsigned char*>(bytes.data()),
             reinterpret_cast<const unsigned char*>(bytes.data()) + bytes.size()};
    static constexpr unsigned char kHeader[8] = {0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00};
    for (unsigned char h : kHeader) {
        if (c.byte() != h || !c.ok) return refuse("The module is not a WebAssembly 1.0 binary.");
    }

    std::vector<FuncSig> types;
    std::vector<std::uint32_t> func_types;  // type index of each defined function
    std::uint32_t imported_funcs = 0;
    bool memory_import = false;
    ReadResult out;

    while (c.ok && c.left() > 0) {
        const std::uint8_t id = c.byte();
        const std::uint32_t size = c.u32();
        if (!c.ok || size > c.left()) return refuse(kMalformed);
        Cursor s{c.p, c.p + size};
        c.skip(size);

        switch (id) {
            case 1: {  // type
                const std::uint32_t n = s.u32();
                for (std::uint32_t i = 0; s.ok && i < n; ++i) {
                    if (s.byte() != 0x60) {
                        return refuse("The module declares a type form that compiled modules do not support.");
                    }
                    FuncSig sig;
                    for (auto* list : {&sig.params, &sig.results}) {
                        const std::uint32_t m = s.u32();
                        if (!s.ok || m > s.left()) return refuse(kMalformed);
                        for (std::uint32_t k = 0; k < m; ++k) {
                            ValType t;
                            if (!val_type(s.byte(), t) || !s.ok) {
                                return refuse("The module uses a value type that compiled modules do not support.");
                            }
                            list->push_back(t);
                        }
                    }
                    types.push_back(std::move(sig));
                }
                break;
            }
            case 2: {  // import
                const std::uint32_t n = s.u32();
                for (std::uint32_t i = 0; s.ok && i < n; ++i) {
                    const std::string_view mod = s.name();
                    const std::string_view field = s.name();
                    const std::uint8_t kind = s.byte();
                    if (!s.ok) return refuse(kMalformed);
                    if (mod != "env" || field != "memory" || kind != 0x02 || memory_import) {
                        return refuse("The module imports " + std::string(mod) + "." + std::string(field) +
                                      ". A compiled module may import only its memory, env.memory.");
                    }
                    const std::uint8_t flags = s.byte();
                    if (flags > 0x01) {
                        return refuse("The module imports a shared or 64-bit memory. Compiled modules use one "
                                      "unshared 32-bit memory.");
                    }
                    out.info.memory_min_pages = s.u32();
                    if (flags == 0x01) out.info.memory_max_pages = s.u32();
                    memory_import = true;
                }
                (void)imported_funcs;
                break;
            }
            case 3: {  // function
                const std::uint32_t n = s.u32();
                if (!s.ok || n > s.left()) return refuse(kMalformed);
                for (std::uint32_t i = 0; s.ok && i < n; ++i) func_types.push_back(s.u32());
                break;
            }
            case 5: {  // memory
                if (s.u32() != 0 || !s.ok) {
                    return refuse("The module defines its own memory. A compiled module imports its memory as "
                                  "env.memory.");
                }
                break;
            }
            case 7: {  // export
                const std::uint32_t n = s.u32();
                for (std::uint32_t i = 0; s.ok && i < n; ++i) {
                    const std::string_view name = s.name();
                    const std::uint8_t kind = s.byte();
                    const std::uint32_t index = s.u32();
                    if (!s.ok) return refuse(kMalformed);
                    if (kind != 0x00) continue;  // only functions are callable
                    if (index < imported_funcs) continue;
                    const std::uint32_t local = index - imported_funcs;
                    if (local >= func_types.size() || func_types[local] >= types.size()) return refuse(kMalformed);
                    out.info.functions.emplace(std::string(name), types[func_types[local]]);
                }
                break;
            }
            case 8:  // start
                return refuse("The module has a start function. A compiled module runs code only when a piece "
                              "calls it.");
            default:  // custom and other sections
                break;
        }
        if (!s.ok) return refuse(kMalformed);
    }
    if (!c.ok) return refuse(kMalformed);

    if (!memory_import) {
        return refuse("The module does not import its memory. A compiled module imports its memory as env.memory.");
    }
    const auto check = [&](std::string_view name, const FuncSig& want) -> std::string {
        const auto it = out.info.functions.find(name);
        if (it == out.info.functions.end()) {
            return "The module does not export " + std::string(name) + ".";
        }
        if (it->second.params != want.params || it->second.results != want.results) {
            return "The module exports " + std::string(name) + " with the wrong signature.";
        }
        return {};
    };
    if (std::string e = check(kAllocExport, FuncSig{{ValType::I32}, {ValType::I32}}); !e.empty()) {
        return refuse(e + " A compiled module exports caliper_alloc(size: i32) -> i32.");
    }
    if (std::string e = check(kFreeExport, FuncSig{{ValType::I32, ValType::I32}, {}}); !e.empty()) {
        return refuse(e + " A compiled module exports caliper_free(ptr: i32, size: i32).");
    }
    out.ok = true;
    return out;
}

}  // namespace caliper_ui::wasm
