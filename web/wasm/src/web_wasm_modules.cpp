// Caliper Web's engine for compiled modules (docs/development/ui-pieces.md "Compiled Modules"): the
// page's own WebAssembly. caliper-views.wasm keeps each compiled module and instance in a table on
// the Emscripten Module object and reaches it through EM_JS. A module is at most 256 KiB, below
// the size above which Chromium refuses a synchronous compile on the main thread, so compile and
// instantiation are synchronous, like the calls. The page cannot interrupt a call on its main
// thread: CallGuard is checked by the binding after the call returns, and notify_cancel does
// nothing here.

#include "ui_piece/ui_wasm_module.h"

#include <emscripten.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

// Each bridge function writes its error into err (UTF-8, NUL-terminated, cut to err_len - 1 bytes)
// with TextEncoder, so it needs no runtime helper that Closure or dead-code elimination could drop.
EM_JS(int, caliper_wasm_compile, (const std::uint8_t* bytes, int len, char* err, int err_len), {
    const t = Module['caliperWasm'] || (Module['caliperWasm'] = {'modules': [], 'instances': []});
    const fail = (e) => {
        const b = new TextEncoder().encode(String((e && e.message) || e)).subarray(0, err_len - 1);
        HEAPU8.set(b, err);
        HEAPU8[err + b.length] = 0;
        return -1;
    };
    try {
        const copy = HEAPU8.slice(bytes, bytes + len);
        const mod = new WebAssembly.Module(copy);
        t['modules'].push(mod);
        return t['modules'].length - 1;
    } catch (e) {
        return fail(e);
    }
});

EM_JS(void, caliper_wasm_drop_module, (int id), { Module['caliperWasm']['modules'][id] = null; });

EM_JS(int, caliper_wasm_instantiate, (int mod, int min_pages, int max_pages, char* err, int err_len), {
    const t = Module['caliperWasm'];
    const fail = (e) => {
        const b = new TextEncoder().encode(String((e && e.message) || e)).subarray(0, err_len - 1);
        HEAPU8.set(b, err);
        HEAPU8[err + b.length] = 0;
        return -1;
    };
    try {
        const memory = new WebAssembly.Memory({'initial': min_pages >>> 0, 'maximum': max_pages >>> 0});
        const inst = new WebAssembly.Instance(t['modules'][mod], {'env': {'memory': memory}});
        t['instances'].push({'exports': inst.exports, 'memory': memory});
        return t['instances'].length - 1;
    } catch (e) {
        return fail(e);
    }
});

EM_JS(void, caliper_wasm_drop_instance, (int id), { Module['caliperWasm']['instances'][id] = null; });

// args and results are doubles; i32 values arrive already as exact 32-bit integers, and the JS API
// converts each double to the declared parameter type (ToInt32, fround or identity).
EM_JS(int, caliper_wasm_call,
      (int id, const char* name, const double* args, int nargs, double* results, int nresults, char* err,
       int err_len),
      {
          const e = Module['caliperWasm']['instances'][id];
          // The same trap texts as wasmtime's trap codes (src/host/ui_piece/ui_wasm_wasmtime.cpp), from
          // the messages of V8, SpiderMonkey and JavaScriptCore.
          const canon = (m) => {
              const t = m.toLowerCase();
              if (t.includes('unreachable')) return 'unreachable instruction';
              if (t.includes('table') && (t.includes('out of bounds') || t.includes('bounds'))) return 'out-of-bounds table access';
              if (t.includes('out of bounds') || t.includes('index out of')) return 'out-of-bounds memory access';
              if (t.includes('divide by zero') || t.includes('division by zero')) return 'integer divide by zero';
              if (t.includes('integer overflow')) return 'integer overflow';
              if (t.includes('unrepresentable') || t.includes('invalid conversion')) return 'invalid conversion to integer';
              if (t.includes('call stack') || t.includes('too much recursion')) return 'call stack exhausted';
              if (t.includes('signature') || t.includes('null function')) return 'indirect call signature mismatch';
              return m;
          };
          const fail = (x) => {
              const b = new TextEncoder().encode(canon(String((x && x.message) || x))).subarray(0, err_len - 1);
              HEAPU8.set(b, err);
              HEAPU8[err + b.length] = 0;
              return 0;
          };
          try {
              const fn = e['exports'][UTF8ToString(name)];
              const a = new Array(nargs);
              for (let i = 0; i < nargs; i++) a[i] = HEAPF64[(args >> 3) + i];
              let r = fn.apply(null, a);
              if (nresults === 0) r = [];
              else if (nresults === 1) r = [r];
              for (let i = 0; i < nresults; i++) HEAPF64[(results >> 3) + i] = Number(r[i]);
              return 1;
          } catch (x) {
              return fail(x);
          }
      });

EM_JS(double, caliper_wasm_memory_size, (int id), {
    return Module['caliperWasm']['instances'][id]['memory'].buffer.byteLength;
});

// The guest's ArrayBuffer detaches when its memory grows, so each copy takes the current buffer.
EM_JS(void, caliper_wasm_write, (int id, std::uint32_t ptr, const void* src, std::uint32_t len), {
    const m = Module['caliperWasm']['instances'][id]['memory'];
    new Uint8Array(m.buffer).set(HEAPU8.subarray(src >>> 0, (src >>> 0) + (len >>> 0)), ptr >>> 0);
});

EM_JS(void, caliper_wasm_read, (int id, std::uint32_t ptr, void* dst, std::uint32_t len), {
    const m = Module['caliperWasm']['instances'][id]['memory'];
    HEAPU8.set(new Uint8Array(m.buffer, ptr >>> 0, len >>> 0), dst >>> 0);
});

constexpr int kErrBytes = 512;

class WebInstance final : public caliper_ui::wasm::Instance {
public:
    explicit WebInstance(int id) : id_(id) {}
    ~WebInstance() override { caliper_wasm_drop_instance(id_); }

    bool call(std::string_view name, const std::vector<caliper_ui::wasm::Value>& args,
              std::vector<caliper_ui::wasm::Value>& results, const caliper_ui::wasm::CallGuard&,
              std::string& error) override {
        using caliper_ui::wasm::ValType;
        std::vector<double> in(args.size());
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto& v = args[i];
            in[i] = v.type == ValType::I32 ? static_cast<double>(v.i32) : v.type == ValType::F32 ? v.f32 : v.f64;
        }
        std::vector<double> out(results.size());
        const std::string fn(name);
        char err[kErrBytes] = {0};
        if (!caliper_wasm_call(id_, fn.c_str(), in.data(), static_cast<int>(in.size()), out.data(),
                               static_cast<int>(out.size()), err, kErrBytes)) {
            error = err;
            return false;
        }
        // The binding sized and typed `results` from the signature; each result fills only the field
        // of its type (an f64 result can be NaN or out of the i32 range).
        for (std::size_t i = 0; i < results.size(); ++i) {
            switch (results[i].type) {
                case ValType::F64: results[i].f64 = out[i]; break;
                case ValType::F32: results[i].f32 = static_cast<float>(out[i]); break;
                default: results[i].i32 = static_cast<std::int32_t>(out[i]); break;
            }
        }
        return true;
    }

    std::uint64_t memory_size() override { return static_cast<std::uint64_t>(caliper_wasm_memory_size(id_)); }
    void write(std::uint32_t ptr, const void* src, std::size_t len) override {
        if (len > 0) caliper_wasm_write(id_, ptr, src, static_cast<std::uint32_t>(len));
    }
    void read(std::uint32_t ptr, void* dst, std::size_t len) override {
        if (len > 0) caliper_wasm_read(id_, ptr, dst, static_cast<std::uint32_t>(len));
    }

private:
    int id_;
};

class WebModule final : public caliper_ui::wasm::Module {
public:
    explicit WebModule(int id) : id_(id) {}
    ~WebModule() override { caliper_wasm_drop_module(id_); }

    std::unique_ptr<caliper_ui::wasm::Instance> instantiate(std::uint32_t min_pages, std::uint32_t max_pages,
                                                            const caliper_ui::wasm::CallGuard&,
                                                            std::string& error) override {
        char err[kErrBytes] = {0};
        const int id = caliper_wasm_instantiate(id_, static_cast<int>(min_pages), static_cast<int>(max_pages), err,
                                                kErrBytes);
        if (id < 0) {
            error = err;
            return nullptr;
        }
        return std::make_unique<WebInstance>(id);
    }

private:
    int id_;
};

}  // namespace

namespace caliper_ui::wasm {

std::shared_ptr<Module> compile_module(std::string_view bytes, std::string& error) {
    char err[kErrBytes] = {0};
    const int id = caliper_wasm_compile(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                                        static_cast<int>(bytes.size()), err, kErrBytes);
    if (id < 0) {
        error = err;
        return nullptr;
    }
    return std::make_shared<WebModule>(id);
}

void notify_cancel() {}

}  // namespace caliper_ui::wasm
