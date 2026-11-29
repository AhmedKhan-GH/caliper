// The out-of-line part of host_cli.h: the signal handler of `caliper serve`
// (which has C linkage, so it is defined once here) and `caliper new` (which
// renders the embedded template from examples/hello_world/). The executable
// and caliper_tests compile this file beside the header's users.
#include "host_cli.h"
#include "new_template.h"
#include <cctype>
#include <string_view>
#include <utility>

namespace caliper_host {
namespace cli_detail {

extern "C" void caliper_serve_on_signal(int) {
    if (caliper_net::Hub* h = serving_hub().load()) h->stop();
}

} // namespace cli_detail

int run_new(const CommandLine& cl, const CliContext& ctx, std::ostream& out,
            std::ostream& err) {
    namespace fs = std::filesystem;
    using cli_detail::replace_all;
    const NewInstrumentNames n = new_instrument_names(cl.operands[0]);
    if (!n.error.empty()) {
        err << "caliper: " << n.error << "\n";
        return 2;
    }
    std::error_code ec;
    const fs::path dir = fs::absolute(
        cl.operands.size() > 1 ? fs::path(cl.operands[1]) : fs::path(n.short_name), ec)
        .lexically_normal();
    if (fs::exists(dir, ec) || fs::is_symlink(dir, ec)) {
        err << "caliper: " << dir.string() << " already exists; nothing written\n";
        return 1;
    }
    fs::create_directories(dir / "tests", ec);
    if (ec) {
        err << "caliper: cannot create " << dir.string() << ": " << ec.message() << "\n";
        return 1;
    }
    std::string upper_stem = n.stem;
    for (char& c : upper_stem) c = (char)std::toupper((unsigned char)c);
    // A known SDK version becomes the find_package() floor; "<version> " keeps
    // the template's spacing when it is there and when it is not.
    const std::string sdk = ctx.sdk_version.empty() ? "" : ctx.sdk_version + " ";
    auto fill = [&](std::string_view sv) {
        std::string t(sv);
        t = replace_all(t, "@ID@", n.id);
        t = replace_all(t, "@NAME@", n.display);
        t = replace_all(t, "@CLASS@", n.class_name);
        t = replace_all(t, "@UPPER_STEM@", upper_stem);
        t = replace_all(t, "@STEM@", n.stem);
        t = replace_all(t, "@EPOCH@", std::to_string(ctx.caps.abi_epoch));
        t = replace_all(t, "@HOST_VERSION@", ctx.caps.version);
        t = replace_all(t, "@SDK_VERSION@", sdk);
        return t;
    };
    const std::pair<std::string, std::string_view> files[] = {
        {"CMakeLists.txt", new_template_cmake()},
        {n.stem + ".caliper.toml", new_template_manifest()},
        {n.stem + ".cpp", new_template_source()},
        {"tests/test_" + n.stem + ".cpp", new_template_test()},
    };
    for (const auto& [name, text] : files) {
        if (!cli_detail::write_file(dir / name, fill(text))) {
            err << "caliper: cannot write " << (dir / name).string() << "\n";
            return 1;
        }
    }
    out << "created " << dir.string() << " for instrument " << n.id << "\n";
    for (const auto& [name, text] : files) out << "  " << name << "\n";
    return 0;
}

} // namespace caliper_host
