#pragma once
// ============================================================================
// open_url.h: hands a link of Caliper API's browser viewer to the person's
// default browser, for the blueprint page's Open in browser action (src/main.cpp).
//
// Only a link of this machine's loopback API is opened:
// http://127.0.0.1:<port>/v0/blueprint?..., of the characters a link of the
// viewer holds, so nothing else can reach the browser through it. The link
// carries a single-use launch code, thus it never goes on a command line,
// where every local user can read it: macOS opens it in this process through
// Launch Services (LSOpenCFURLRef), with no child process, and the other
// platforms refuse in this beta. The call does not wait for the browser.
// ============================================================================
#include <string>
#include <vector>

namespace caliper_host {

// True for a link of the browser viewer on loopback (see above): its query
// is the token, of [A-Za-z0-9_-], and at most one instrument, which
// viewer_instrument_id() takes, and nothing else.
bool viewer_link_openable(const std::string& url);

// True for an id a link of the viewer may name, by the workspace's rule for
// an instrument id (the blueprint format's): a lower-case letter, then at most 63
// lower-case letters, digits, _ or -. So never "." or "..".
bool viewer_instrument_id(const std::string& id);

// Starts argv[0] (an absolute path on macOS, looked up on PATH elsewhere)
// without waiting for it, with only the standard descriptors, each on
// /dev/null (POSIX_SPAWN_CLOEXEC_DEFAULT on macOS, closefrom on glibc), the
// default signal mask and dispositions, in a process group of its own; it is
// reaped off the calling thread. False, with the reason, when it cannot be
// started. Not on Windows.
bool spawn_detached(const std::vector<std::string>& argv, std::string* why);

// Opens `url` in the default browser; false, with the reason, when the link
// is not one viewer_link_openable() takes, the browser cannot be started, or
// the platform is not macOS.
bool open_in_default_browser(const std::string& url, std::string* why);

// What open_in_default_browser() hands a checked link to. A test sets its own,
// since the system's would open the person's browser; nullptr goes back to
// the system's.
using UrlOpener = bool (*)(const std::string& url, std::string* why);
void set_url_opener(UrlOpener opener);

}  // namespace caliper_host
