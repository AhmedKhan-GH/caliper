#pragma once
// ============================================================================
// The start screen's recent projects. A project is a folder that the app opens
// as its workspace (VS Code: a workspace is the folder opened in a window).
// The list is one JSON file in the app-data folder, recent-projects.json, with
// the path and the last-opened time of each project, newest first and with no
// cap (JetBrains keeps its list in options/recentProjects.xml):
//
//   {"projects": [{"path": "/abs/folder", "opened_unix_ms": 1733400000000}]}
//
// Removal takes a project off the list only; its files stay (JetBrains Remove
// from Recent Projects, VS Code Remove from Recently Opened).
// ============================================================================

#include <cstdint>
#include <string>
#include <vector>

namespace caliper_host {

struct RecentProject {
    std::string path;              // absolute, lexically normal, no trailing separator
    int64_t opened_unix_ms = 0;    // the last time the app opened it
};

class RecentProjects {
public:
    RecentProjects() = default;
    // `file` "" keeps the list in memory only.
    explicit RecentProjects(std::string file) : file_(std::move(file)) {}

    // Reads the file. A missing file is an empty list; a file that does not
    // parse leaves the list empty, says why, and is not overwritten until the
    // next add or remove.
    bool load(std::string* why = nullptr);
    // Puts `folder` first with `opened_unix_ms` (an entry for the same folder
    // moves up), then writes the file.
    bool add(const std::string& folder, int64_t opened_unix_ms, std::string* why = nullptr, bool* busy = nullptr);
    // Takes `folder` off the list and writes the file. Nothing on disk is touched.
    bool remove(const std::string& folder, std::string* why = nullptr, bool* busy = nullptr);

    const std::vector<RecentProject>& projects() const { return list_; }
    // Grows by one at every change of the list, so a reader can tell it changed.
    uint64_t revision() const { return revision_; }

private:
    bool save(std::string* why) const;
    std::string file_;
    std::vector<RecentProject> list_;
    uint64_t revision_ = 0;
};

// The form a folder takes in the list: absolute and lexically normal, without a
// trailing separator ("work/" is the folder "work").
std::string project_folder(const std::string& folder);
// Whether two folders are the same one: the same folder on disk when both
// exist, else the same project_folder() text.
bool same_project(const std::string& a, const std::string& b);

// The last demo that the app opened (workspace_restore.h, last_demo()): its id,
// "" for none, and when it opened.
struct LastDemo {
    std::string id;
    int64_t opened_unix_ms = 0;
};

// The workspace at launch. The last workspace reopens, as JetBrains reopens the
// last project on startup whatever its kind: the newer of the newest recent
// project and the last demo, whose own workspace is <demo_root>/<id>/workspace,
// and the app shows its workspace at once. A newest project whose folder is
// gone leaves the start screen over `fallback`, with that project's row
// selected and marked NOT FOUND. With nothing to reopen the start screen shows
// over `fallback`. A workspace that the command line or CALIPER_WORKSPACE names
// (`chosen`) opens as it is, with the start screen, as before.
struct LaunchChoice {
    std::string workspace;    // the session's folder
    bool reopen = false;      // show its workspace at once
    std::string demo;         // the demo whose own workspace reopens, "" for a project
    std::string missing;      // the newest project's folder when it is gone
};
LaunchChoice launch_choice(bool chosen, const std::string& chosen_dir, const std::string& fallback,
                           const std::vector<RecentProject>& recent, const LastDemo& demo,
                           const std::string& demo_root);

// New Project (Xcode: a name, then a location): makes the folder
// <location>/<name> and gives its path in `folder`. The name is one folder name
// (no separator, not "." or ".."), the location an existing folder, and the
// new folder must not exist yet, so nothing that is already there is touched.
bool create_project_folder(const std::string& name, const std::string& location, std::string* folder,
                           std::string* why);
// The same checks without making the folder: true when create_project_folder
// can make <location>/<name>, with its path in `folder`.
bool check_project_folder(const std::string& name, const std::string& location, std::string* folder,
                          std::string* why);

}  // namespace caliper_host
