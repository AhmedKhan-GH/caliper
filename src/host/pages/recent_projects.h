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
    bool add(const std::string& folder, int64_t opened_unix_ms, std::string* why = nullptr);
    // Takes `folder` off the list and writes the file. Nothing on disk is touched.
    bool remove(const std::string& folder, std::string* why = nullptr);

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

// New Project (Xcode: a name, then a location): makes the folder
// <location>/<name> and gives its path in `folder`. The name is one folder name
// (no separator, not "." or ".."), the location an existing folder, and the
// new folder must not exist yet, so nothing that is already there is touched.
bool create_project_folder(const std::string& name, const std::string& location, std::string* folder,
                           std::string* why);

}  // namespace caliper_host
