#pragma once
// ============================================================================
// Caliper's configuration of the vendored ImGuiFileDialog, in place of its own
// ImGuiFileDialogConfig.h (cmake/Dependencies.cmake gives the library
// CUSTOM_IMGUIFILEDIALOG_CONFIG). Only the dialog's words change: plain Title
// Case labels for the start screen's folder dialog (Open Project, Location),
// with no "[Dir]" prefix on the rows. Nothing here changes the library's types
// or features, so code built with the library's own configuration (an
// instrument's copy from the SDK) stays compatible.
// ============================================================================

// Buttons beside the path.
#define createDirButtonString "New Folder"
#define resetButtonString "Reset"
#define editPathButtonString "Edit Path"
#define buttonCreateDirString "New Folder"
#define buttonResetPathString "Reset to the Current Folder"
#define buttonEditPathString "Edit Path"
#define buttonResetSearchString "Reset Search"

// The search field and the field under the list.
#define searchString "Search"
#define dirNameString "Folder"
#define fileNameString "Name"

// Row prefixes: a folder chooser lists folders only, so they need no mark.
#define dirEntryString ""
#define linkEntryString ""
#define fileEntryString ""

// Table headers.
#define tableHeaderFileNameString "Name"

// The answer buttons.
#define okButtonString "Open"
#define cancelButtonString "Cancel"
