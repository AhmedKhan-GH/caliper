// The macOS folder chooser (folder_picker.h): NSOpenPanel for one folder, as a
// sheet on the app's window. Compiled with ARC (CMakeLists.txt, caliper_metal_backend).
#include "host/folder_picker.h"

#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#import <AppKit/AppKit.h>

#include <memory>
#include <utility>

namespace caliper_host {

FolderChooser native_folder_chooser(GLFWwindow* window, bool hidden) {
    if (hidden) {
        // A hidden app shows no panel: the request waits for the driver's answer.
        return [](const FolderRequest&, std::function<void(const std::string&)>) {};
    }
    return [window](const FolderRequest& request, std::function<void(const std::string&)> done) {
        @autoreleasepool {
            NSOpenPanel* panel = [NSOpenPanel openPanel];
            panel.canChooseDirectories = YES;
            panel.canChooseFiles = NO;
            panel.allowsMultipleSelection = NO;
            panel.canCreateDirectories = request.can_create ? YES : NO;
            if (!request.prompt.empty()) panel.prompt = [NSString stringWithUTF8String:request.prompt.c_str()];
            if (!request.start.empty())
                panel.directoryURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:request.start.c_str()]
                                                isDirectory:YES];
            auto answer = std::make_shared<std::function<void(const std::string&)>>(std::move(done));
            void (^finished)(NSModalResponse) = ^(NSModalResponse result) {
                std::string folder;
                if (result == NSModalResponseOK && panel.URL) folder = panel.URL.path.fileSystemRepresentation;
                (*answer)(folder);
            };
            NSWindow* host = window ? glfwGetCocoaWindow(window) : nil;
            if (host) [panel beginSheetModalForWindow:host completionHandler:finished];
            else [panel beginWithCompletionHandler:finished];
        }
    };
}

void reveal_in_finder(const std::string& folder) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:folder.c_str()] isDirectory:YES];
        [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[ url ]];
    }
}

}  // namespace caliper_host
