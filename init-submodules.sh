#!/bin/bash

# Script to properly initialize git submodules
# This removes build artifacts and existing submodule directories before reinitializing

echo "Starting submodule initialization process..."

# Remove build directories
echo "Removing build directories..."
rm -rf cmake-build-debug
rm -rf cmake-build-release
rm -rf build

# Deinitialize and clean submodules first
echo "Cleaning git submodules..."
git submodule deinit -f --all 2>/dev/null || true

# Remove submodule entries from .git
# CI restores .git/modules from a cache (.github/actions/submodule-cache) and sets
# CALIPER_KEEP_SUBMODULE_GIT=1. The objects there are complete clones, so the update below
# checks out each pinned commit from them and fetches only a commit that they lack.
if [ "${CALIPER_KEEP_SUBMODULE_GIT:-}" = 1 ]; then
    echo "Keeping .git/modules (restored cache)..."
else
    echo "Removing .git/modules..."
    rm -rf .git/modules
fi

# Remove all third_party directories forcefully
echo "Removing all third_party directories..."
find third_party -mindepth 1 -delete 2>/dev/null || true
rm -rf third_party
mkdir -p third_party

# The wipe also removed what the superproject tracks under third_party/ directly
# rather than as submodules (stb's headers).
# Put those back from HEAD.
echo "Restoring tracked third_party files..."
git ls-files -s -- third_party | awk '$1 != "160000" { sub(/^[^\t]*\t/, ""); print }' | while IFS= read -r f; do
    git checkout HEAD -- "$f"
done

# Remove legacy pytorch submodule entry from local .git/config if present
git config --local --remove-section submodule.third_party/pytorch 2>/dev/null || true

# Sync submodule URLs
echo "Syncing submodule URLs..."
git submodule sync --recursive

# Initialize and update submodules
#
# We update each submodule individually instead of a single
# `git submodule update --init --recursive --force`. That single command aborts
# at the first submodule whose pinned commit is missing from its remote, which
# leaves every submodule processed after it un-initialized. Some pins in this
# repo reference commits that were never pushed upstream (for example a fork
# commit), so we tolerate those and fall back to the remote's default branch
# rather than failing the whole setup.
echo "Initializing submodules..."
git config -f .gitmodules --get-regexp 'path$' | awk '{print $2}' | while read -r sm_path; do
    sm_name=$(basename "$sm_path")
    if git submodule update --init --recursive --force "$sm_path" >/dev/null 2>&1; then
        echo "  ✓ $sm_name @ $(git -C "$sm_path" rev-parse --short HEAD)"
        continue
    fi

    # Pinned commit could not be checked out. This is almost always because the
    # commit recorded in the superproject is not fetchable from the submodule's
    # remote ("upload-pack: not our ref").
    sm_url=$(git config -f .gitmodules --get "submodule.$sm_path.url")
    echo "  ! $sm_name: pinned commit unavailable from $sm_url"

    if git -C "$sm_path" rev-parse HEAD >/dev/null 2>&1; then
        # `git submodule update` already cloned the repo at its default branch
        # before the checkout to the (missing) pinned commit failed. Keep it.
        echo "    -> using default branch instead: $(git -C "$sm_path" rev-parse --short HEAD)"
    else
        # Nothing usable on disk; clone the default branch ourselves.
        echo "    -> cloning default branch from $sm_url"
        rm -rf "$sm_path"
        if git clone --recursive "$sm_url" "$sm_path" >/dev/null 2>&1; then
            echo "    ✓ cloned $sm_name @ $(git -C "$sm_path" rev-parse --short HEAD)"
        else
            echo "    ✗ failed to clone $sm_name — build may not work"
        fi
    fi
done

# A cache can hold other commits than the pins. Report each submodule that is not at its pin.
git ls-files -s -- third_party | awk '$1 == "160000" { print $2, $4 }' | while read -r pin sm_path; do
    head=$(git -C "$sm_path" rev-parse HEAD 2>/dev/null || echo none)
    if [ "$head" != "$pin" ]; then
        echo "  ! $(basename "$sm_path") is at ${head:0:10}, the pinned commit is ${pin:0:10}"
    fi
done

echo ""
echo "Submodule initialization complete!"
echo "Note: PyTorch libtorch binaries will be downloaded by CMake during build."
