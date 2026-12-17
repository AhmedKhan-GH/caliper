#!/bin/sh
# Install an extracted Caliper Linux desktop release into an explicit prefix.
# For an offline install, use UV_OFFLINE with a local UV_FIND_LINKS wheelhouse
# or a prepared UV_CACHE_DIR, and UV_PYTHON_DOWNLOADS=never with Python 3.12.
set -eu

die() {
    printf 'caliper install: %s\n' "$*" >&2
    exit 1
}

usage() {
    die 'usage: sh install.sh --prefix <dir> [--demos mnist]'
}

setup_runtime() {
    UV_PYTHON_INSTALL_DIR="$runtime/python"
    export UV_PYTHON_INSTALL_DIR
    if [ -z "${UV_CACHE_DIR:-}" ]; then
        UV_NO_CACHE=1
        export UV_NO_CACHE
    fi
    if [ -z "${UV_MANAGED_PYTHON:-}" ] && [ -z "${UV_NO_MANAGED_PYTHON:-}" ] &&
       [ "${UV_PYTHON_DOWNLOADS:-}" != never ]; then
        UV_MANAGED_PYTHON=1
        export UV_MANAGED_PYTHON
    fi

    uv="$source_runtime/bin/uv"
    python="$runtime/venv/bin/python"
    if [ ! -x "$python" ]; then
        "$uv" venv --python 3.12 "$runtime/venv"
    fi

    if [ "${CALIPER_INSTALL_SKIP_LOCK:-0}" = 1 ]; then
        set --
    else
        "$uv" pip install --python "$python" --compile-bytecode --link-mode copy \
            --require-hashes -r "$source_runtime/requirements.lock"
        set -- --no-deps
    fi

    if [ "$demos" = mnist ]; then
        # Use the CUDA wheels from the Linux producer install.
        "$uv" pip install --python "$python" --compile-bytecode --link-mode copy \
            --index-url https://download.pytorch.org/whl/cu132 \
            'torch==2.15.0+cu132' 'torchvision==0.29.1+cu132'
    fi
    "$uv" pip install --python "$python" --compile-bytecode --link-mode copy \
        --reinstall-package caliper "$@" "$wheel"
}

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = aarch64 ] || die 'requires Linux aarch64'
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
demos=
prefix=

case "${1:-}" in
    --runtime-only)
        # The app calls this copy from share/caliper.
        source_runtime="$script_dir"
        runtime="$source_runtime"
        shift
        ;;
    --prefix)
        [ "$#" -ge 2 ] && [ -n "$2" ] || usage
        case "$2" in
            /*) prefix="$2" ;;
            *) prefix="./$2" ;;
        esac
        [ -x "$script_dir/bin/caliper" ] && [ -x "$script_dir/bin/caliper-mcp" ] ||
            die 'run install.sh from the extracted release'
        source_runtime="$script_dir/share/caliper"
        shift 2
        ;;
    *) usage ;;
esac
if [ "$#" -eq 2 ] && [ "$1" = --demos ] && [ "$2" = mnist ]; then
    demos=mnist
else
    [ "$#" -eq 0 ] || usage
fi

[ -x "$source_runtime/bin/uv" ] || die "bundled uv is missing from $source_runtime/bin"
set -- "$source_runtime"/wheels/caliper-*.whl
[ "$#" -eq 1 ] && [ -f "$1" ] || die "expected one Caliper wheel in $source_runtime/wheels"
wheel="$1"

if [ -n "$prefix" ]; then
    mkdir -p -- "$prefix"
    prefix=$(CDPATH= cd -- "$prefix" && pwd -P)
    runtime="$prefix/share/caliper"
    mkdir -p -- "$runtime"
fi
setup_runtime

if [ "$runtime" != "$source_runtime" ]; then
    mkdir -p -- "$prefix/bin" "$runtime/wheels"
    cp -a --remove-destination -- "$source_runtime/bin" "$source_runtime/examples" \
        "$source_runtime/demos.json" "$source_runtime/install.sh" \
        "$source_runtime/requirements.lock" "$source_runtime/uv.lock" "$runtime/"
    installed_wheel="$runtime/wheels/${wheel##*/}"
    cp --remove-destination -- "$wheel" "$installed_wheel"
    for old_wheel in "$runtime"/wheels/caliper-*.whl; do
        [ "$old_wheel" = "$installed_wheel" ] || rm -f -- "$old_wheel"
    done
    cp -a --remove-destination -- "$script_dir/bin/." "$prefix/bin/"
fi

if [ -n "$prefix" ]; then
    printf 'Caliper installed at %s\n' "$prefix/bin/caliper"
else
    printf 'Caliper Python configured at %s\n' "$runtime/venv"
fi
