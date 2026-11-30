#!/bin/sh
# Caliper installer for Apple Silicon macOS (Darwin arm64).
# Usage:
#   curl -fsSL https://github.com/AhmedKhan-GH/caliper/releases/latest/download/install.sh | sh
#   sh install.sh [options]
set -eu

RELEASE_BASE_URL="${CALIPER_RELEASE_BASE_URL:-https://github.com/AhmedKhan-GH/caliper/releases/latest/download}"
ARCHIVE_NAME="Caliper-macos-arm64.tar.gz"
CHECKSUMS_NAME="SHA256SUMS"
UV_VERSION="0.13.1"
UV_SHA256="cfe454573412ff7380d15fc7dae5997ab53ffce72fce0a78e91ddbc84001acd2"
UV_URL="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-apple-darwin.tar.gz"
PROFILE_BEGIN="# >>> caliper initialize >>>"
PROFILE_END="# <<< caliper initialize <<<"

FROM_PATH=""
PREFIX=""
FEATURES=""
MODIFY_PATH=1
UNINSTALL=0
SHOW_HELP=0

TMP_DIR=""
STAGED_APP_DEST=""
UV_CACHE_TO_CLEAN=""

usage() {
  cat <<'EOF'
Install or uninstall Caliper on Apple Silicon macOS.

Usage:
  install.sh [options]

Options:
  --from <path>        Install from a local release directory, .tar.gz archive,
                       or Caliper.app bundle directory.
  --prefix <dir>       Install into an isolated prefix (<dir>/Applications,
                       <dir>/bin, and <dir>/share/caliper).
  --features <list>    Comma- or space-separated optional features to install
                       after base setup (for example: torch,interp).
  --no-modify-path     Do not update $HOME/.zprofile.
  --uninstall          Remove Caliper, its private runtime, and its profile block.
  -h, --help           Show this help text and exit.
EOF
}

die() {
  printf 'caliper install: error: %s\n' "$1" >&2
  exit 1
}

log() {
  printf 'caliper install: %s\n' "$1"
}

cleanup() {
  if [ -n "$STAGED_APP_DEST" ] && [ -e "$STAGED_APP_DEST" ]; then
    rm -rf "$STAGED_APP_DEST"
  fi
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
  if [ -n "$UV_CACHE_TO_CLEAN" ] && [ -d "$UV_CACHE_TO_CLEAN" ]; then
    rm -rf "$UV_CACHE_TO_CLEAN"
  fi
}

trap cleanup EXIT INT TERM

parse_args() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --from)
        [ "$#" -ge 2 ] || die "--from requires a path argument"
        FROM_PATH="$2"
        shift 2
        ;;
      --from=*)
        FROM_PATH="${1#--from=}"
        [ -n "$FROM_PATH" ] || die "--from requires a non-empty path"
        shift
        ;;
      --prefix)
        [ "$#" -ge 2 ] || die "--prefix requires a directory argument"
        PREFIX="$2"
        shift 2
        ;;
      --prefix=*)
        PREFIX="${1#--prefix=}"
        [ -n "$PREFIX" ] || die "--prefix requires a non-empty directory"
        shift
        ;;
      --features)
        [ "$#" -ge 2 ] || die "--features requires a feature list"
        if [ -n "$FEATURES" ]; then
          FEATURES="${FEATURES} $2"
        else
          FEATURES="$2"
        fi
        shift 2
        ;;
      --features=*)
        _fval="${1#--features=}"
        [ -n "$_fval" ] || die "--features requires a non-empty feature list"
        if [ -n "$FEATURES" ]; then
          FEATURES="${FEATURES} ${_fval}"
        else
          FEATURES="$_fval"
        fi
        shift
        ;;
      --no-modify-path)
        MODIFY_PATH=0
        shift
        ;;
      --uninstall)
        UNINSTALL=1
        shift
        ;;
      -h|--help)
        SHOW_HELP=1
        shift
        ;;
      *)
        die "unknown argument: $1 (run with --help for usage)"
        ;;
    esac
  done
}

verify_sha256_value() {
  _vfile="$1"
  _vexpected="$2"
  _vactual="$(/usr/bin/shasum -a 256 "$_vfile" | awk '{print $1}')"
  if [ "$_vactual" != "$_vexpected" ]; then
    die "SHA-256 mismatch for $_vfile (expected $_vexpected, got $_vactual)"
  fi
}

verify_sha256_from_file() {
  _vfile="$1"
  _vsums="$2"
  _vname="$3"
  _vexpected="$(awk -v target="$_vname" '
    {
      hash = $1
      name = $2
      sub(/^\*/, "", name)
      sub(/^\.\//, "", name)
      if (name == target) {
        print hash
        exit
      }
    }
  ' "$_vsums")"
  if [ -z "$_vexpected" ]; then
    die "missing SHA-256 entry for $_vname in $_vsums"
  fi
  verify_sha256_value "$_vfile" "$_vexpected"
}

strip_profile_block() {
  _src="$1"
  _dst="$2"
  awk -v begin="$PROFILE_BEGIN" -v end="$PROFILE_END" '
    $0 == begin { skip = 1; next }
    $0 == end { skip = 0; next }
    !skip { print }
  ' "$_src" > "$_dst"
}

update_profile_block() {
  _zprofile="$HOME/.zprofile"
  _tmp_profile="$TMP_DIR/zprofile.tmp"
  mkdir -p "$HOME"
  if [ -f "$_zprofile" ]; then
    strip_profile_block "$_zprofile" "$_tmp_profile"
  else
    : > "$_tmp_profile"
  fi
  {
    printf '%s\n' "$PROFILE_BEGIN"
    printf 'case ":$PATH:" in\n'
    printf '  *":%s:"*) ;;\n' "$BIN_DIR"
    printf '  *) export PATH="%s:$PATH" ;;\n' "$BIN_DIR"
    printf 'esac\n'
    printf '%s\n' "$PROFILE_END"
  } >> "$_tmp_profile"
  if [ -f "$_zprofile" ]; then
    cat "$_tmp_profile" > "$_zprofile"
    rm -f "$_tmp_profile"
  else
    mv "$_tmp_profile" "$_zprofile"
  fi
}

remove_profile_block() {
  _zprofile="$HOME/.zprofile"
  if [ ! -f "$_zprofile" ]; then
    return 0
  fi
  _tmp_profile="$TMP_DIR/zprofile.tmp"
  strip_profile_block "$_zprofile" "$_tmp_profile"
  if grep -q '[^[:space:]]' "$_tmp_profile" 2>/dev/null; then
    cat "$_tmp_profile" > "$_zprofile"
    rm -f "$_tmp_profile"
  else
    rm -f "$_zprofile" "$_tmp_profile"
  fi
}

ensure_uv() {
  UV_EXE="$RUNTIME_DIR/bin/uv"
  mkdir -p "$RUNTIME_DIR/bin"
  if [ -x "$UV_EXE" ]; then
    return 0
  fi
  if [ -n "${UV_BIN:-}" ]; then
    [ -x "$UV_BIN" ] || die "UV_BIN is set but not executable: $UV_BIN"
    cp "$UV_BIN" "$UV_EXE"
    chmod 0755 "$UV_EXE"
    return 0
  fi
  _path_uv="$(command -v uv 2>/dev/null || true)"
  if [ -n "$_path_uv" ] && [ -x "$_path_uv" ]; then
    cp "$_path_uv" "$UV_EXE"
    chmod 0755 "$UV_EXE"
    return 0
  fi

  log "downloading uv ${UV_VERSION} for Apple Silicon macOS"
  _uv_archive="$TMP_DIR/uv-aarch64-apple-darwin.tar.gz"
  _uv_extract="$TMP_DIR/uv-extract"
  mkdir -p "$_uv_extract"
  /usr/bin/curl -fsSL -o "$_uv_archive" "$UV_URL"
  verify_sha256_value "$_uv_archive" "$UV_SHA256"
  /usr/bin/tar -xzf "$_uv_archive" -C "$_uv_extract"
  _uv_extracted="$_uv_extract/uv-aarch64-apple-darwin/uv"
  [ -f "$_uv_extracted" ] || die "downloaded uv archive did not contain uv binary"
  cp "$_uv_extracted" "$UV_EXE"
  chmod 0755 "$UV_EXE"
}

stage_app_bundle() {
  _stage_dir="$TMP_DIR/stage"
  mkdir -p "$_stage_dir"

  if [ -z "$FROM_PATH" ]; then
    _dl_archive="$TMP_DIR/$ARCHIVE_NAME"
    _dl_sums="$TMP_DIR/$CHECKSUMS_NAME"
    log "downloading ${ARCHIVE_NAME}"
    /usr/bin/curl -fsSL -o "$_dl_archive" "${RELEASE_BASE_URL}/${ARCHIVE_NAME}"
    /usr/bin/curl -fsSL -o "$_dl_sums" "${RELEASE_BASE_URL}/${CHECKSUMS_NAME}"
    verify_sha256_from_file "$_dl_archive" "$_dl_sums" "$ARCHIVE_NAME"
    /usr/bin/tar -xzf "$_dl_archive" -C "$_stage_dir"
  elif [ -d "$FROM_PATH" ] && { [ -f "$FROM_PATH/Contents/Info.plist" ] || [ -x "$FROM_PATH/Contents/MacOS/caliper" ]; }; then
    cp -a "$FROM_PATH" "$_stage_dir/Caliper.app"
  elif [ -d "$FROM_PATH" ] && [ -f "$FROM_PATH/$ARCHIVE_NAME" ]; then
    if [ -f "$FROM_PATH/$CHECKSUMS_NAME" ]; then
      verify_sha256_from_file "$FROM_PATH/$ARCHIVE_NAME" "$FROM_PATH/$CHECKSUMS_NAME" "$ARCHIVE_NAME"
    fi
    /usr/bin/tar -xzf "$FROM_PATH/$ARCHIVE_NAME" -C "$_stage_dir"
  elif [ -f "$FROM_PATH" ]; then
    /usr/bin/tar -xzf "$FROM_PATH" -C "$_stage_dir"
  else
    die "install source not found or unrecognized: $FROM_PATH"
  fi

  STAGED_BUNDLE="$_stage_dir/Caliper.app"
  [ -d "$STAGED_BUNDLE" ] || die "install source did not contain Caliper.app"
  [ -f "$STAGED_BUNDLE/Contents/Info.plist" ] || die "Caliper.app is missing Contents/Info.plist"
  [ -x "$STAGED_BUNDLE/Contents/MacOS/caliper" ] || die "Caliper.app is missing executable Contents/MacOS/caliper"
}

run_features() {
  _raw_features="$(printf '%s' "$FEATURES" | tr ',' ' ')"
  set --
  for _feat in $_raw_features; do
    if [ -n "$_feat" ]; then
      set -- "$@" "$_feat"
    fi
  done
  if [ "$#" -gt 0 ]; then
    log "installing optional features: $*"
    CALIPER_DATA_DIR="$RUNTIME_DIR" "$CLI_LINK" setup "$@"
  fi
}

do_uninstall() {
  if [ "$DEFAULT_MODE" -eq 1 ] && [ -L "$CLI_LINK" ]; then
    _link_target="$(readlink "$CLI_LINK" 2>/dev/null || true)"
    case "$_link_target" in
      "$HOME/Applications/Caliper.app/Contents/MacOS/caliper")
        rm -rf "$HOME/Applications/Caliper.app"
        ;;
      "/Applications/Caliper.app/Contents/MacOS/caliper")
        rm -rf "/Applications/Caliper.app"
        ;;
    esac
  fi

  rm -rf "$APP_BUNDLE"
  rm -f "$CLI_LINK"
  rm -rf "$RUNTIME_DIR"
  if [ "$DEFAULT_MODE" -eq 1 ]; then
    rm -rf "$CACHE_DIR"
  fi

  if [ "$MODIFY_PATH" -eq 1 ]; then
    remove_profile_block
  fi

  if [ "$DEFAULT_MODE" -eq 0 ]; then
    rmdir "$PREFIX/bin" 2>/dev/null || true
    rmdir "$PREFIX/Applications" 2>/dev/null || true
    rmdir "$PREFIX/share" 2>/dev/null || true
    rmdir "$PREFIX" 2>/dev/null || true
  fi

  log "uninstalled Caliper"
}

do_install() {
  stage_app_bundle

  mkdir -p "$APP_DIR"
  STAGED_APP_DEST="$APP_DIR/.Caliper.app.install.$$"
  rm -rf "$STAGED_APP_DEST"
  cp -a "$STAGED_BUNDLE" "$STAGED_APP_DEST"
  rm -rf "$APP_BUNDLE"
  mv "$STAGED_APP_DEST" "$APP_BUNDLE"
  STAGED_APP_DEST=""

  mkdir -p "$BIN_DIR"
  ln -sfn "$CLI_TARGET" "$CLI_LINK"

  mkdir -p "$RUNTIME_DIR/bin" "$RUNTIME_DIR/python"
  ensure_uv

  UV_PYTHON_INSTALL_DIR="$RUNTIME_DIR/python"
  export UV_PYTHON_INSTALL_DIR

  if [ -z "${UV_CACHE_DIR:-}" ]; then
    UV_CACHE_DIR="$RUNTIME_DIR/.uv-cache"
    UV_CACHE_TO_CLEAN="$UV_CACHE_DIR"
  fi
  export UV_CACHE_DIR

  if [ -z "${UV_MANAGED_PYTHON:-}" ] && [ -z "${UV_NO_MANAGED_PYTHON:-}" ] && [ "${UV_PYTHON_DOWNLOADS:-}" != "never" ]; then
    UV_MANAGED_PYTHON=1
    export UV_MANAGED_PYTHON
  fi

  if [ ! -x "$RUNTIME_DIR/venv/bin/python" ]; then
    log "creating private Python 3.12 environment in $RUNTIME_DIR/venv"
    "$UV_EXE" venv --python 3.12 "$RUNTIME_DIR/venv"
  fi

  _py_res_dir="$APP_BUNDLE/Contents/Resources/python"
  _req_lock="$_py_res_dir/requirements.lock"
  _wheel_path=""
  for _candidate in "$_py_res_dir"/caliper-*.whl; do
    if [ -f "$_candidate" ]; then
      _wheel_path="$_candidate"
      break
    fi
  done

  if [ -f "$_req_lock" ] && [ "${CALIPER_INSTALL_SKIP_LOCK:-0}" != "1" ]; then
    log "installing locked runtime dependencies"
    "$UV_EXE" pip install --python "$RUNTIME_DIR/venv/bin/python" --require-hashes -r "$_req_lock"
  fi

  if [ -n "$_wheel_path" ]; then
    log "installing caliper wheel into private environment"
    if [ "${CALIPER_INSTALL_SKIP_LOCK:-0}" = "1" ] && [ -n "${UV_FIND_LINKS:-}" ]; then
      "$UV_EXE" pip install --python "$RUNTIME_DIR/venv/bin/python" --reinstall-package caliper --find-links "$UV_FIND_LINKS" "$_wheel_path"
    else
      "$UV_EXE" pip install --python "$RUNTIME_DIR/venv/bin/python" --reinstall-package caliper --no-deps "$_wheel_path"
    fi
  fi

  if [ "$MODIFY_PATH" -eq 1 ]; then
    update_profile_block
  fi

  if [ -n "$FEATURES" ]; then
    run_features
  fi

  if [ -n "$UV_CACHE_TO_CLEAN" ] && [ -d "$UV_CACHE_TO_CLEAN" ]; then
    rm -rf "$UV_CACHE_TO_CLEAN"
    UV_CACHE_TO_CLEAN=""
  fi

  log "installed Caliper.app to $APP_BUNDLE"
  log "installed CLI symlink at $CLI_LINK"
  log "configured private runtime at $RUNTIME_DIR"
}

main() {
  parse_args "$@"

  if [ "$SHOW_HELP" -eq 1 ]; then
    usage
    exit 0
  fi

  OS_NAME="$(uname -s)"
  ARCH_NAME="$(uname -m)"
  if [ "$OS_NAME" != "Darwin" ] || [ "$ARCH_NAME" != "arm64" ]; then
    die "unsupported platform (${OS_NAME} ${ARCH_NAME}); Apple Silicon macOS (Darwin arm64) is supported and Windows support is planned"
  fi

  [ -n "${HOME:-}" ] || die "HOME environment variable is not set"

  if [ -n "$PREFIX" ]; then
    case "$PREFIX" in
      /*) ;;
      *) PREFIX="$(pwd)/$PREFIX" ;;
    esac
    while [ "$PREFIX" != "/" ] && [ "${PREFIX%/}" != "$PREFIX" ]; do
      PREFIX="${PREFIX%/}"
    done
    APP_DIR="$PREFIX/Applications"
    APP_BUNDLE="$APP_DIR/Caliper.app"
    BIN_DIR="$PREFIX/bin"
    CLI_LINK="$BIN_DIR/caliper"
    CLI_TARGET="../Applications/Caliper.app/Contents/MacOS/caliper"
    RUNTIME_DIR="${CALIPER_DATA_DIR:-$PREFIX/share/caliper}"
    CACHE_DIR=""
    DEFAULT_MODE=0
  else
    if [ -w /Applications ]; then
      APP_DIR="/Applications"
    else
      APP_DIR="$HOME/Applications"
    fi
    APP_BUNDLE="$APP_DIR/Caliper.app"
    BIN_DIR="$HOME/.local/bin"
    CLI_LINK="$BIN_DIR/caliper"
    CLI_TARGET="$APP_BUNDLE/Contents/MacOS/caliper"
    RUNTIME_DIR="${CALIPER_DATA_DIR:-$HOME/Library/Application Support/Caliper}"
    CACHE_DIR="$HOME/Library/Caches/Caliper"
    DEFAULT_MODE=1
  fi

  _tmp_base="${TMPDIR:-/tmp}"
  _tmp_base="${_tmp_base%/}"
  TMP_DIR="$(mktemp -d "${_tmp_base}/caliper-install.XXXXXX")"

  if [ "$UNINSTALL" -eq 1 ]; then
    do_uninstall
  else
    do_install
  fi
}

main "$@"
