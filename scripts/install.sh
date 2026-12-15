#!/bin/sh
# Caliper installer for Apple Silicon macOS and the Linux aarch64 producer.
# Usage:
#   curl -fsSL https://github.com/sternbild-org/caliper/releases/latest/download/install.sh | sh
#   sh install.sh [options]
#   sh scripts/install.sh --linux-producer --prefix <dir> [--demos mnist]
set -eu

RELEASE_BASE_URL="${CALIPER_RELEASE_BASE_URL:-https://github.com/sternbild-org/caliper/releases/latest/download}"
ARCHIVE_NAME="Caliper-macos-arm64.tar.gz"
CHECKSUMS_NAME="SHA256SUMS"
UV_VERSION="0.13.1"
UV_SHA256="cfe454573412ff7380d15fc7dae5997ab53ffce72fce0a78e91ddbc84001acd2"
UV_URL="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-apple-darwin.tar.gz"
PROFILE_BEGIN="# >>> caliper initialize >>>"
PROFILE_END="# <<< caliper initialize <<<"

FROM_PATH=""
PREFIX=""
APP_DIR_ARG=""
FEATURES=""
DEMOS=""
ACCEPT_LICENSE=0
NO_MODELS=0
MODIFY_PATH=1
CLI_ONLY=0
RUNTIME_ONLY=0
UNINSTALL=0
PURGE=0
SHOW_HELP=0
SCRIPT_ORIGIN="$0"
SELF_APP_BUNDLE=""

TMP_DIR=""
STAGED_APP_DEST=""
UV_CACHE_TO_CLEAN=""

usage() {
  cat <<'EOF'
Install or uninstall Caliper on Apple Silicon macOS, or install the
Caliper Py CUDA producer on Linux aarch64 from a prepared source checkout.

Usage:
  install.sh [options]
  sh scripts/install.sh --linux-producer --prefix <dir> [--demos mnist]

On Linux, add --demos mnist to start CUDA MNIST after installation.

Options:
  --from <path>        Install from a local release directory, .tar.gz archive,
                       or Caliper.app bundle directory.
  --prefix <dir>       Install into an isolated prefix (<dir>/Applications,
                       <dir>/bin, and <dir>/share/caliper).
  --app-dir <dir>      Override the Applications directory in default mode
                       (cannot be combined with --prefix).
  --cli-only           Install only the caliper CLI symlink and update
                       $HOME/.zprofile (unless --no-modify-path is set).
  --runtime-only       Configure only the private Python 3.12 runtime from
                       an installed or specified Caliper.app bundle.
  --features <list>    Comma- or space-separated optional features to install
                       after base setup (for example: torch,interp).
  --demos <list>       Comma- or space-separated demos to install after base
                       setup (for example: mnist,circuit-trace).
  --accept-license     Accept external demo and model licenses without
                       prompting (used with --demos).
  --no-models          Skip model downloads when installing external demos
                       (used with --demos).
  --no-modify-path     Do not update $HOME/.zprofile.
  --uninstall          Remove Caliper, its private runtime, caches, and profile
                       block while keeping user data in the app-data folder.
  --purge              With --uninstall, also remove the Caliper app-data folder
                       and all user data inside it.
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

normalize_path() {
  _np="$1"
  [ -n "$_np" ] || { printf ''; return 0; }
  case "$_np" in
    /*) ;;
    *) _np="$(pwd)/$_np" ;;
  esac
  while [ "$_np" != "/" ] && [ "${_np%/}" != "$_np" ]; do
    _np="${_np%/}"
  done
  if [ -d "$_np" ]; then
    _canon="$(cd "$_np" 2>/dev/null && pwd -P || true)"
    if [ -n "$_canon" ]; then
      _np="$_canon"
    fi
  fi
  printf '%s' "$_np"
}

detect_self_app_bundle() {
  SELF_APP_BUNDLE=""
  [ -n "$SCRIPT_ORIGIN" ] || return 0
  [ -f "$SCRIPT_ORIGIN" ] || return 0
  [ "$(basename "$SCRIPT_ORIGIN")" = "install.sh" ] || return 0
  _so_dir="$(normalize_path "$(dirname "$SCRIPT_ORIGIN")")"
  [ "$(basename "$_so_dir")" = "Resources" ] || return 0
  _so_contents="$(dirname "$_so_dir")"
  [ "$(basename "$_so_contents")" = "Contents" ] || return 0
  _so_bundle="$(dirname "$_so_contents")"
  case "$_so_bundle" in
    *.app)
      if [ -f "$_so_bundle/Contents/Info.plist" ]; then
        SELF_APP_BUNDLE="$(normalize_path "$_so_bundle")"
      fi
      ;;
  esac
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
      --app-dir)
        [ "$#" -ge 2 ] || die "--app-dir requires a directory argument"
        APP_DIR_ARG="$2"
        shift 2
        ;;
      --app-dir=*)
        APP_DIR_ARG="${1#--app-dir=}"
        [ -n "$APP_DIR_ARG" ] || die "--app-dir requires a non-empty directory"
        shift
        ;;
      --cli-only)
        CLI_ONLY=1
        shift
        ;;
      --runtime-only)
        RUNTIME_ONLY=1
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
      --demos)
        [ "$#" -ge 2 ] || die "--demos requires a demo list"
        [ -n "$2" ] || die "--demos requires a non-empty demo list"
        if [ -n "$DEMOS" ]; then
          DEMOS="${DEMOS} $2"
        else
          DEMOS="$2"
        fi
        shift 2
        ;;
      --demos=*)
        _dval="${1#--demos=}"
        [ -n "$_dval" ] || die "--demos requires a non-empty demo list"
        if [ -n "$DEMOS" ]; then
          DEMOS="${DEMOS} ${_dval}"
        else
          DEMOS="$_dval"
        fi
        shift
        ;;
      --accept-license)
        ACCEPT_LICENSE=1
        shift
        ;;
      --no-models)
        NO_MODELS=1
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
      --purge)
        PURGE=1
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

  if [ "$PURGE" -eq 1 ] && [ "$UNINSTALL" -eq 0 ]; then
    die "--purge requires --uninstall"
  fi
  if [ "$CLI_ONLY" -eq 1 ] && [ "$RUNTIME_ONLY" -eq 1 ]; then
    die "--cli-only and --runtime-only cannot be used together"
  fi
  if [ -n "$DEMOS" ]; then
    _check_demos="$(printf '%s' "$DEMOS" | tr ',' ' ')"
    _has_demo=0
    set -f
    for _d in $_check_demos; do
      if [ -n "$_d" ]; then
        case "$_d" in
          -*)
            set +f
            die "invalid demo identifier '$_d'"
            ;;
        esac
        _has_demo=1
      fi
    done
    set +f
    [ "$_has_demo" -eq 1 ] || die "--demos requires a non-empty demo list"
  fi
  if [ "$CLI_ONLY" -eq 1 ]; then
    if [ -n "$DEMOS" ]; then
      die "--cli-only cannot be combined with --demos"
    fi
    if [ "$ACCEPT_LICENSE" -eq 1 ]; then
      die "--cli-only cannot be combined with --accept-license"
    fi
    if [ "$NO_MODELS" -eq 1 ]; then
      die "--cli-only cannot be combined with --no-models"
    fi
  fi
  if [ "$UNINSTALL" -eq 1 ]; then
    if [ "$CLI_ONLY" -eq 1 ]; then
      die "--uninstall cannot be combined with --cli-only"
    fi
    if [ "$RUNTIME_ONLY" -eq 1 ]; then
      die "--uninstall cannot be combined with --runtime-only"
    fi
    if [ -n "$FROM_PATH" ]; then
      die "--uninstall cannot be combined with --from"
    fi
    if [ -n "$FEATURES" ]; then
      die "--uninstall cannot be combined with --features"
    fi
    if [ -n "$DEMOS" ]; then
      die "--uninstall cannot be combined with --demos"
    fi
    if [ "$ACCEPT_LICENSE" -eq 1 ]; then
      die "--uninstall cannot be combined with --accept-license"
    fi
    if [ "$NO_MODELS" -eq 1 ]; then
      die "--uninstall cannot be combined with --no-models"
    fi
  fi
  if [ -n "$PREFIX" ] && [ -n "$APP_DIR_ARG" ]; then
    die "--prefix and --app-dir cannot be combined"
  fi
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
  _caliper_exe="$1"
  _raw_features="$(printf '%s' "$FEATURES" | tr ',' ' ')"
  set --
  for _feat in $_raw_features; do
    if [ -n "$_feat" ]; then
      set -- "$@" "$_feat"
    fi
  done
  if [ "$#" -gt 0 ]; then
    [ -x "$_caliper_exe" ] || die "cannot install features: caliper executable not found at $_caliper_exe"
    log "installing optional features: $*"
    CALIPER_DATA_DIR="$RUNTIME_DIR" "$_caliper_exe" setup "$@"
  fi
}

run_demos() {
  _caliper_exe="$1"
  _raw_demos="$(printf '%s' "$DEMOS" | tr ',' ' ')"
  _demo_count=0
  set -f
  for _demo in $_raw_demos; do
    if [ -n "$_demo" ]; then
      _demo_count=$((_demo_count + 1))
    fi
  done
  set +f
  if [ "$_demo_count" -eq 0 ]; then
    return 0
  fi
  [ -x "$_caliper_exe" ] || die "cannot install demos: caliper executable not found at $_caliper_exe"

  set -f
  for _demo in $_raw_demos; do
    [ -n "$_demo" ] || continue
    case "$_demo" in
      mnist|ai.caliperapp.mnist)
        set +f
        log "installing built-in demo $_demo (examples Python feature)"
        CALIPER_DATA_DIR="$RUNTIME_DIR" "$_caliper_exe" setup examples
        set -f
        ;;
      *)
        set -- demo install "$_demo"
        if [ "$ACCEPT_LICENSE" -eq 1 ]; then
          set -- "$@" --accept-license
        fi
        if [ "$NO_MODELS" -eq 1 ]; then
          set -- "$@" --no-models
        fi
        set +f
        log "installing demo: $_demo"
        CALIPER_DATA_DIR="$RUNTIME_DIR" "$_caliper_exe" "$@"
        set -f
        ;;
    esac
  done
  set +f
}

clean_managed_runtime_dir() {
  _rt_dir="$1"
  if [ ! -d "$_rt_dir" ]; then
    return 0
  fi
  if ! is_identifiable_caliper_dir "$_rt_dir"; then
    return 0
  fi
  rm -f "$_rt_dir/bin/uv" "$_rt_dir/bin/uvx"
  rmdir "$_rt_dir/bin" 2>/dev/null || true
  rm -rf "$_rt_dir/python"
  rm -rf "$_rt_dir/venv"
  rm -rf "$_rt_dir/wheels"
  rm -rf "$_rt_dir/.uv-cache"
  rmdir "$_rt_dir" 2>/dev/null || true
}

prune_empty_os_parents() {
  rmdir "$HOME/Library/Application Support" 2>/dev/null || true
  rmdir "$HOME/Library/Caches" 2>/dev/null || true
  rmdir "$HOME/Library" 2>/dev/null || true
  rmdir "$HOME/.local/bin" 2>/dev/null || true
  rmdir "$HOME/.local" 2>/dev/null || true
}

list_kept_entries() {
  _keep_dir="$1"
  _items=""
  for _entry in "$_keep_dir"/* "$_keep_dir"/.[!.]* "$_keep_dir"/..?*; do
    [ -e "$_entry" ] || [ -L "$_entry" ] || continue
    _base="$(basename "$_entry")"
    if [ -d "$_entry" ] && [ ! -L "$_entry" ]; then
      _label="${_base}/"
    else
      _label="$_base"
    fi
    if [ -n "$_items" ]; then
      _items="${_items}, ${_label}"
    else
      _items="$_label"
    fi
  done
  printf '%s' "$_items"
}

format_purge_command() {
  _extra=""
  if [ -n "$PREFIX" ]; then
    case "$PREFIX" in
      *[[:space:]]*) _extra=" --prefix \"$PREFIX\"" ;;
      *) _extra=" --prefix $PREFIX" ;;
    esac
  fi
  if [ -n "$APP_DIR_ARG" ]; then
    case "$APP_DIR_ARG" in
      *[[:space:]]*) _extra="${_extra} --app-dir \"$APP_DIR_ARG\"" ;;
      *) _extra="${_extra} --app-dir $APP_DIR_ARG" ;;
    esac
  fi
  if [ "$MODIFY_PATH" -eq 0 ]; then
    _extra="${_extra} --no-modify-path"
  fi
  if [ -n "$SCRIPT_ORIGIN" ] && [ -f "$SCRIPT_ORIGIN" ]; then
    case "$SCRIPT_ORIGIN" in
      *[[:space:]]*) printf 'sh "%s" --uninstall --purge%s' "$SCRIPT_ORIGIN" "$_extra" ;;
      *) printf 'sh %s --uninstall --purge%s' "$SCRIPT_ORIGIN" "$_extra" ;;
    esac
  else
    printf 'curl -fsSL %s/install.sh | sh -s -- --uninstall --purge%s' "$RELEASE_BASE_URL" "$_extra"
  fi
}

is_identifiable_caliper_dir() {
  _cand_raw="$1"
  [ -n "$_cand_raw" ] || return 1
  _cand="$(normalize_path "$_cand_raw")"
  _home_norm="$(normalize_path "$HOME")"
  _prefix_norm=""
  if [ -n "$PREFIX" ]; then
    _prefix_norm="$(normalize_path "$PREFIX")"
  fi

  case "$_cand" in
    ""|"/"|"/Users"|"/Applications"|"/System"|"/Library"|"/usr"|"/usr/local"|"/bin"|"/sbin"|"/etc"|"/var"|"/tmp"|"/private"|"/private/tmp"|"/opt")
      return 1
      ;;
  esac

  if [ "$_cand" = "$_home_norm" ] ||
     [ "$_cand" = "$_home_norm/Library" ] ||
     [ "$_cand" = "$_home_norm/Library/Application Support" ] ||
     [ "$_cand" = "$_home_norm/Library/Caches" ] ||
     [ "$_cand" = "$_home_norm/Applications" ] ||
     [ "$_cand" = "$_home_norm/.local" ] ||
     [ "$_cand" = "$_home_norm/.local/bin" ]; then
    return 1
  fi

  if [ -n "$_prefix_norm" ] && {
       [ "$_cand" = "$_prefix_norm" ] ||
       [ "$_cand" = "$_prefix_norm/Applications" ] ||
       [ "$_cand" = "$_prefix_norm/bin" ] ||
       [ "$_cand" = "$_prefix_norm/share" ];
     }; then
    return 1
  fi

  if [ -n "$APP_DIR_ARG" ] && [ "$_cand" = "$(normalize_path "$APP_DIR_ARG")" ]; then
    return 1
  fi

  _std_app_data="$(normalize_path "$HOME/Library/Application Support/Caliper")"
  _std_cache="$(normalize_path "$HOME/Library/Caches/Caliper")"
  if [ "$_cand" = "$_std_app_data" ] || [ "$_cand" = "$_std_cache" ]; then
    return 0
  fi

  if [ -n "$_prefix_norm" ] && [ "$_cand" = "$_prefix_norm/share/caliper" ]; then
    return 0
  fi

  _cand_base="$(basename "$_cand")"
  case "$_cand_base" in
    Caliper|caliper)
      return 0
      ;;
  esac

  for _marker in \
    "metrics.duckdb" \
    "data.duckdb" \
    "artifacts.duckdb" \
    "widget-agent.json" \
    "first-launch.json" \
    "side-chat.json" \
    "agent-permissions.json" \
    "model-capabilities.json" \
    "hub.json" \
    "api.json" \
    "venv/pyvenv.cfg" \
    "workspace/workspace.duckdb" \
    "workspace/journal/commands.jsonl"
  do
    if [ -e "$_cand/$_marker" ]; then
      return 0
    fi
  done

  if [ -d "$_cand/workspace" ]; then
    for _bp in "$_cand/workspace"/*.blueprint.toml "$_cand/workspace"/*/*.blueprint.toml; do
      if [ -f "$_bp" ]; then
        return 0
      fi
    done
  fi

  if [ -d "$_cand/demos" ]; then
    for _demo_receipt in "$_cand/demos"/*/demo.json; do
      if [ -f "$_demo_receipt" ]; then
        return 0
      fi
    done
  fi

  return 1
}

purge_caliper_dir() {
  _pdir="$1"
  if [ ! -d "$_pdir" ]; then
    return 0
  fi
  if ! is_identifiable_caliper_dir "$_pdir"; then
    die "refusing to purge directory that cannot be identified as Caliper's: $_pdir"
  fi
  rm -rf "$_pdir"
  log "removed Caliper data folder $_pdir"
}

report_kept_dir() {
  _kdir="$1"
  if [ ! -d "$_kdir" ]; then
    return 0
  fi
  _kept_list="$(list_kept_entries "$_kdir")"
  if [ -z "$_kept_list" ]; then
    rmdir "$_kdir" 2>/dev/null || true
    return 0
  fi
  _purge_cmd="$(format_purge_command)"
  log "kept user data in $_kdir: $_kept_list"
  log "to remove kept user data, run: $_purge_cmd"
}

do_uninstall() {
  if [ "$PURGE" -eq 1 ]; then
    if [ -d "$APP_DATA_DIR" ] && ! is_identifiable_caliper_dir "$APP_DATA_DIR"; then
      die "refusing to purge directory that cannot be identified as Caliper's: $APP_DATA_DIR"
    fi
    if [ "$RUNTIME_DIR" != "$APP_DATA_DIR" ] && [ -d "$RUNTIME_DIR" ] && ! is_identifiable_caliper_dir "$RUNTIME_DIR"; then
      die "refusing to purge directory that cannot be identified as Caliper's: $RUNTIME_DIR"
    fi
  fi

  if [ "$DEFAULT_MODE" -eq 1 ] && [ -L "$CLI_LINK" ]; then
    _link_target="$(readlink "$CLI_LINK" 2>/dev/null || true)"
    case "$_link_target" in
      *.app/Contents/MacOS/caliper)
        _linked_bundle="${_link_target%/Contents/MacOS/caliper}"
        case "$_linked_bundle" in
          /*) ;;
          *) _linked_bundle="$(dirname "$CLI_LINK")/$_linked_bundle" ;;
        esac
        _linked_bundle="$(normalize_path "$_linked_bundle")"
        _home_apps_bundle="$(normalize_path "$HOME")/Applications/Caliper.app"
        _remove_linked=0
        if [ "$_linked_bundle" = "/Applications/Caliper.app" ] ||
           [ "$_linked_bundle" = "$_home_apps_bundle" ] ||
           [ "$_linked_bundle" = "$APP_BUNDLE" ]; then
          _remove_linked=1
        elif [ -f "$_linked_bundle/Contents/Info.plist" ] &&
             grep -Fq "ai.caliperapp.caliper" "$_linked_bundle/Contents/Info.plist" 2>/dev/null; then
          _remove_linked=1
        fi
        case "$_linked_bundle" in
          /Volumes/*|/private/Volumes/*)
            _remove_linked=0
            ;;
        esac
        if [ "$_remove_linked" -eq 1 ]; then
          rm -rf "$_linked_bundle"
        fi
        ;;
    esac
  fi

  case "$APP_BUNDLE" in
    /Volumes/*|/private/Volumes/*)
      log "skipping removal of mounted volume bundle $APP_BUNDLE"
      ;;
    *)
      rm -rf "$APP_BUNDLE"
      ;;
  esac
  rm -f "$CLI_LINK"

  clean_managed_runtime_dir "$RUNTIME_DIR"
  if [ "$APP_DATA_DIR" != "$RUNTIME_DIR" ]; then
    clean_managed_runtime_dir "$APP_DATA_DIR"
  fi

  if [ -n "$CACHE_DIR" ] && [ -d "$CACHE_DIR" ]; then
    if is_identifiable_caliper_dir "$CACHE_DIR"; then
      rm -rf "$CACHE_DIR"
    fi
  fi

  if [ "$MODIFY_PATH" -eq 1 ]; then
    remove_profile_block
  fi

  if [ "$PURGE" -eq 1 ]; then
    purge_caliper_dir "$APP_DATA_DIR"
    if [ "$RUNTIME_DIR" != "$APP_DATA_DIR" ]; then
      purge_caliper_dir "$RUNTIME_DIR"
    fi
  else
    report_kept_dir "$APP_DATA_DIR"
    if [ "$RUNTIME_DIR" != "$APP_DATA_DIR" ]; then
      report_kept_dir "$RUNTIME_DIR"
    fi
  fi

  if [ "$DEFAULT_MODE" -eq 0 ]; then
    rmdir "$PREFIX/bin" 2>/dev/null || true
    rmdir "$PREFIX/Applications" 2>/dev/null || true
    rmdir "$PREFIX/share" 2>/dev/null || true
    rmdir "$PREFIX" 2>/dev/null || true
  fi
  prune_empty_os_parents

  log "uninstalled Caliper"
}

setup_private_runtime() {
  _src_bundle="$1"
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

  _py_res_dir="$_src_bundle/Contents/Resources/python"
  _req_lock="$_py_res_dir/requirements.lock"
  _wheel_path=""
  for _candidate in "$_py_res_dir"/caliper-*.whl; do
    if [ -f "$_candidate" ]; then
      _wheel_path="$_candidate"
      break
    fi
  done

  if [ -n "$_wheel_path" ]; then
    mkdir -p "$RUNTIME_DIR/wheels"
    rm -f "$RUNTIME_DIR/wheels"/caliper-*.whl
    cp "$_wheel_path" "$RUNTIME_DIR/wheels/"
  fi

  if [ -f "$_req_lock" ] && [ "${CALIPER_INSTALL_SKIP_LOCK:-0}" != "1" ]; then
    log "installing locked runtime dependencies"
    "$UV_EXE" pip install --python "$RUNTIME_DIR/venv/bin/python" --compile-bytecode --require-hashes -r "$_req_lock"
  fi

  if [ -n "$_wheel_path" ]; then
    log "installing caliper wheel into private environment"
    if [ "${CALIPER_INSTALL_SKIP_LOCK:-0}" = "1" ] && [ -n "${UV_FIND_LINKS:-}" ]; then
      "$UV_EXE" pip install --python "$RUNTIME_DIR/venv/bin/python" --compile-bytecode --reinstall-package caliper --find-links "$UV_FIND_LINKS" "$_wheel_path"
    else
      "$UV_EXE" pip install --python "$RUNTIME_DIR/venv/bin/python" --compile-bytecode --reinstall-package caliper --no-deps "$_wheel_path"
    fi
  fi
}

do_cli_only() {
  _cli_bundle="$APP_BUNDLE"
  _cli_target="$CLI_TARGET"
  if [ "$DEFAULT_MODE" -eq 1 ] && [ -n "$FROM_PATH" ]; then
    if [ -d "$FROM_PATH" ] && [ -x "$FROM_PATH/Contents/MacOS/caliper" ]; then
      _cli_bundle="$(normalize_path "$FROM_PATH")"
      _cli_target="$_cli_bundle/Contents/MacOS/caliper"
    else
      die "--cli-only requires --from to point to a Caliper.app bundle: $FROM_PATH"
    fi
  fi

  [ -x "$_cli_bundle/Contents/MacOS/caliper" ] || die "Caliper.app is missing executable Contents/MacOS/caliper: $_cli_bundle"

  mkdir -p "$BIN_DIR"
  ln -sfn "$_cli_target" "$CLI_LINK"

  if [ "$MODIFY_PATH" -eq 1 ]; then
    update_profile_block
  fi

  log "installed CLI symlink at $CLI_LINK"
}

do_runtime_only() {
  if [ -n "$FROM_PATH" ]; then
    if [ -d "$FROM_PATH" ] && [ -f "$FROM_PATH/Contents/Info.plist" ]; then
      _rt_src_bundle="$(normalize_path "$FROM_PATH")"
    else
      die "--runtime-only requires --from to point to a Caliper.app bundle: $FROM_PATH"
    fi
  elif [ -n "$SELF_APP_BUNDLE" ]; then
    _rt_src_bundle="$SELF_APP_BUNDLE"
  else
    _rt_src_bundle="$APP_BUNDLE"
  fi

  [ -d "$_rt_src_bundle" ] || die "Caliper.app bundle not found: $_rt_src_bundle"
  [ -f "$_rt_src_bundle/Contents/Info.plist" ] || die "Caliper.app is missing Contents/Info.plist: $_rt_src_bundle"

  setup_private_runtime "$_rt_src_bundle"

  if [ -n "$FEATURES" ]; then
    run_features "$_rt_src_bundle/Contents/MacOS/caliper"
  fi

  if [ -n "$DEMOS" ]; then
    run_demos "$_rt_src_bundle/Contents/MacOS/caliper"
  fi

  if [ -n "$UV_CACHE_TO_CLEAN" ] && [ -d "$UV_CACHE_TO_CLEAN" ]; then
    rm -rf "$UV_CACHE_TO_CLEAN"
    UV_CACHE_TO_CLEAN=""
  fi

  log "configured private runtime at $RUNTIME_DIR"
}

install_linux_producer() {
  if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "aarch64" ]; then
    die "--linux-producer requires Linux aarch64"
  fi
  if [ "$#" -eq 4 ] && [ "$3" = "--demos" ] && [ "$4" = "mnist" ]; then
    DEMOS=mnist
    set -- "$1" "$2"
  fi
  if [ "$#" -ne 2 ] || [ "$1" != "--prefix" ] || [ -z "$2" ]; then
    die "usage: sh scripts/install.sh --linux-producer --prefix <dir> [--demos mnist]"
  fi

  _lp_checkout="$(normalize_path "$(dirname "$SCRIPT_ORIGIN")/..")"
  if [ ! -f "$SCRIPT_ORIGIN" ] || [ ! -f "$_lp_checkout/pyproject.toml" ] ||
     [ ! -f "$_lp_checkout/third_party/glfw/CMakeLists.txt" ]; then
    die "--linux-producer requires scripts/install.sh from a checkout with initialized submodules"
  fi
  UV_EXE="${UV_BIN:-$(command -v uv || true)}"
  [ -x "$UV_EXE" ] || die "--linux-producer requires uv on PATH or in UV_BIN"

  PREFIX="$(normalize_path "$2")"
  RUNTIME_DIR="$PREFIX/share/caliper"
  _lp_python="$RUNTIME_DIR/venv/bin/python"

  install_linux_wheel
  log "installed CUDA producer. Python interpreter: $_lp_python"
  if [ "$DEMOS" = "mnist" ]; then
    exec "$_lp_python" -I -m caliper.examples.mnist --mode app --device cuda
  fi
}

# Keep the uv environment and temporary files local to the installation.
install_linux_wheel() (
  trap cleanup EXIT
  trap 'exit 1' INT TERM
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/caliper-install.XXXXXX")"
  UV_PYTHON_INSTALL_DIR="$RUNTIME_DIR/python"
  UV_CACHE_DIR="$TMP_DIR/uv-cache"
  export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR

  if [ ! -x "$_lp_python" ]; then
    log "creating private Python 3.12 environment in $RUNTIME_DIR/venv"
    "$UV_EXE" venv --managed-python --python 3.12 "$RUNTIME_DIR/venv"
  fi

  log "building Caliper Py wheel from source"
  "$UV_EXE" build --wheel --python "$_lp_python" --out-dir "$TMP_DIR/wheel" \
    --config-setting="build-dir=$TMP_DIR/build" "$_lp_checkout"
  set -- "$TMP_DIR"/wheel/caliper-*.whl
  if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    die "expected one Caliper Py wheel from the source build"
  fi

  log "installing CUDA MNIST dependencies"
  "$UV_EXE" pip install --python "$_lp_python" --compile-bytecode --link-mode copy \
    --index-url https://download.pytorch.org/whl/cu132 \
    'torch==2.15.0+cu132' 'torchvision==0.29.1+cu132'
  log "installing Caliper Py"
  "$UV_EXE" pip install --python "$_lp_python" --compile-bytecode --link-mode copy \
    --reinstall-package caliper "$1"
)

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

  setup_private_runtime "$APP_BUNDLE"

  if [ "$MODIFY_PATH" -eq 1 ]; then
    update_profile_block
  fi

  if [ -n "$FEATURES" ]; then
    run_features "$CLI_LINK"
  fi

  if [ -n "$DEMOS" ]; then
    run_demos "$CLI_LINK"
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
  if [ "${1:-}" = "--linux-producer" ]; then
    shift
    install_linux_producer "$@"
    return
  fi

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

  detect_self_app_bundle

  APP_DATA_DIR="${CALIPER_DATA_DIR:-$HOME/Library/Application Support/Caliper}"
  CACHE_DIR="$HOME/Library/Caches/Caliper"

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
    DEFAULT_MODE=0
  else
    if [ -n "$APP_DIR_ARG" ]; then
      APP_DIR="$(normalize_path "$APP_DIR_ARG")"
      APP_BUNDLE="$APP_DIR/Caliper.app"
    elif [ -n "$SELF_APP_BUNDLE" ] && { [ "$CLI_ONLY" -eq 1 ] || [ "$RUNTIME_ONLY" -eq 1 ] || [ "$UNINSTALL" -eq 1 ]; }; then
      APP_BUNDLE="$SELF_APP_BUNDLE"
      APP_DIR="$(dirname "$SELF_APP_BUNDLE")"
    else
      if [ -w /Applications ]; then
        APP_DIR="/Applications"
      else
        APP_DIR="$HOME/Applications"
      fi
      APP_BUNDLE="$APP_DIR/Caliper.app"
    fi
    BIN_DIR="$HOME/.local/bin"
    CLI_LINK="$BIN_DIR/caliper"
    CLI_TARGET="$APP_BUNDLE/Contents/MacOS/caliper"
    RUNTIME_DIR="$APP_DATA_DIR"
    DEFAULT_MODE=1
  fi

  _tmp_base="${TMPDIR:-/tmp}"
  _tmp_base="${_tmp_base%/}"
  TMP_DIR="$(mktemp -d "${_tmp_base}/caliper-install.XXXXXX")"

  if [ "$UNINSTALL" -eq 1 ]; then
    do_uninstall
  elif [ "$CLI_ONLY" -eq 1 ]; then
    do_cli_only
  elif [ "$RUNTIME_ONLY" -eq 1 ]; then
    do_runtime_only
  else
    do_install
  fi
}

main "$@"
