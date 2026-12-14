#!/bin/zsh
# Sanitizer suites: build a worktree with AddressSanitizer and UndefinedBehaviorSanitizer (asan)
# or ThreadSanitizer (tsan) in its own build folder, then run the native suites (CPU and Metal)
# that CI runs, without the Python-driven acceptance suites and without caliper_cpp_install, whose
# relocatability check rejects any dylib linked to the sanitizer runtime. Each sanitizer report goes to a file
# under <build>/sanitizer-reports-<step>. The summary at the end lists them, and
# tools/sanitize-summary.py groups them by their first Caliper frame. A report in Caliper code is
# a blocking fault, like a review finding.
#
# usage: sanitize.sh <worktree> asan|tsan build|test|test-cpu|test-gpu|test-gpu-blueprint|test-gpu-other|test-stress [configure arguments]
# test-gpu runs the suites with a GPU label (gfx, export, embed, torch, live, blueprint_runtime,
# the match suites and the shot and wgsl suites). test-cpu runs the others, and test runs both.
# test-gpu-blueprint and test-gpu-other are the two parts of test-gpu for the CI shards: the suites
# with the blueprint_runtime label, and the other GPU suites.
# test-stress repeats the suites of the threaded modules (STRESS_LABELS) for the nightly lane. A sanitizer
# reports a race only in a run that takes the bad order of the threads, thus each pass is one more chance to
# take it. CALIPER_STRESS_SECONDS gives the time for the passes.
# The configure arguments after the step go to the first configure of the build folder. They hold
# what belongs to the machine: the compiler launcher (-DCMAKE_<LANG>_COMPILER_LAUNCHER=ccache or
# sccache), a LibTorch folder (-DTorch_DIR=...) and the test Python (-DCALIPER_ACCEPTANCE_PYTHON=...).
# cmake and ninja must be on PATH. Each test step also writes <build>/sanitize-junit-<step>.xml.
set -u
if [ $# -lt 3 ]; then
  echo "usage: sanitize.sh <worktree> asan|tsan build|test|test-cpu|test-gpu|test-gpu-blueprint|test-gpu-other|test-stress [configure arguments]" >&2
  exit 2
fi
W=$1
KIND=$2
STEP=$3
shift 3
case $STEP in
  build|test|test-cpu|test-gpu|test-gpu-blueprint|test-gpu-other|test-stress) ;;
  *) echo "step must be build, test, test-cpu, test-gpu, test-gpu-blueprint, test-gpu-other, or test-stress" >&2; exit 2 ;;
esac
case $KIND in
  asan) SAN="-fsanitize=address,undefined -fno-sanitize=vptr -fno-omit-frame-pointer -gline-tables-only" ;;
  tsan) SAN="-fsanitize=thread -fno-omit-frame-pointer -gline-tables-only" ;;
  *) echo "kind must be asan or tsan" >&2; exit 2 ;;
esac
cd $W || exit 2
W=$PWD
# Cap build and CTest workers to the machine's CPU count (3 on hosted macos-15, as in
# .github/workflows/build.yml) and at most 6 locally (docs/development/testing.md).
NCPU=$(sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
JOBS=$(( NCPU < 6 ? NCPU : 6 ))
B=cmake-build-$KIND
mkdir -p $B
echo "HEAD $(git rev-parse --short HEAD) $KIND $STEP"
if [ $STEP = build ]; then
  if [ ! -f $B/CMakeCache.txt ]; then
    # CMakeLists.txt defines CALIPER_TEST_TIMEOUT_SCALE as a STRING cache entry with 4 for sanitizer builds.
    cmake --preset release -B $B \
      "-DCMAKE_C_FLAGS=$SAN" "-DCMAKE_CXX_FLAGS=$SAN" "-DCMAKE_OBJC_FLAGS=$SAN" "-DCMAKE_OBJCXX_FLAGS=$SAN" \
      "-DCMAKE_EXE_LINKER_FLAGS=$SAN" "-DCMAKE_SHARED_LINKER_FLAGS=$SAN" "-DCMAKE_MODULE_LINKER_FLAGS=$SAN" \
      -DCALIPER_TEST_TIMEOUT_SCALE:STRING=4 \
      "$@" \
      > $B/sanitize-configure.log 2>&1 || { echo "configure failed"; tail -20 $B/sanitize-configure.log; exit 1; }
  fi
  # An existing build folder gets the sanitizer timeout factor too (CMakeLists.txt names 4 for sanitizer builds).
  grep -q '^CALIPER_TEST_TIMEOUT_SCALE:STRING=4$' $B/CMakeCache.txt || cmake -B $B -DCALIPER_TEST_TIMEOUT_SCALE:STRING=4 > $B/sanitize-reconfigure.log 2>&1 || { echo "reconfigure failed"; tail -20 $B/sanitize-reconfigure.log; exit 1; }
  cmake --build $B --parallel $JOBS > $B/sanitize-build.log 2>&1 || { echo "build failed"; grep -E "error|FAILED" $B/sanitize-build.log | head -20; exit 1; }
  echo "build done"
  exit 0
fi
R=$W/$B/sanitizer-reports-$STEP
rm -rf $R && mkdir -p $R
export ASAN_OPTIONS="halt_on_error=1:detect_leaks=0:log_path=$R/asan:detect_container_overflow=1"
# The UBSan runtime reads UBSAN_OPTIONS after ASAN_OPTIONS or TSAN_OPTIONS, thus its log_path names every report
# file of the process (ASan reports were in ubsan.<pid> files). The files are asan.<pid> or tsan.<pid> by the build.
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=0:log_path=$R/${KIND}"
export TSAN_OPTIONS="halt_on_error=0:second_deadlock_stack=1:log_path=$R/tsan:suppressions=$W/tools/sanitizer-suppressions/tsan.txt"
# The native suites set their own window and test variables. CALIPER_TEST_NO_WINDOW would leak
# into the data guard test, which expects no CALIPER_TEST_* variable from outside.
export CALIPER_HIDDEN=1 CALIPER_AGENT_OFFLINE=1
GPU_LABELS='^(gpu|gfx|export|embed|torch|live|blueprint_runtime|ui_parity|wgsl|shot|surface_match|image_match|depth_match|segmentation_match|boxes_match|mesh_match)$'
# The blueprint_runtime label is one of GPU_LABELS. Its suites run one at a time and take most of the tsan GPU time.
BLUEPRINT_LABEL='^blueprint_runtime$'
# The suites of test-stress. live_session is caliper_live_tests: the network receiver and the shared-memory
# session. live is the hidden app on a live stream (caliper_app_live_tests and caliper_app_live_controls).
# The owner of a module with threads adds its label here.
STRESS_LABELS='^(live|live_session)$'
SKIP_LABELS='^(nightly|manual|acceptance|slow|soak)$'
SKIP_TESTS='^(builder_agent_py|caliper_cpp_install)$'
LOG=$B/sanitize-ctest-$STEP.log
JUNIT=$W/$B/sanitize-junit-$STEP.xml
rm -f $JUNIT
# 1500 s matches CMake CTest's built-in DART_TESTING_TIMEOUT (Modules/CTest.cmake). It applies to a test with
# no TIMEOUT of its own. CMakeLists.txt multiplies each TIMEOUT property by CALIPER_TEST_TIMEOUT_SCALE, and
# that property takes precedence over this default. Passing 0 for both output size limits
# disables CTest's default 1 KiB passed and 300 KiB failed JUnit truncation.
case $STEP in
  test-gpu) ctest --test-dir $B --parallel $JOBS --timeout 1500 --output-on-failure --test-output-size-passed 0 --test-output-size-failed 0 --output-junit $JUNIT -L "$GPU_LABELS" -LE "$SKIP_LABELS" -E "$SKIP_TESTS" > $LOG 2>&1 ;;
  test-cpu) ctest --test-dir $B --parallel $JOBS --timeout 1500 --output-on-failure --test-output-size-passed 0 --test-output-size-failed 0 --output-junit $JUNIT -LE "$SKIP_LABELS|$GPU_LABELS" -E "$SKIP_TESTS" > $LOG 2>&1 ;;
  test-gpu-blueprint) ctest --test-dir $B --parallel $JOBS --timeout 1500 --output-on-failure --test-output-size-passed 0 --test-output-size-failed 0 --output-junit $JUNIT -L "$BLUEPRINT_LABEL" -LE "$SKIP_LABELS" -E "$SKIP_TESTS" > $LOG 2>&1 ;;
  test-gpu-other) ctest --test-dir $B --parallel $JOBS --timeout 1500 --output-on-failure --test-output-size-passed 0 --test-output-size-failed 0 --output-junit $JUNIT -L "$GPU_LABELS" -LE "$SKIP_LABELS|$BLUEPRINT_LABEL" -E "$SKIP_TESTS" > $LOG 2>&1 ;;
  test) ctest --test-dir $B --parallel $JOBS --timeout 1500 --output-on-failure --test-output-size-passed 0 --test-output-size-failed 0 --output-junit $JUNIT -LE "$SKIP_LABELS" -E "$SKIP_TESTS" > $LOG 2>&1 ;;
  test-stress)
    # One pass after the other until a pass fails or a sanitizer report exists. A new pass starts only while
    # two passes of the longest duration so far still fit in CALIPER_STRESS_SECONDS: one pass and one in reserve,
    # thus a last pass of up to twice that duration ends in time. The JUnit file and the exit status are those
    # of the last pass, and the report folder and the log hold every pass.
    if [ -z "${CALIPER_STRESS_SECONDS:-}" ]; then echo "test-stress needs CALIPER_STRESS_SECONDS" >&2; exit 2; fi
    : > $LOG
    stress_start=$SECONDS
    longest=0
    passes=0
    while true; do
      pass_start=$SECONDS
      passes=$(( passes + 1 ))
      echo "== stress pass $passes" >> $LOG
      rm -f $JUNIT
      ctest --test-dir $B --parallel $JOBS --timeout 1500 --output-on-failure --test-output-size-passed 0 --test-output-size-failed 0 --output-junit $JUNIT -L "$STRESS_LABELS" -LE "$SKIP_LABELS" -E "$SKIP_TESTS" >> $LOG 2>&1
      stress_rc=$?
      took=$(( SECONDS - pass_start ))
      if [ $took -gt $longest ]; then longest=$took; fi
      if [ $stress_rc -ne 0 ] || [ -n "$(ls -A $R)" ]; then break; fi
      if [ $(( SECONDS - stress_start + 2 * longest )) -gt $CALIPER_STRESS_SECONDS ]; then break; fi
    done
    echo "stress passes: $passes, longest pass $longest s"
    (exit $stress_rc) ;;
  *) echo "step must be build, test, test-cpu, test-gpu, test-gpu-blueprint, test-gpu-other, or test-stress" >&2; exit 2 ;;
esac
rc=$?
cp $LOG $B/sanitize-ctest.log
grep -E "tests passed|\(Failed\)|\(Timeout\)|\(SEGFAULT\)|\(Subprocess aborted\)" $LOG | tail -25
echo "ctest status $rc"
n=$(ls $R | wc -l | tr -d ' ')
echo "report files: $n"
for f in $R/*(N); do
  echo "== $(basename $f)"
  grep -m1 -E "^SUMMARY:|runtime error:" $f
done | head -80
exit $rc
