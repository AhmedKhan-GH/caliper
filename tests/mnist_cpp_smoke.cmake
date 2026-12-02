# Smoke test for examples/mnist/train.cpp (registered as caliper_mnist_cpp_smoke).
#
# Generates tiny synthetic IDX files in <DATA_DIR>/MNIST/raw so the test requires
# zero internet access or cached MNIST download, then exercises mnist_train with
# CALIPER_TEST_NO_WINDOW=1 in:
#   1. --mode none --steps 3 --print-lr (plus CALIPER_RUN_LINK_FILE atomic write)
#   2. --mode offscreen --steps 3 --png ... (when HAVE_EMBED=ON; handles exit 77 GPU skip)
#   3. --mode window --hidden --steps 3 --linger 0 --png ... (when HAVE_EMBED=ON and APPLE=ON)
cmake_minimum_required(VERSION 3.18)

foreach(var EXE DATA_DIR WORK_DIR)
    if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
        message(FATAL_ERROR "mnist_cpp_smoke.cmake needs -D${var}=...")
    endif()
endforeach()

if(NOT DEFINED PYTHON OR "${PYTHON}" STREQUAL "" OR NOT EXISTS "${PYTHON}")
    message(FATAL_ERROR "mnist_cpp_smoke.cmake requires Python3 (-DPYTHON=...)")
endif()

string(RANDOM LENGTH 10 ALPHABET "0123456789abcdef" run_id)
set(run_dir "${WORK_DIR}/run-${run_id}")
set(raw_dir "${DATA_DIR}/MNIST/raw")
file(MAKE_DIRECTORY "${run_dir}/app-data")
file(MAKE_DIRECTORY "${raw_dir}")

# Generate deterministic synthetic MNIST IDX files with official LibTorch counts
# (60000 train, 10000 test) unless full-sized files already exist in DATA_DIR.
set(_generated_data FALSE)
set(_train_img_size 0)
if(EXISTS "${raw_dir}/train-images-idx3-ubyte")
    file(SIZE "${raw_dir}/train-images-idx3-ubyte" _train_img_size)
endif()
if(NOT _train_img_size EQUAL 47040016
   OR NOT EXISTS "${raw_dir}/train-labels-idx1-ubyte"
   OR NOT EXISTS "${raw_dir}/t10k-images-idx3-ubyte"
   OR NOT EXISTS "${raw_dir}/t10k-labels-idx1-ubyte")
    set(_generated_data TRUE)
endif()
if(_generated_data)
    set(_gen_idx_py "
import os, struct, sys
raw_dir = sys.argv[1]
def make_images(count):
    patterns = []
    for cls in range(10):
        img = bytearray(28 * 28)
        y0 = 4 + (cls % 5) * 4
        x0 = 4 + (cls // 5) * 10
        for y in range(y0, min(28, y0 + 6)):
            for x in range(x0, min(28, x0 + 8)):
                img[y * 28 + x] = 200 + ((x + y + cls) % 55)
        patterns.append(bytes(img))
    block = b''.join(patterns)
    body = block * (count // 10) + b''.join(patterns[:count % 10])
    return struct.pack('>IIII', 2051, count, 28, 28) + body
def make_labels(count):
    block = bytes(range(10))
    body = block * (count // 10) + block[:count % 10]
    return struct.pack('>II', 2049, count) + body
files = {
    'train-images-idx3-ubyte': make_images(60000),
    'train-labels-idx1-ubyte': make_labels(60000),
    't10k-images-idx3-ubyte': make_images(10000),
    't10k-labels-idx1-ubyte': make_labels(10000),
}
for name, blob in files.items():
    with open(os.path.join(raw_dir, name), 'wb') as f:
        f.write(blob)
")
    execute_process(
        COMMAND "${PYTHON}" -c "${_gen_idx_py}" "${raw_dir}"
        RESULT_VARIABLE gen_rc
        OUTPUT_VARIABLE gen_out
        ERROR_VARIABLE gen_err
    )
    if(NOT gen_rc EQUAL 0)
        message(FATAL_ERROR "Failed generating synthetic IDX files (exit ${gen_rc}):\n${gen_out}${gen_err}")
    endif()
endif()

# Helper script to validate PNG header, dimensions, and non-uniform RGB pixels.
set(_check_png_py "
import struct, sys, zlib
path = sys.argv[1]
with open(path, 'rb') as f:
    data = f.read()
assert len(data) > 64, f'PNG too small: {len(data)} bytes'
assert data[:8] == b'\\x89PNG\\r\\n\\x1a\\n', f'invalid PNG signature in {path}'
pos, hdr, idat = 8, None, []
while pos + 12 <= len(data):
    n, tag = struct.unpack('>I4s', data[pos:pos+8])
    payload = data[pos+8:pos+8+n]
    if tag == b'IHDR':
        hdr = struct.unpack('>IIBBBBB', payload)
    elif tag == b'IDAT':
        idat.append(payload)
    pos += 12 + n
assert hdr is not None, 'missing IHDR'
w, h, depth, ctype, _, _, interlace = hdr
assert w > 0 and h > 0 and depth == 8 and ctype in (2, 6) and interlace == 0, f'bad IHDR: {hdr}'
bpp = 3 if ctype == 2 else 4
stride = w * bpp
raw = zlib.decompress(b''.join(idat))
assert len(raw) == h * (stride + 1), f'unexpected raw len {len(raw)} for {w}x{h}'
distinct = set()
for y in range(0, h, max(1, h // 64)):
    base = y * (stride + 1) + 1
    assert raw[base - 1] == 0, f'unexpected PNG scanline filter {raw[base - 1]} at row {y}'
    for x in range(0, w, max(1, w // 64)):
        p = base + x * bpp
        distinct.add((raw[p], raw[p+1], raw[p+2]))
        if len(distinct) >= 4:
            break
    if len(distinct) >= 4:
        break
assert len(distinct) >= 2, f'PNG {path} is uniform (distinct RGB samples: {distinct})'
print(f'PNG OK {path} {w}x{h} distinct>={len(distinct)}')
")

# 1. Headless mode (--mode none --steps 3 --print-lr --no-eval) + CALIPER_RUN_LINK_FILE check.
set(link_file "${run_dir}/run-link.txt")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env
        "CALIPER_DATA_DIR=${run_dir}/app-data"
        "CALIPER_MNIST_DATA_DIR=${DATA_DIR}"
        "CALIPER_RUN_LINK_FILE=${link_file}"
        "CALIPER_TEST_NO_WINDOW=1"
        "${EXE}" --mode none --steps 3 --print-lr --no-eval --device cpu
    RESULT_VARIABLE rc_none
    OUTPUT_VARIABLE out_none
    ERROR_VARIABLE err_none
    TIMEOUT 120
)
message(STATUS "mnist_train --mode none\n--- stdout\n${out_none}--- stderr\n${err_none}--- exit ${rc_none}")
if(NOT rc_none EQUAL 0)
    message(FATAL_ERROR "mnist_train --mode none failed (exit ${rc_none})")
endif()
if(NOT out_none MATCHES "lr [0-9.eE+-]+ step 1")
    message(FATAL_ERROR "mnist_train --print-lr missing expected 'lr <val> step 1' line")
endif()
if(NOT out_none MATCHES "done[ \t]+steps=3[ \t]+")
    message(FATAL_ERROR "mnist_train --mode none missing expected 'done  steps=3' summary")
endif()
if(NOT EXISTS "${link_file}")
    message(FATAL_ERROR "CALIPER_RUN_LINK_FILE was not written by Session::serve()")
endif()
file(READ "${link_file}" link_text)
if(NOT link_text MATCHES "^http://127\\.0\\.0\\.1:[0-9]+/\\?token=")
    message(FATAL_ERROR "CALIPER_RUN_LINK_FILE has unexpected contents: ${link_text}")
endif()

# 2. Offscreen mode (--mode offscreen --steps 3 --no-eval --png ...).
if(HAVE_EMBED)
    set(off_png "${run_dir}/offscreen.png")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
            "CALIPER_DATA_DIR=${run_dir}/app-data-offscreen"
            "CALIPER_MNIST_DATA_DIR=${DATA_DIR}"
            "CALIPER_TEST_NO_WINDOW=1"
            "${EXE}" --mode offscreen --steps 3 --no-eval --device cpu --width 640 --height 400 --png "${off_png}"
        RESULT_VARIABLE rc_off
        OUTPUT_VARIABLE out_off
        ERROR_VARIABLE err_off
        TIMEOUT 120
    )
    message(STATUS "mnist_train --mode offscreen\n--- stdout\n${out_off}--- stderr\n${err_off}--- exit ${rc_off}")
    if(rc_off EQUAL 77)
        message(STATUS "caliper_mnist_cpp_smoke: offscreen skipped (no GPU)")
    elseif(NOT rc_off EQUAL 0)
        message(FATAL_ERROR "mnist_train --mode offscreen failed (exit ${rc_off})")
    else()
        execute_process(
            COMMAND "${PYTHON}" -c "${_check_png_py}" "${off_png}"
            RESULT_VARIABLE png_rc
            OUTPUT_VARIABLE png_out
            ERROR_VARIABLE png_err
        )
        if(NOT png_rc EQUAL 0)
            message(FATAL_ERROR "offscreen PNG validation failed:\n${png_out}${png_err}")
        endif()
        message(STATUS "${png_out}")
    endif()
endif()

# 3. Hidden window mode on macOS (--mode window --hidden --steps 3 --no-eval --linger 0 --png ...).
if(HAVE_EMBED AND APPLE)
    set(win_png "${run_dir}/window.png")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
            "CALIPER_DATA_DIR=${run_dir}/app-data-window"
            "CALIPER_MNIST_DATA_DIR=${DATA_DIR}"
            "CALIPER_TEST_NO_WINDOW=1"
            "${EXE}" --mode window --hidden --steps 3 --no-eval --linger 0 --device cpu --width 640 --height 400 --png "${win_png}"
        RESULT_VARIABLE rc_win
        OUTPUT_VARIABLE out_win
        ERROR_VARIABLE err_win
        TIMEOUT 120
    )
    message(STATUS "mnist_train --mode window --hidden\n--- stdout\n${out_win}--- stderr\n${err_win}--- exit ${rc_win}")
    if(rc_win EQUAL 77)
        message(STATUS "caliper_mnist_cpp_smoke: window skipped (no GPU)")
    elseif(NOT rc_win EQUAL 0)
        message(FATAL_ERROR "mnist_train --mode window --hidden failed (exit ${rc_win})")
    else()
        execute_process(
            COMMAND "${PYTHON}" -c "${_check_png_py}" "${win_png}"
            RESULT_VARIABLE png_rc
            OUTPUT_VARIABLE png_out
            ERROR_VARIABLE png_err
        )
        if(NOT png_rc EQUAL 0)
            message(FATAL_ERROR "window PNG validation failed:\n${png_out}${png_err}")
        endif()
        message(STATUS "${png_out}")
    endif()
endif()

file(REMOVE_RECURSE "${run_dir}")
if(_generated_data)
    file(REMOVE_RECURSE "${DATA_DIR}")
endif()
