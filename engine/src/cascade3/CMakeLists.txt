# engine/src/cascade3/CMakeLists.txt - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe), the sibling-engine
# skeleton: the whole CPU bring-up tree in one build.  The six merged subdirs (mamba2, attn, moe, weights, plan,
# runtime) fold in here beside the config layer (the 52-letter pattern parser, the dimensions and GGUF keys, the
# per-slot Mamba-2 and KV sizing) and the end-to-end test that drives config -> memory plan -> the 52-block
# trunk -> greedy generation.  No GPU, no toolkit, no network:
#
#   cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure
#
# Every subdir keeps its own CMakeLists.txt and stays standalone-buildable on its own; folding it in here is one
# add_subdirectory line and nothing else.  The CUDA kernels inside mamba2/, attn/ and moe/ build only when CUDA
# is already an enabled language (standalone: a CUDAToolkit on the machine; inside the engine build: when the
# engine itself enabled CUDA) - the CPU tests never need them.
#
# The engine binary (strata-cascade3, c3_main.cpp) builds whenever this tree configures, CPU-only by default.
# -DSTRATA_CASCADE3_CUDA=ON opts the binary into the CUDA kernels: this file then enables the CUDA language
# (a CUDAToolkit is required, and configure fails without one) before the subdirs fold in, so the three
# c3_<name>_cuda static libraries build beside their CPU tests and the binary links them.  Inside the engine
# build the engine's own CUDA decision stands: a build that already enabled CUDA builds the kernels without
# the flag, and STRATA_CASCADE3_CUDA=ON reuses the enabled language instead of re-deciding anything.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_cascade3 LANGUAGES CXX)
  # Standalone, the CPU tests always build: weights/ and plan/ register theirs only under STRATA_BUILD_TESTS
  # (the engine build's switch), so the standalone configure defaults it ON.  Inside the engine build the
  # engine's own value stands.
  if(NOT DEFINED STRATA_BUILD_TESTS)
    set(STRATA_BUILD_TESTS ON)
  endif()
endif()

# The engine binary's two switches (cache entries, so -D wins over these defaults and the engine build's
# own values stand, the way STRATA_BUILD_TESTS's do).
option(STRATA_CASCADE3_MAIN "build the strata-cascade3 engine binary (c3_main.cpp)" ON)
option(STRATA_CASCADE3_CUDA "link the GPU side into strata-cascade3: the gpu/ engine library (c3_gpu_engine) and, in its absence, the mamba2/attn/moe CUDA kernels; needs a CUDAToolkit (configure fails without one)" OFF)
option(STRATA_CASCADE3_METAL "build the Apple Silicon Metal backend (metal/): the kernels and their bridge, the decode engine over a mapped .c3q pack, the c3_metal_parity_test and c3_metal_engine_test ctest entries, and strata-cascade3's --backend metal; macOS only (configure fails elsewhere)" OFF)

# The CPU MoE pool's test below parks real threads; Threads::Threads is the portable way
# to get -pthread / the thread library (the same find_package the SYCL engine's pool uses).
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The engine binary's CUDA side, decided before the subdirs fold in (they build their c3_<name>_cuda
# libraries only when CUDA is already an enabled language).  The engine's floor is sm_80 (Ampere), the
# subdirs' standalone default; a caller's CMAKE_CUDA_ARCHITECTURES stands.
if(STRATA_CASCADE3_MAIN AND STRATA_CASCADE3_CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
endif()

# The Metal side, decided before the subdirs fold in like the CUDA side above: Objective-C++ is enabled here,
# in the directory that links strata-cascade3, so the binary can link the bridge library metal/ builds.  Off
# by default on every system; nothing below changes without the flag.
if(STRATA_CASCADE3_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "STRATA_CASCADE3_METAL=ON needs macOS (the Metal kernels are Apple Silicon only)")
  endif()
  enable_language(OBJCXX)
endif()

add_executable(c3_config_test c3_config_test.cpp)
target_include_directories(c3_config_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The shared host sampler's CPU test (gpu/c3_gpu_sampling.hpp): no GPU, no toolkit.  It is
# registered here, not in gpu/ (which only folds in under STRATA_CASCADE3_CUDA), so the
# plain CPU-only build runs it beside the other ctest targets - and the CUDA build runs it
# through the same registration.
add_executable(c3_gpu_sampling_test gpu/c3_gpu_sampling_test.cpp)
target_include_directories(c3_gpu_sampling_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_gpu_sampling_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The concurrent CPU-miss MoE pool's test (gpu/c3_cpu_moe_pool.hpp + the quant/ AVX2
# Q4G32 GEMV it dispatches): no GPU, no toolkit, no downloads - registered here, not in
# gpu/ (which only folds in under STRATA_CASCADE3_CUDA), so the plain CPU-only build runs
# it beside the other ctest targets.  The AVX2 body is runtime-dispatched with a scalar
# fallback, so the same binary and the same test cover x86_64 and Apple Silicon ARM64;
# no architecture flag is added to any target.  The TIMEOUT keeps a regression from
# hanging the suite (the pool's shutdown path joins every worker).
add_executable(c3_cpu_moe_pool_test gpu/c3_cpu_moe_pool_test.cpp)
target_include_directories(c3_cpu_moe_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_cpu_moe_pool_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)
target_link_libraries(c3_cpu_moe_pool_test PRIVATE Threads::Threads)

# The decode-side CPU-miss MoE's activation policy (c3_gpu_engine.hpp's CPU part): the env
# contract, the Auto worker count and the dormancy matrix.  No GPU, no toolkit, no threads.
add_executable(c3_cpu_miss_policy_test gpu/c3_cpu_miss_policy_test.cpp)
target_include_directories(c3_cpu_miss_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_cpu_miss_policy_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The pack's parallel chunked pread reader's test (loader/c3_parallel_read.hpp): the
# splitter's invariants, parallel-vs-sequential byte identity over a permuted segment
# layout on a synthetic ~96 MiB file, thread-count edges, the EOF / bad-fd failure reports
# and a 10x back-to-back stress.  No GPU, no toolkit.  Registered here (not in loader/,
# which only standalone-builds) so the plain CPU-only build runs it beside the other ctest
# targets; the TIMEOUT keeps a regression from hanging the suite.
add_executable(c3_parallel_read_test loader/c3_parallel_read_test.cpp)
target_include_directories(c3_parallel_read_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/loader)
target_compile_options(c3_parallel_read_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)
target_link_libraries(c3_parallel_read_test PRIVATE Threads::Threads)

# The Q8G32 container test (quant/c3_q8g32_test.cpp): the v2 trunk format's round trip and the
# mixed-pack container cases.  quant/ only standalone-builds, so - like the parallel-read test
# above - the plain CPU-only build registers the test here, where Fork check's ctest runs it.
add_executable(c3_q8g32_test quant/c3_q8g32_test.cpp)
target_include_directories(c3_q8g32_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/quant)
target_compile_options(c3_q8g32_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The affine expert formats' container test (quant/c3_qg64a_test.cpp): Q3G64A/Q2G64A's round trip
# with the worst-case error bound, the byte layout pins and the mixed-pack/refusal container cases.
# Same registration pattern as c3_q8g32_test: the top level, so Fork check's ctest runs it.
add_executable(c3_qg64a_test quant/c3_qg64a_test.cpp)
target_include_directories(c3_qg64a_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/quant)
target_compile_options(c3_qg64a_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The pack statistics reader's test (quant/c3_pack_stats_test.cpp): the hand-worked counter
# pins, the accumulator's batch-boundary agreement, the TSV shape and the tiny-pack walk (its
# command-line subtests run only in the standalone quant build, which passes the tool binary;
# this tree registers the test, not the tool). Same registration pattern as c3_qg64a_test.
add_executable(c3_pack_stats_test quant/c3_pack_stats_test.cpp)
target_include_directories(c3_pack_stats_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/quant)
target_compile_options(c3_pack_stats_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The pack builder (quant/c3_quantize.cpp) and its layout test (quant/c3_quantize_align_test.cpp): the
# test runs the built tool over a small synthetic shard, with --align-experts and without, and hands both
# packs to the engine binary's own reader when this tree builds it.  Registered like c3_q8g32_test.
add_executable(c3_quantize quant/c3_quantize.cpp)
target_include_directories(c3_quantize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/quant)
target_compile_options(c3_quantize PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)
add_executable(c3_quantize_align_test quant/c3_quantize_align_test.cpp)
target_include_directories(c3_quantize_align_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/quant)
target_compile_options(c3_quantize_align_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The six merged subdirs, in merge order.  No target name collides: each subdir's test target is unique
# (c3_mamba2_ref_test, c3_attn_ref_test, c3_moe_ref_test, c3_weights_spec_test, c3_memory_plan_test,
# c3_forward_test), and the optional CUDA side of mamba2/, attn/ and moe/ adds c3_<name>_cuda only when CUDA is
# an enabled language.
add_subdirectory(mamba2)
add_subdirectory(attn)
add_subdirectory(moe)
add_subdirectory(weights)
add_subdirectory(plan)
add_subdirectory(runtime)

# The GPU execution engine's directory (gpu/), under the same flag that opts the binary into the CUDA kernels:
# c3_gpu_engine.{hpp,cu} is the whole-trunk decode-step engine (its CPU unit test c3_gpu_lru_test folds in beside
# the other subdirs' tests - no target name collides).  With the engine library on the tree the binary links it
# INSTEAD of the c3_<name>_cuda kernel libraries below (the three sibling kernels and the quant/ Q4G32 GEMV),
# never both: c3_gpu_engine.cu compiles the sibling kernel headers and the Q4G32 GEMV header itself (the same
# single-TU shape their own .cu files use), so the kernel definitions would collide.  The engine build that
# enabled CUDA without this flag keeps the three-library link.
if(STRATA_CASCADE3_CUDA)
  add_subdirectory(gpu)
endif()

# The Apple Silicon Metal kernels (metal/), opt-in: the MSL kernel file, the bridge library and the kernel
# parity test (synthetic weights, no model).  See metal/CMakeLists.txt.
if(STRATA_CASCADE3_METAL)
  add_subdirectory(metal)
endif()

# The end-to-end test: the real config, the real 16 GB plan (the [c3] PLAN line), the full 52-block trunk,
# greedy generation over four steps, slot-indexed state isolation.  CPU only, like everything in this tree.
add_executable(c3_e2e_test c3_e2e_test.cpp)
target_include_directories(c3_e2e_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The logits dump's test (c3_logits_dump.hpp, the pack-quality harness's format): the SHA-256
# against the standard vectors, the FP32 -> FP16 conversion against numpy's float16 (the tie
# cases included), and the writer + reader over the e2e's synthetic model - the header's fields,
# the rows decoding back to the live logits, a byte-identical rerun, and the truncated / bad
# magic / non-finite refusals.  CPU only.  The TIMEOUT keeps a regression from hanging the suite.
add_executable(c3_logits_dump_test c3_logits_dump_test.cpp)
target_include_directories(c3_logits_dump_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_logits_dump_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The --path-parity report arithmetic's test (c3_path_parity.hpp): the top-2 read's tie-break
# (lower id wins, the engine's greedy rule) and gap, and the per-file report's counters, flip
# records and max/mean abs on hand-checkable synthetic rows.  CPU only.  The TIMEOUT keeps a
# regression from hanging the suite.
add_executable(c3_path_parity_test c3_path_parity_test.cpp)
target_include_directories(c3_path_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_path_parity_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The prompt-prefix checkpoint test: the hit/miss decision logic, the Mamba-2 snapshot/restore
# equivalence (continuing from a saved layer snapshot == a full fresh run, bitwise), and the
# attention position-boundary equivalence (the stale KV a previous generation left behind is
# never read).  CPU only, like everything in this tree.
add_executable(c3_prefix_cache_test c3_prefix_cache_test.cpp)
target_include_directories(c3_prefix_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The host-RAM conversation snapshot cache test: the byte math, the KV chunk layout's agreement
# with the device planes' c3_attn_kv_plane_base enumeration, the save guards, the LRU + budget
# eviction, the longest-strict-prefix lookup and the slice-bound property (a restore writes
# nothing past reuse).  CPU only.
add_executable(c3_host_snap_cache_test c3_host_snap_cache_test.cpp)
target_include_directories(c3_host_snap_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# The real-weights parity check: a real checkpoint's BF16 shards + Step 1 reference .npy files in, a
# per-layer hidden-state and logits comparison out.  A tool, not a test: it needs files on disk (no
# model and no references exist in CI), so it registers no ctest entry and the eight tests above stay
# untouched.  Built whenever this tree is configured; see the header of c3_parity_check.cpp for the
# CLI, the file conventions and the memory model.
add_executable(c3_parity_check c3_parity_check.cpp)
target_include_directories(c3_parity_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_parity_check PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The engine binary: --plan-only and --serve over the merged tree (see the header of c3_main.cpp for
# the CLI, the backends and the protocol).  An optional target like the engine build's other switches:
# STRATA_CASCADE3_MAIN=ON here is the standalone default, and inside the engine build the engine's own
# value stands.  Registers no ctest entry, so the tests above stay untouched.  With the CUDA
# language enabled (STRATA_CASCADE3_CUDA=ON above, or the engine build's own choice) the binary links
# the GPU side: the c3_gpu_engine engine library when the gpu/ subdir folded in above (the bridge TU
# c3_gpu_bridge.cu compiles into the binary - it is the C++-linkable facade over the nvcc-only engine
# class), and the three kernel libraries otherwise (a build that enabled CUDA without the flag, the
# probe-only backend).  CUDA::cudart_static keeps the binary runnable on machines with no CUDA runtime
# installed, which the cpu fallback depends on; CUDA::cublas is the engine's BF16 GEMV path.
if(STRATA_CASCADE3_MAIN)
  add_executable(strata-cascade3 c3_main.cpp)
  target_include_directories(strata-cascade3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(strata-cascade3 PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
      $<$<CXX_COMPILER_ID:MSVC>:/W4>)
  get_property(_c3_main_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  # A refused start says why on stderr (the server keeps stderr as the log; stdout is the
  # protocol pipe): run the built binary with a refused argument (--ctx 0), expect a
  # non-zero exit and the reason on stderr.  POSIX only (the shell's 2> capture); no
  # card, no downloads.  The add_test lives in the tests block below (enable_testing
  # there); this only builds the checker and makes it wait for the binary.
  if(NOT WIN32)
    add_executable(c3_die_stderr_test c3_die_stderr_test.cpp)
    add_dependencies(c3_die_stderr_test strata-cascade3)
    target_compile_definitions(c3_die_stderr_test PRIVATE
        C3_DIE_TEST_BINARY="$<TARGET_FILE:strata-cascade3>")
    target_compile_options(c3_die_stderr_test PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
        $<$<CXX_COMPILER_ID:MSVC>:/W4>)
    # The reserve's plan arithmetic on the built binary (--plan-only needs no card and no
    # weights): the default line and --vram-reserve-mib 512 are the same bytes, and 0 /
    # 2048 / a card-sized number move the budget and the resident count by the hand-computed
    # amounts.  The add_test lives in the tests block below.
    add_executable(c3_plan_reserve_test c3_plan_reserve_test.cpp)
    add_dependencies(c3_plan_reserve_test strata-cascade3)
    target_compile_definitions(c3_plan_reserve_test PRIVATE
        C3_PLAN_TEST_BINARY="$<TARGET_FILE:strata-cascade3>")
    target_compile_options(c3_plan_reserve_test PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
        $<$<CXX_COMPILER_ID:MSVC>:/W4>)
    # The fatal-GPU road: the decision (c3_gpu_fatal_text), the end (c3_die_gpu_fatal
    # under fork) and the whole road on the built binary (C3_INJECT_FATAL=1: the engine
    # ends with the server's line and exit 3).  The road part needs the card to start the
    # engine and reports SKIP where the start is refused (the Fork check has no card);
    # the add_test lives in the tests block below.
    add_executable(c3_fatal_gpu_test c3_fatal_gpu_test.cpp)
    add_dependencies(c3_fatal_gpu_test strata-cascade3)
    target_compile_definitions(c3_fatal_gpu_test PRIVATE
        C3_FATAL_TEST_BINARY="$<TARGET_FILE:strata-cascade3>")
    target_compile_options(c3_fatal_gpu_test PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
        $<$<CXX_COMPILER_ID:MSVC>:/W4>)
  endif()
  if("CUDA" IN_LIST _c3_main_languages)
    if(TARGET c3_gpu_engine)
      target_sources(strata-cascade3 PRIVATE c3_gpu_bridge.cu)
      target_link_libraries(strata-cascade3 PRIVATE
          c3_gpu_engine CUDA::cudart_static CUDA::cublas)
      target_compile_definitions(strata-cascade3 PRIVATE
          C3_MAIN_WITH_CUDA=1 STRATA_CASCADE3_HAS_GPU_ENGINE=1)
      # How much RAM a parked conversation may take (host snapshots): the shared reader, which knows
      # a container's limit too.
      target_sources(strata-cascade3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../core/conversation_memory.cpp)
      target_include_directories(strata-cascade3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
    else()
      target_link_libraries(strata-cascade3 PRIVATE
          c3_mamba2_cuda c3_attn_cuda c3_moe_cuda CUDA::cudart_static)
      target_compile_definitions(strata-cascade3 PRIVATE C3_MAIN_WITH_CUDA=1)
    endif()
  endif()
  unset(_c3_main_languages)
  # --backend metal: the decode engine over a mapped .c3q pack (--pack), and without a pack the kernel
  # probe (the serve then stays on the CPU references).
  if(TARGET c3_metal_engine)
    target_link_libraries(strata-cascade3 PRIVATE c3_metal_engine)
    target_compile_definitions(strata-cascade3 PRIVATE C3_MAIN_WITH_METAL=1)
  endif()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME c3_config_test COMMAND c3_config_test)
  add_test(NAME c3_gpu_sampling_test COMMAND c3_gpu_sampling_test)
  add_test(NAME c3_cpu_moe_pool_test COMMAND c3_cpu_moe_pool_test)
  add_test(NAME c3_cpu_miss_policy_test COMMAND c3_cpu_miss_policy_test)
  add_test(NAME c3_parallel_read_test COMMAND c3_parallel_read_test)
  add_test(NAME c3_q8g32_test COMMAND c3_q8g32_test)
  add_test(NAME c3_qg64a_test COMMAND c3_qg64a_test)
  add_test(NAME c3_pack_stats_test COMMAND c3_pack_stats_test)
  if(TARGET strata-cascade3)
    add_test(NAME c3_quantize_align_test
             COMMAND c3_quantize_align_test $<TARGET_FILE:c3_quantize> $<TARGET_FILE:strata-cascade3>)
  else()
    add_test(NAME c3_quantize_align_test COMMAND c3_quantize_align_test $<TARGET_FILE:c3_quantize>)
  endif()
  set_tests_properties(c3_quantize_align_test PROPERTIES TIMEOUT 120)
  set_tests_properties(c3_parallel_read_test PROPERTIES TIMEOUT 120)
  add_test(NAME c3_e2e_test COMMAND c3_e2e_test)
  add_test(NAME c3_logits_dump_test COMMAND c3_logits_dump_test)
  set_tests_properties(c3_logits_dump_test PROPERTIES TIMEOUT 300)
  add_test(NAME c3_path_parity_test COMMAND c3_path_parity_test)
  set_tests_properties(c3_path_parity_test PROPERTIES TIMEOUT 60)
  add_test(NAME c3_prefix_cache_test COMMAND c3_prefix_cache_test)
  add_test(NAME c3_host_snap_cache_test COMMAND c3_host_snap_cache_test)
  set_tests_properties(c3_cpu_moe_pool_test PROPERTIES TIMEOUT 300)
  if(TARGET c3_die_stderr_test)
    add_test(NAME c3_die_stderr_test COMMAND c3_die_stderr_test)
    set_tests_properties(c3_die_stderr_test PROPERTIES TIMEOUT 60)
  endif()
  if(TARGET c3_plan_reserve_test)
    add_test(NAME c3_plan_reserve_test COMMAND c3_plan_reserve_test)
    set_tests_properties(c3_plan_reserve_test PROPERTIES TIMEOUT 60)
  endif()
  if(TARGET c3_fatal_gpu_test)
    add_test(NAME c3_fatal_gpu_test COMMAND c3_fatal_gpu_test)
    set_tests_properties(c3_fatal_gpu_test PROPERTIES TIMEOUT 120)
  endif()
endif()
