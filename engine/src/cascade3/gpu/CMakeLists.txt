# engine/src/cascade3/gpu/CMakeLists.txt - the Cascade-3 GPU execution engine's build.
#
# The CPU unit test (the LRU expert cache's bookkeeping, c3_gpu_lru_test.cpp) needs no
# GPU, no toolkit and no downloads:
#
#   cmake -S engine/src/cascade3/gpu -B build-cascade3-gpu && cmake --build build-cascade3-gpu -j && ctest --test-dir build-cascade3-gpu --output-on-failure
#
# The engine library (libc3_gpu_engine.a, from c3_gpu_engine.cu) builds only when the CUDA
# language is available: standalone, that means a CUDAToolkit on the machine (compiling
# needs the toolkit, not a card; running it needs the card).  The library is
# self-contained - c3_gpu_engine.cu pulls the sibling kernel definitions in through their
# own headers (the same single-TU shape the sibling .cu files use) - so it links nothing
# but cudart and cublas, and on a node without a toolkit the whole CUDA side is a no-op:
# the test still builds, and folding this directory into cascade3/ never breaks a
# CPU-only configure.

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_gpu LANGUAGES CXX)
    set(C3_GPU_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_gpu_lru_test c3_gpu_lru_test.cpp)
target_include_directories(c3_gpu_lru_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_gpu_lru_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)
enable_testing()
add_test(NAME c3_gpu_lru_test COMMAND c3_gpu_lru_test)

# --- optional CUDA side ---
get_property(_c3_gpu_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(C3_GPU_STANDALONE AND NOT "CUDA" IN_LIST _c3_gpu_languages)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        # The engine's floor is sm_80 (Ampere), the sibling subdirs' standalone default;
        # a caller's CMAKE_CUDA_ARCHITECTURES stands.
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        enable_language(CUDA)
        get_property(_c3_gpu_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    endif()
endif()

set(_c3_gpu_engine "off")
if("CUDA" IN_LIST _c3_gpu_languages)
    add_library(c3_gpu_engine STATIC c3_gpu_engine.cu)
    target_include_directories(c3_gpu_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(c3_gpu_engine PUBLIC CUDA::cudart CUDA::cublas)
    # The sampled decode's parity check: the on-card sampler must answer what the exact
    # host sampler answers (same row, same draw), with the overflow / tail-guard rows
    # coming back as the -1 sentinel the engine's sampled path falls back on.  Compiling
    # needs the CUDA language (this block); RUNNING needs a card - the binary skips
    # itself cleanly without one, so the ctest entry stays green on a CPU-only node.
    add_executable(c3_gpu_sample_cuda_test c3_gpu_sample_cuda_test.cu)
    target_link_libraries(c3_gpu_sample_cuda_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_sample_cuda_test COMMAND c3_gpu_sample_cuda_test)
    # The chunked prefill attention's parity check: the Q-tiled kernel (the production
    # launcher) must answer what the pre-tiling kernel's frozen copy answers from the same
    # synthetic cache and queries.  Same skip-without-a-card shape as the sampler's test.
    add_executable(c3_gpu_attn_prefill_cuda_test c3_gpu_attn_prefill_cuda_test.cu)
    target_link_libraries(c3_gpu_attn_prefill_cuda_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_attn_prefill_cuda_test COMMAND c3_gpu_attn_prefill_cuda_test)
    # The batched multi-expert Q4G32 decode's parity check: the batched GEMV must answer the
    # single-expert kernel's own bits and land each expert's down rows at the combine row
    # its row_idx names.  Same skip-without-a-card shape as the sampler's test.
    add_executable(c3_gpu_moe_batch_cuda_test c3_gpu_moe_batch_cuda_test.cu)
    target_link_libraries(c3_gpu_moe_batch_cuda_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_moe_batch_cuda_test COMMAND c3_gpu_moe_batch_cuda_test)
    # The quantized KV cache's checks: the append's byte identity (the host quantizer's
    # bytes vs the device kernels'), the Q8/FP8 attention's parity against the exact bf16
    # path over the dequantized cache (prefill tiles and the split-K decode, 4K-32K), and
    # the elastic tier ladder's growth round-trip on a real engine.  Same skip-without-a-card
    # shape as the sampler's test.
    add_executable(c3_gpu_kvq_cuda_test c3_gpu_kvq_cuda_test.cu)
    target_link_libraries(c3_gpu_kvq_cuda_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_kvq_cuda_test COMMAND c3_gpu_kvq_cuda_test)
    # The KV-growth OOM fallback's checks: the release-and-retry dance under test-only
    # forced allocation failures (exact call numbers, each planted with a real impossible
    # cudaMalloc so the sticky last-error is authentic), the failed growth's note, the
    # rebuild's landing and the prefix copy's failure exit.  Same skip-without-a-card
    # shape as the sampler's test.
    add_executable(c3_gpu_oom_fallback_cuda_test c3_gpu_oom_fallback_cuda_test.cu)
    target_link_libraries(c3_gpu_oom_fallback_cuda_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_oom_fallback_cuda_test COMMAND c3_gpu_oom_fallback_cuda_test)
    # The CPU-miss join guard's checks: the overlap road called directly with staged
    # routing, ten planted early returns back-to-back - each must leave the workers
    # joined when the call returns, and the next call must not race them.  Same
    # skip-without-a-card shape as the sampler's test.
    # The bridge is compiled in: the rule for a failed step (an empty expert table) lives there.
    add_executable(c3_gpu_join_guard_cuda_test c3_gpu_join_guard_cuda_test.cu ../c3_gpu_bridge.cu)
    target_include_directories(c3_gpu_join_guard_cuda_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..)
    target_link_libraries(c3_gpu_join_guard_cuda_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_join_guard_cuda_test COMMAND c3_gpu_join_guard_cuda_test)
    # The --prefill-parity conv gate's drift probe: the chunked prefill's in_proj GEMM
    # (n tokens) vs the decode path's GEMV (n = 1) on identical in_proj-shaped BF16 inputs,
    # layer-round by layer-round - report-only, the measured table grounds the conv gate's
    # margin.  Same skip-without-a-card shape as the sampler's test.
    add_executable(c3_gpu_cublas_drift_test c3_gpu_cublas_drift_test.cu)
    target_link_libraries(c3_gpu_cublas_drift_test PRIVATE c3_gpu_engine)
    add_test(NAME c3_gpu_cublas_drift_test COMMAND c3_gpu_cublas_drift_test)
    set(_c3_gpu_engine "on")
endif()

if(C3_GPU_STANDALONE)
    message(STATUS "c3_gpu: CPU test registered (c3_gpu_lru_test); engine library: ${_c3_gpu_engine}")
endif()
