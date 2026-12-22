# engine/src/cascade3/loader/CMakeLists.txt - standalone build for the Cascade-3 safetensors
# shard reader's CPU test.
#
# The reader is one header (c3_safetensors.hpp); this directory adds only its test, which
# writes its own tiny synthetic shards into a temp dir (no real weights, no downloads, no GPU,
# no toolkit):
#
#   cmake -S engine/src/cascade3/loader -B build-cascade3-loader
#   cmake --build build-cascade3-loader -j
#   ctest --test-dir build-cascade3-loader --output-on-failure
#
# Folding this directory into cascade3/CMakeLists.txt is one line: add_subdirectory(loader)
# (the same one-liner mamba2/, weights/ and runtime/ wait for).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_loader LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

add_executable(c3_safetensors_test c3_safetensors_test.cpp)
target_include_directories(c3_safetensors_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_safetensors_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# The pack's parallel chunked pread reader (c3_parallel_read.hpp): the splitter's invariants,
# parallel-vs-sequential byte-identity over a permuted segment layout on a synthetic ~96 MiB
# file, thread-count edges, the EOF / bad-fd failure reports, and a 10x back-to-back stress.
# The reader is POSIX-only (Windows keeps its sequential ifstream road), so on Windows the test
# binary builds to a skip stub.  The TIMEOUT keeps a regression from hanging the suite.
find_package(Threads REQUIRED)
add_executable(c3_parallel_read_test c3_parallel_read_test.cpp)
target_include_directories(c3_parallel_read_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_parallel_read_test PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)
target_link_libraries(c3_parallel_read_test PRIVATE Threads::Threads)

enable_testing()
add_test(NAME c3_safetensors_test COMMAND c3_safetensors_test)
add_test(NAME c3_parallel_read_test COMMAND c3_parallel_read_test)
set_tests_properties(c3_parallel_read_test PROPERTIES TIMEOUT 120)
