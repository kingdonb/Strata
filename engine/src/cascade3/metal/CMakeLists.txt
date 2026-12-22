# engine/src/cascade3/metal/CMakeLists.txt - Cascade-3's Apple Silicon Metal kernels: the
# bridge library (c3_metal_bridge) and the kernel parity test (c3_metal_parity_test).
#
# macOS only, and opt-in: cascade3/CMakeLists.txt folds this directory in under
# -DSTRATA_CASCADE3_METAL=ON,
#   cmake -S engine/src/cascade3 -B build-c3-metal -DSTRATA_CASCADE3_METAL=ON
#   cmake --build build-c3-metal -j && ctest --test-dir build-c3-metal --output-on-failure
# and it builds on its own too:
#   cmake -S engine/src/cascade3/metal -B .scratch/c3-metal-build
#   cmake --build .scratch/c3-metal-build -j && ctest --test-dir .scratch/c3-metal-build --output-on-failure
#
# No model, no download: the parity test runs every kernel of c3_metal.metal on synthetic
# weights and holds it to the CPU reference in the directories next door.  It needs a Metal
# device at run time; on a machine without one it exits 77 and ctest reports it skipped.
#
# The kernels are compiled at run time (the Command Line Tools ship no offline Metal
# compiler), so the build needs nothing beyond the system clang: c3_metal.metal is embedded
# into the bridge as a string, and STRATA_C3_METAL_KERNELS=<file> overrides it at run time.
#
# Where Xcode's Metal toolchain is installed (`xcrun -f metal` answers), the build ALSO
# compiles c3_metal.metal offline into c3_metal.metallib - so an MSL error fails the build
# instead of the first run - and registers a second ctest entry, c3_metal_parity_test_metallib,
# that runs the same parity test over that library (STRATA_C3_METAL_LIB).  Without the
# toolchain both are left out and nothing else changes.  -DSTRATA_CASCADE3_METAL_OFFLINE=OFF
# skips the offline compile on a machine that has the toolchain.

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.24)
    project(c3_metal LANGUAGES CXX OBJCXX)
    set(C3_METAL_STANDALONE ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(NOT APPLE)
    message(FATAL_ERROR "cascade3/metal builds on macOS only (STRATA_CASCADE3_METAL=ON on another system)")
endif()

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

# The kernel source as one raw string literal, regenerated when c3_metal.metal changes.
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/c3_metal.metal C3_METAL_MSL_SOURCE)
string(FIND "${C3_METAL_MSL_SOURCE}" ")C3MSL\"" _c3_metal_delim)
if(NOT _c3_metal_delim EQUAL -1)
    message(FATAL_ERROR "c3_metal.metal holds the embedding's raw-string delimiter")
endif()
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/c3_metal_msl.inc
     CONTENT "R\"C3MSL(@C3_METAL_MSL_SOURCE@)C3MSL\"\n" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/c3_metal.metal)

add_library(c3_metal_bridge STATIC c3_metal_bridge.mm)
target_include_directories(c3_metal_bridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                                           PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_compile_options(c3_metal_bridge PRIVATE -fobjc-arc -Wall -Wextra)
target_link_libraries(c3_metal_bridge PUBLIC "-framework Metal" "-framework Foundation")

# The decode engine over the bridge: the mmap'd pack, the per-token forward, the serve step.
# Plain C++; it includes the CPU references and the pack format by their path from cascade3/.
add_library(c3_metal_engine STATIC c3_metal_engine.cpp)
target_include_directories(c3_metal_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(c3_metal_engine PRIVATE -Wall -Wextra)
target_link_libraries(c3_metal_engine PUBLIC c3_metal_bridge)

# The engine test: a synthetic pack on disk, the engine against the CPU reference trunk.
# -O2 whatever the build type: the reference trunk runs about fifty tokens at the real width.
add_executable(c3_metal_engine_test c3_metal_engine_test.cpp)
target_compile_options(c3_metal_engine_test PRIVATE -Wall -Wextra -O2)
target_link_libraries(c3_metal_engine_test PRIVATE c3_metal_engine)

# The parity test includes the CPU references by their path from cascade3/ (the parent of
# this directory), the way c3_main.cpp does.
add_executable(c3_metal_parity_test c3_metal_parity_test.mm)
target_include_directories(c3_metal_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(c3_metal_parity_test PRIVATE -fobjc-arc -Wall -Wextra)
target_link_libraries(c3_metal_parity_test PRIVATE c3_metal_bridge)

enable_testing()
add_test(NAME c3_metal_parity_test COMMAND c3_metal_parity_test)
set_tests_properties(c3_metal_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

add_test(NAME c3_metal_engine_test COMMAND c3_metal_engine_test)
set_tests_properties(c3_metal_engine_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# The offline compile, when the toolchain is there.  The flags are the run-time compile's:
# safe math (no reassociation) and the precise FP32 math functions.
option(STRATA_CASCADE3_METAL_OFFLINE "compile c3_metal.metal offline too when Xcode's Metal toolchain is installed" ON)
set(_c3_metal_offline "off")
if(STRATA_CASCADE3_METAL_OFFLINE)
    execute_process(COMMAND xcrun -f metal OUTPUT_VARIABLE _c3_metal_compiler
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _c3_metal_xcrun_rc)
    if(_c3_metal_xcrun_rc EQUAL 0 AND _c3_metal_compiler)
        set(_c3_metal_air ${CMAKE_CURRENT_BINARY_DIR}/c3_metal.air)
        set(_c3_metal_lib ${CMAKE_CURRENT_BINARY_DIR}/c3_metal.metallib)
        add_custom_command(
            OUTPUT ${_c3_metal_lib}
            COMMAND xcrun metal -std=metal3.1 -Wall -Wextra -Werror -fmetal-math-mode=safe
                    -fmetal-math-fp32-functions=precise
                    -c ${CMAKE_CURRENT_SOURCE_DIR}/c3_metal.metal -o ${_c3_metal_air}
            COMMAND xcrun metallib ${_c3_metal_air} -o ${_c3_metal_lib}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/c3_metal.metal
            BYPRODUCTS ${_c3_metal_air}
            COMMENT "Compiling c3_metal.metal offline (c3_metal.metallib)"
            VERBATIM)
        add_custom_target(c3_metal_metallib ALL DEPENDS ${_c3_metal_lib})
        add_test(NAME c3_metal_parity_test_metallib COMMAND c3_metal_parity_test)
        set_tests_properties(c3_metal_parity_test_metallib PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 300 ENVIRONMENT "STRATA_C3_METAL_LIB=${_c3_metal_lib}")
        set(_c3_metal_offline "on (${_c3_metal_compiler})")
    endif()
endif()
message(STATUS "c3_metal: offline MSL compile: ${_c3_metal_offline}")

if(C3_METAL_STANDALONE)
    message(STATUS "c3_metal: bridge library and kernel parity test (c3_metal_parity_test)")
endif()
