cmake_minimum_required(VERSION 3.16)

project(hippo_ckks_matrix LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(HIPPO_DEFAULT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(PROJECT_R_ROOT "${HIPPO_DEFAULT_ROOT}" CACHE PATH "Hippo root")

find_package(OpenMP)

option(HIPPO_ENABLE_CUDA "Enable Hippo CUDA acceleration" ON)
set(HIPPO_ENABLE_SEAL_LEGACY OFF CACHE BOOL
    "Removed: Hippo-GPU CKKS-Matrix no longer builds SEAL/HEXL legacy targets" FORCE)
set(HIPPO_USE_OPENBLAS OFF CACHE BOOL
    "Removed: Hippo-GPU CKKS-Matrix builds use CUDA/cuBLAS, not CPU OpenBLAS" FORCE)
option(HIPPO_USE_PHANTOM "Build PhantomFHE-backed no-SEAL CKKS runtime targets" ON)
set(PHANTOM_ROOT "/root/phantom-fhe-main" CACHE PATH "PhantomFHE source root")
set(HIPPO_CUDA_ARCHITECTURES "89" CACHE STRING
    "CUDA architectures for Hippo GPU kernels; 89 matches RTX 4080/4090 Ada GPUs, use 90 for H800/H100")
if(HIPPO_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CKKS_MATRIX_CUDA_SOURCES
        src/cuda_ppmm.cu
        src/gpu_ckks_core.cu)
    set(CKKS_MATRIX_CUDA_NO_SEAL_CPP_SOURCES
        src/gpu_ckks_backend.cpp
        src/gpu_ckks_context.cpp
        src/gpu_mlwe_pipeline.cpp
        src/native_gpu_ckks_backend.cpp)
    message(STATUS "Hippo CUDA PP-MM enabled, architectures=${HIPPO_CUDA_ARCHITECTURES}")
endif()

if(HIPPO_USE_PHANTOM)
    if(NOT HIPPO_ENABLE_CUDA)
        message(FATAL_ERROR "HIPPO_USE_PHANTOM=ON requires HIPPO_ENABLE_CUDA=ON")
    endif()
    if(NOT EXISTS "${PHANTOM_ROOT}/CMakeLists.txt")
        message(FATAL_ERROR "PhantomFHE source root not found: ${PHANTOM_ROOT}")
    endif()
    set(PHANTOM_ENABLE_EXAMPLE OFF CACHE BOOL "Build PhantomFHE examples" FORCE)
    set(PHANTOM_ENABLE_BENCH OFF CACHE BOOL "Build PhantomFHE benchmarks" FORCE)
    set(PHANTOM_ENABLE_TEST OFF CACHE BOOL "Build PhantomFHE tests" FORCE)
    set(PHANTOM_ENABLE_PYTHON_BINDING OFF CACHE BOOL "Build PhantomFHE python binding" FORCE)
    include_directories(BEFORE "${PHANTOM_ROOT}/include")
    add_subdirectory("${PHANTOM_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/phantom-fhe")
    target_include_directories(Phantom PUBLIC "${PHANTOM_ROOT}/include")
    set_target_properties(Phantom PROPERTIES
        CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
    message(STATUS "PhantomFHE runtime enabled: ${PHANTOM_ROOT}")
endif()

if(NOT HIPPO_ENABLE_CUDA)
    message(FATAL_ERROR "Hippo-GPU CKKS-Matrix requires HIPPO_ENABLE_CUDA=ON")
endif()

message(STATUS "SEAL/HEXL legacy CKKS-Matrix targets removed; building GPU-owned targets only")

if(HIPPO_ENABLE_CUDA)
    add_executable(demo_cuda_ppmm_correctness
        demo/demo_cuda_ppmm_correctness.cpp
        src/modular_arith.cpp
        src/cuda_ppmm.cu)
    target_include_directories(demo_cuda_ppmm_correctness PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(demo_cuda_ppmm_correctness PRIVATE
        CKKS_MATRIX_HAS_PPMM_BACKEND=1
        CKKS_MATRIX_USE_CUDA_PPMM=1)
    target_link_libraries(demo_cuda_ppmm_correctness PRIVATE
        CUDA::cudart
        CUDA::cublas)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_libraries(demo_cuda_ppmm_correctness PRIVATE supc++)
    endif()
    set_target_properties(demo_cuda_ppmm_correctness PROPERTIES
        CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

    add_executable(demo_gpu_ckks_core_correctness
        demo/demo_gpu_ckks_core_correctness.cpp
        src/gpu_ckks_context.cpp
        src/gpu_ckks_core.cu)
    target_include_directories(demo_gpu_ckks_core_correctness PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(demo_gpu_ckks_core_correctness PRIVATE
        CUDA::cudart)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_libraries(demo_gpu_ckks_core_correctness PRIVATE supc++)
    endif()
    set_target_properties(demo_gpu_ckks_core_correctness PROPERTIES
        CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

    add_executable(demo_gpu_ckks_evaluator_no_seal_correctness
        demo/demo_gpu_ckks_evaluator_no_seal_correctness.cpp
        src/gpu_ckks_context.cpp
        src/gpu_ckks_core.cu)
    target_include_directories(demo_gpu_ckks_evaluator_no_seal_correctness PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(demo_gpu_ckks_evaluator_no_seal_correctness PRIVATE
        CUDA::cudart)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_libraries(demo_gpu_ckks_evaluator_no_seal_correctness PRIVATE supc++)
    endif()
    set_target_properties(demo_gpu_ckks_evaluator_no_seal_correctness PROPERTIES
        CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

    if(HIPPO_USE_PHANTOM)
        add_executable(demo_phantom_ckks_runtime_no_seal
            demo/demo_phantom_ckks_runtime_no_seal.cu
            src/phantom_ckks_runtime.cu
            src/phantom_gpu_ckks_backend.cu
            src/native_gpu_ckks_backend.cpp
            src/gpu_ckks_context.cpp
            src/gpu_ckks_core.cu)
        target_include_directories(demo_phantom_ckks_runtime_no_seal PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${PHANTOM_ROOT}/include")
        target_compile_definitions(demo_phantom_ckks_runtime_no_seal PRIVATE
            CKKS_MATRIX_USE_CUDA_NATIVE_NTT=1)
        target_link_libraries(demo_phantom_ckks_runtime_no_seal PRIVATE
            Phantom
            CUDA::cudart)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_phantom_ckks_runtime_no_seal PRIVATE supc++)
        endif()
        set_target_properties(demo_phantom_ckks_runtime_no_seal PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
    endif()

endif()

add_executable(bench_plain_double_ops
    benchmarks/bench_plain_double_ops.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bench_plain_double_ops PRIVATE -O3 -march=native)
endif()

message(STATUS "OpenBLAS disabled; CUDA PP-MM is the only PP-MM backend")

enable_testing()
if(HIPPO_ENABLE_CUDA)
    add_test(NAME demo_cuda_ppmm_correctness COMMAND demo_cuda_ppmm_correctness)
    add_test(NAME demo_gpu_ckks_core_correctness COMMAND demo_gpu_ckks_core_correctness)
    add_test(NAME demo_gpu_ckks_evaluator_no_seal_correctness COMMAND demo_gpu_ckks_evaluator_no_seal_correctness)
    if(HIPPO_USE_PHANTOM)
        add_test(NAME demo_phantom_ckks_runtime_no_seal COMMAND demo_phantom_ckks_runtime_no_seal)
    endif()
endif()
