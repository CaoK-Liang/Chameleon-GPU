cmake_minimum_required(VERSION 3.16)

project(hippo_ckks_matrix LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(HIPPO_DEFAULT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(PROJECT_R_ROOT "${HIPPO_DEFAULT_ROOT}" CACHE PATH "Hippo root")
set(PROJECT_R_LOCAL_PREFIX "${PROJECT_R_ROOT}/local" CACHE PATH "Local SEAL/HEXL prefix")
list(PREPEND CMAKE_PREFIX_PATH "${PROJECT_R_LOCAL_PREFIX}")

find_package(OpenMP)

option(HIPPO_ENABLE_SEAL_LEGACY "Build legacy SEAL-backed CKKS-Matrix targets" OFF)
option(HIPPO_ENABLE_CUDA "Enable Hippo CUDA acceleration" ON)
option(HIPPO_USE_OPENBLAS "Enable CPU OpenBLAS fallback backend" OFF)
option(HIPPO_USE_PHANTOM "Build PhantomFHE-backed no-SEAL CKKS runtime targets" ON)
set(PHANTOM_ROOT "/root/phantom-fhe-main" CACHE PATH "PhantomFHE source root")
set(HIPPO_CUDA_ARCHITECTURES "90" CACHE STRING
    "CUDA architectures for Hippo GPU kernels; 90 matches H800/H100 Hopper GPUs")
if(HIPPO_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CKKS_MATRIX_CUDA_SOURCES
        src/cuda_ppmm.cu
        src/gpu_ckks_core.cu)
    set(CKKS_MATRIX_CUDA_CPP_SOURCES
        src/gpu_ckks_backend.cpp
        src/gpu_ckks_context.cpp
        src/gpu_mlwe_pipeline.cpp
        src/native_gpu_ckks_backend.cpp
        src/seal_gpu_ckks_backend.cpp)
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

if(HIPPO_USE_OPENBLAS)
    find_path(OPENBLAS_INCLUDE_DIR
        NAMES cblas.h
        PATHS
            /usr/include/x86_64-linux-gnu/openblas-pthread
            /usr/include/openblas
            /usr/include)

    find_library(OPENBLAS_LIBRARY
        NAMES openblas
        PATHS /usr/lib/x86_64-linux-gnu /usr/lib)

    if(NOT OPENBLAS_INCLUDE_DIR OR NOT OPENBLAS_LIBRARY)
        message(FATAL_ERROR "OpenBLAS not found; install libopenblas-dev or set HIPPO_USE_OPENBLAS=OFF with HIPPO_ENABLE_CUDA=ON")
    endif()
endif()

if(NOT HIPPO_USE_OPENBLAS AND NOT HIPPO_ENABLE_CUDA)
    message(FATAL_ERROR "HIPPO_USE_OPENBLAS=OFF requires HIPPO_ENABLE_CUDA=ON for the PP-MM backend")
endif()

if(HIPPO_ENABLE_SEAL_LEGACY)
    find_package(SEAL 4.3 CONFIG REQUIRED)
    find_package(HEXL CONFIG REQUIRED)

    set(CKKS_MATRIX_COMMON_SOURCES
        src/algorithm2.cpp
        src/blas_ppmm.cpp
        src/demo_common.cpp
        src/matrix.cpp
        src/modular_arith.cpp
        src/options.cpp
        src/seal_helpers.cpp
        src/seal_low_level.cpp
        src/rlwe_batch_ccmm.cpp
        src/mlwe_transpose.cpp
        src/rlwe_transpose.cpp
        src/timing.cpp
        ${CKKS_MATRIX_CUDA_CPP_SOURCES}
        ${CKKS_MATRIX_CUDA_SOURCES})

    foreach(target_name IN ITEMS
            demo_4 demo_4_MLWE demo_4-CT-PT
            demo_rlwe_transpose demo_mlwe_transpose
            demo_rlwe_batch_ccmm
            demo_test_GEMM)
        add_executable(${target_name}
            demo/${target_name}.cpp
            ${CKKS_MATRIX_COMMON_SOURCES})

        target_include_directories(${target_name} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")

        target_link_libraries(${target_name} PRIVATE
            SEAL::seal
            HEXL::hexl)

        if(OpenMP_CXX_FOUND)
            target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
        endif()

        if(HIPPO_USE_OPENBLAS)
            target_compile_definitions(${target_name} PRIVATE CKKS_MATRIX_USE_OPENBLAS=1)
            target_include_directories(${target_name} PRIVATE "${OPENBLAS_INCLUDE_DIR}")
            target_link_libraries(${target_name} PRIVATE "${OPENBLAS_LIBRARY}")
        endif()

        if(HIPPO_USE_OPENBLAS OR HIPPO_ENABLE_CUDA)
            target_compile_definitions(${target_name} PRIVATE CKKS_MATRIX_HAS_PPMM_BACKEND=1)
        endif()

        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(${target_name} PRIVATE supc++)
        endif()

        if(HIPPO_ENABLE_CUDA)
            target_compile_definitions(${target_name} PRIVATE
                CKKS_MATRIX_USE_CUDA_PPMM=1
                CKKS_MATRIX_USE_CUDA_SEAL_NTT=1)
            target_link_libraries(${target_name} PRIVATE CUDA::cudart CUDA::cublas)
            set_target_properties(${target_name} PROPERTIES
                CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
        endif()
    endforeach()
else()
    message(STATUS "SEAL legacy targets disabled; building GPU-owned targets only")
endif()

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
            CKKS_MATRIX_USE_CUDA_SEAL_NTT=1)
        target_link_libraries(demo_phantom_ckks_runtime_no_seal PRIVATE
            Phantom
            CUDA::cudart)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_phantom_ckks_runtime_no_seal PRIVATE supc++)
        endif()
        set_target_properties(demo_phantom_ckks_runtime_no_seal PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
    endif()

    if(HIPPO_ENABLE_SEAL_LEGACY)
        add_executable(demo_gpu_seal_ntt_compat
            demo/demo_gpu_seal_ntt_compat.cpp
            src/gpu_ckks_context.cpp
            src/gpu_ckks_core.cu)
        target_include_directories(demo_gpu_seal_ntt_compat PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(demo_gpu_seal_ntt_compat PRIVATE
            SEAL::seal
            CUDA::cudart)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_gpu_seal_ntt_compat PRIVATE supc++)
        endif()
        set_target_properties(demo_gpu_seal_ntt_compat PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

        add_executable(demo_gpu_rescale_ntt_compat
            demo/demo_gpu_rescale_ntt_compat.cpp
            src/gpu_ckks_context.cpp
            src/gpu_ckks_core.cu)
        target_include_directories(demo_gpu_rescale_ntt_compat PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(demo_gpu_rescale_ntt_compat PRIVATE
            SEAL::seal
            CUDA::cudart)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_gpu_rescale_ntt_compat PRIVATE supc++)
        endif()
        set_target_properties(demo_gpu_rescale_ntt_compat PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

        add_executable(demo_gpu_keyswitch_stage1_compat
            demo/demo_gpu_keyswitch_stage1_compat.cpp
            src/seal_low_level.cpp
            src/gpu_ckks_context.cpp
            src/gpu_ckks_core.cu)
        target_include_directories(demo_gpu_keyswitch_stage1_compat PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_compile_definitions(demo_gpu_keyswitch_stage1_compat PRIVATE
            CKKS_MATRIX_USE_CUDA_SEAL_NTT=1)
        target_link_libraries(demo_gpu_keyswitch_stage1_compat PRIVATE
            SEAL::seal
            HEXL::hexl
            CUDA::cudart)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_gpu_keyswitch_stage1_compat PRIVATE supc++)
        endif()
        set_target_properties(demo_gpu_keyswitch_stage1_compat PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

        add_executable(demo_gpu_rlwe_evaluator_compat
            demo/demo_gpu_rlwe_evaluator_compat.cpp
            ${CKKS_MATRIX_COMMON_SOURCES})
        target_include_directories(demo_gpu_rlwe_evaluator_compat PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_compile_definitions(demo_gpu_rlwe_evaluator_compat PRIVATE
            CKKS_MATRIX_HAS_PPMM_BACKEND=1
            CKKS_MATRIX_USE_CUDA_PPMM=1
            CKKS_MATRIX_USE_CUDA_SEAL_NTT=1)
        target_link_libraries(demo_gpu_rlwe_evaluator_compat PRIVATE
            SEAL::seal
            HEXL::hexl
            CUDA::cudart
            CUDA::cublas)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(demo_gpu_rlwe_evaluator_compat PRIVATE OpenMP::OpenMP_CXX)
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_gpu_rlwe_evaluator_compat PRIVATE supc++)
        endif()
        set_target_properties(demo_gpu_rlwe_evaluator_compat PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")

        add_executable(demo_gpu_rlwe_mlwe_decomp
            demo/demo_gpu_rlwe_mlwe_decomp.cpp
            ${CKKS_MATRIX_COMMON_SOURCES})
        target_include_directories(demo_gpu_rlwe_mlwe_decomp PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_compile_definitions(demo_gpu_rlwe_mlwe_decomp PRIVATE
            CKKS_MATRIX_HAS_PPMM_BACKEND=1
            CKKS_MATRIX_USE_CUDA_PPMM=1
            CKKS_MATRIX_USE_CUDA_SEAL_NTT=1)
        target_link_libraries(demo_gpu_rlwe_mlwe_decomp PRIVATE
            SEAL::seal
            HEXL::hexl
            CUDA::cudart
            CUDA::cublas)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(demo_gpu_rlwe_mlwe_decomp PRIVATE OpenMP::OpenMP_CXX)
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_libraries(demo_gpu_rlwe_mlwe_decomp PRIVATE supc++)
        endif()
        set_target_properties(demo_gpu_rlwe_mlwe_decomp PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
    endif()
endif()

add_executable(bench_plain_double_ops
    benchmarks/bench_plain_double_ops.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bench_plain_double_ops PRIVATE -O3 -march=native)
endif()

if(HIPPO_USE_OPENBLAS)
    message(STATUS "OpenBLAS enabled: ${OPENBLAS_LIBRARY}")
else()
    message(STATUS "OpenBLAS disabled; CUDA PP-MM is the only PP-MM backend")
endif()

enable_testing()
if(HIPPO_ENABLE_SEAL_LEGACY)
    add_test(NAME demo_4 COMMAND demo_4)
    add_test(NAME demo_4_MLWE COMMAND demo_4_MLWE)
    add_test(NAME demo_4-CT-PT COMMAND demo_4-CT-PT)
    add_test(NAME demo_rlwe_transpose COMMAND demo_rlwe_transpose)
    add_test(NAME demo_mlwe_transpose COMMAND demo_mlwe_transpose)
    add_test(NAME demo_rlwe_batch_ccmm COMMAND demo_rlwe_batch_ccmm)
    add_test(NAME demo_test_GEMM COMMAND demo_test_GEMM)
endif()
if(HIPPO_ENABLE_CUDA)
    add_test(NAME demo_cuda_ppmm_correctness COMMAND demo_cuda_ppmm_correctness)
    add_test(NAME demo_gpu_ckks_core_correctness COMMAND demo_gpu_ckks_core_correctness)
    add_test(NAME demo_gpu_ckks_evaluator_no_seal_correctness COMMAND demo_gpu_ckks_evaluator_no_seal_correctness)
    if(HIPPO_USE_PHANTOM)
        add_test(NAME demo_phantom_ckks_runtime_no_seal COMMAND demo_phantom_ckks_runtime_no_seal)
    endif()
    if(HIPPO_ENABLE_SEAL_LEGACY)
        add_test(NAME demo_gpu_seal_ntt_compat COMMAND demo_gpu_seal_ntt_compat)
        add_test(NAME demo_gpu_rescale_ntt_compat COMMAND demo_gpu_rescale_ntt_compat)
        add_test(NAME demo_gpu_keyswitch_stage1_compat COMMAND demo_gpu_keyswitch_stage1_compat)
        add_test(NAME demo_gpu_rlwe_evaluator_compat COMMAND demo_gpu_rlwe_evaluator_compat)
        add_test(NAME demo_gpu_rlwe_mlwe_decomp COMMAND demo_gpu_rlwe_mlwe_decomp)
    endif()
endif()
