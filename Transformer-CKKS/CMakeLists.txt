cmake_minimum_required(VERSION 3.16)

project(hippo_transformer_ckks LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HIPPO_ENABLE_CUDA "Enable Hippo CUDA acceleration" ON)
option(HIPPO_ENABLE_NVTX "Enable NVTX ranges for Nsight Systems profiling" ON)
set(HIPPO_USE_OPENBLAS OFF CACHE BOOL
    "Removed: Hippo-GPU Transformer builds use CUDA/cuBLAS, not CPU OpenBLAS" FORCE)
set(HIPPO_CUDA_ARCHITECTURES "90" CACHE STRING
    "CUDA architectures for Hippo GPU kernels; 90 matches H800/H100 Hopper GPUs")
if(HIPPO_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "Hippo CUDA PP-MM enabled, architectures=${HIPPO_CUDA_ARCHITECTURES}")
endif()
set(HIPPO_HAS_NVTX OFF)
set(HIPPO_NVTX_USE_LEGACY OFF)
if(HIPPO_ENABLE_CUDA AND HIPPO_ENABLE_NVTX)
    include(CheckIncludeFileCXX)
    set(_HIPPO_SAVED_CMAKE_REQUIRED_INCLUDES "${CMAKE_REQUIRED_INCLUDES}")
    set(CMAKE_REQUIRED_INCLUDES "${CUDAToolkit_INCLUDE_DIRS}")
    check_include_file_cxx("nvtx3/nvToolsExt.h" HIPPO_HAS_NVTX3_HEADER)
    set(CMAKE_REQUIRED_INCLUDES "${_HIPPO_SAVED_CMAKE_REQUIRED_INCLUDES}")
    unset(_HIPPO_SAVED_CMAKE_REQUIRED_INCLUDES)

    if(HIPPO_HAS_NVTX3_HEADER)
        set(HIPPO_HAS_NVTX ON)
        message(STATUS "NVTX profiling ranges enabled: header-only NVTX3")
    else()
        find_library(HIPPO_NVTOOLSEXT_LIBRARY
            NAMES nvToolsExt
            PATHS
                "${CUDAToolkit_LIBRARY_DIR}"
                "${CUDAToolkit_TARGET_DIR}/lib"
                "${CUDAToolkit_TARGET_DIR}/lib64"
            NO_DEFAULT_PATH)
        if(HIPPO_NVTOOLSEXT_LIBRARY)
            set(HIPPO_HAS_NVTX ON)
            set(HIPPO_NVTX_USE_LEGACY ON)
            message(STATUS "NVTX profiling ranges enabled: ${HIPPO_NVTOOLSEXT_LIBRARY}")
        else()
            message(WARNING "HIPPO_ENABLE_NVTX=ON but NVTX3 headers/libnvToolsExt were not found; NVTX ranges disabled")
        endif()
    endif()
endif()
set(HIPPO_PHANTOM_FHE_ROOT "/root/phantom-fhe-main" CACHE PATH
    "PhantomFHE source or install root for later CKKS evaluator GPU prototyping")
option(HIPPO_ENABLE_PHANTOM "Enable PhantomFHE as the no-SEAL CKKS runtime/key source" ON)
if(HIPPO_ENABLE_PHANTOM)
    if(NOT HIPPO_ENABLE_CUDA)
        message(FATAL_ERROR "HIPPO_ENABLE_PHANTOM requires HIPPO_ENABLE_CUDA=ON")
    endif()
    if(EXISTS "${HIPPO_PHANTOM_FHE_ROOT}/CMakeLists.txt")
        set(PHANTOM_ENABLE_EXAMPLE OFF CACHE BOOL "Build PhantomFHE examples" FORCE)
        set(PHANTOM_ENABLE_BENCH OFF CACHE BOOL "Build PhantomFHE benchmarks" FORCE)
        set(PHANTOM_ENABLE_TEST OFF CACHE BOOL "Build PhantomFHE tests" FORCE)
        set(PHANTOM_ENABLE_PYTHON_BINDING OFF CACHE BOOL "Build PhantomFHE python binding" FORCE)
        set(PHANTOM_USE_CUDA_PTX ON CACHE BOOL "Enable Phantom CUDA PTX" FORCE)
        include_directories(BEFORE "${HIPPO_PHANTOM_FHE_ROOT}/include")
        add_subdirectory(
            "${HIPPO_PHANTOM_FHE_ROOT}"
            "${CMAKE_CURRENT_BINARY_DIR}/phantom-fhe")
        target_include_directories(Phantom PUBLIC "${HIPPO_PHANTOM_FHE_ROOT}/include")
        set_target_properties(Phantom PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
        set(HIPPO_PHANTOM_TARGET Phantom)
        set(HIPPO_PHANTOM_INCLUDE_DIR "${HIPPO_PHANTOM_FHE_ROOT}/include")
        message(STATUS "PhantomFHE source runtime enabled: ${HIPPO_PHANTOM_FHE_ROOT}")
    else()
        find_path(PHANTOM_FHE_INCLUDE_DIR
            NAMES phantom.h
            PATHS "${HIPPO_PHANTOM_FHE_ROOT}/include"
            NO_DEFAULT_PATH)
        find_library(PHANTOM_FHE_LIBRARY
            NAMES Phantom
            PATHS
                "${HIPPO_PHANTOM_FHE_ROOT}/build/lib"
                "${HIPPO_PHANTOM_FHE_ROOT}/build/release/lib"
                "${HIPPO_PHANTOM_FHE_ROOT}/lib"
            NO_DEFAULT_PATH)
        if(NOT PHANTOM_FHE_INCLUDE_DIR)
            message(FATAL_ERROR "PhantomFHE headers not found below ${HIPPO_PHANTOM_FHE_ROOT}/include")
        endif()
        if(NOT PHANTOM_FHE_LIBRARY)
            message(FATAL_ERROR
                "PhantomFHE library not found. Build it first under ${HIPPO_PHANTOM_FHE_ROOT}/build, "
                "then reconfigure with HIPPO_ENABLE_PHANTOM=ON.")
        endif()
        add_library(PhantomFHE::Phantom SHARED IMPORTED)
        set_target_properties(PhantomFHE::Phantom PROPERTIES
            IMPORTED_LOCATION "${PHANTOM_FHE_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${PHANTOM_FHE_INCLUDE_DIR}")
        set(HIPPO_PHANTOM_TARGET PhantomFHE::Phantom)
        set(HIPPO_PHANTOM_INCLUDE_DIR "${PHANTOM_FHE_INCLUDE_DIR}")
        message(STATUS "PhantomFHE detected: ${PHANTOM_FHE_LIBRARY}")
    endif()
endif()

get_filename_component(HIPPO_DEFAULT_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(PROJECT_R_ROOT "${HIPPO_DEFAULT_ROOT}" CACHE PATH "Hippo root")

if(NOT HIPPO_ENABLE_CUDA)
    message(FATAL_ERROR "Hippo-GPU no-SEAL Transformer build requires HIPPO_ENABLE_CUDA=ON")
endif()
message(STATUS "SEAL/HEXL compatibility removed; configuring Transformer no-SEAL targets only")

find_package(OpenMP)
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)

set(TRANSFORMER_CKKS_BLAS_BACKEND "NONE")
message(STATUS "BLAS backend: disabled; CUDA/cuBLAS is required")

set(CKKS_MATRIX_SRC_DIR "${PROJECT_R_ROOT}/CKKS-Matrix/src")
if(HIPPO_ENABLE_CUDA)
    set(CKKS_MATRIX_CUDA_SOURCES
        "${CKKS_MATRIX_SRC_DIR}/cuda_ppmm.cu"
        "${CKKS_MATRIX_SRC_DIR}/gpu_ckks_core.cu")
    set(CKKS_MATRIX_CUDA_NO_SEAL_CPP_SOURCES
        "${CKKS_MATRIX_SRC_DIR}/gpu_ckks_backend.cpp"
        "${CKKS_MATRIX_SRC_DIR}/gpu_ckks_context.cpp"
        "${CKKS_MATRIX_SRC_DIR}/gpu_mlwe_pipeline.cpp"
        "${CKKS_MATRIX_SRC_DIR}/native_gpu_ckks_backend.cpp")
endif()
set(CKKS_MATRIX_LIGHT_SOURCES
    "${CKKS_MATRIX_SRC_DIR}/matrix.cpp"
    "${CKKS_MATRIX_SRC_DIR}/timing.cpp")
set(CKKS_MATRIX_NO_SEAL_PHANTOM_SOURCES)
if(HIPPO_ENABLE_PHANTOM)
    list(APPEND CKKS_MATRIX_NO_SEAL_PHANTOM_SOURCES
        "${CKKS_MATRIX_SRC_DIR}/phantom_ckks_runtime.cu"
        "${CKKS_MATRIX_SRC_DIR}/phantom_gpu_ckks_backend.cu")
endif()

option(TRANSFORMER_CKKS_USE_EZPC_SCI "Enable EzPC/SCI two-party support" ON)
set(TRANSFORMER_CKKS_SOFTMAX_COMPILE_ARCH "" CACHE STRING
    "Optional -march override for the softmax_euston target")
set(EZPC_ROOT "${PROJECT_R_ROOT}/EzPC" CACHE PATH "EzPC root")
option(TRANSFORMER_CKKS_USE_VOLE_OT "Use Ferret/SilentOT-backed EzPC SCI" OFF)
if(TRANSFORMER_CKKS_USE_EZPC_SCI)
    if(TRANSFORMER_CKKS_USE_VOLE_OT)
        set(TRANSFORMER_CKKS_DEFAULT_SCI_INSTALL_PREFIX "${EZPC_ROOT}/SCI/build-ferret/install")
    else()
        set(TRANSFORMER_CKKS_DEFAULT_SCI_INSTALL_PREFIX "${EZPC_ROOT}/SCI/build/install")
    endif()
    set(SCI_INSTALL_PREFIX "${TRANSFORMER_CKKS_DEFAULT_SCI_INSTALL_PREFIX}" CACHE PATH "SCI install prefix")
    set(SCI_INCLUDE_DIR "${SCI_INSTALL_PREFIX}/include")
    set(SCI_LIBRARY_DIR "${SCI_INSTALL_PREFIX}/lib")

    set(SCI_LIBRARY_NAMES
        SCI-OT
        SCI-BuildingBlocks
        SCI-LinearOT
        SCI-GC
        SCI-Math
        SCI-FloatingPoint)

    foreach(sci_lib_name IN LISTS SCI_LIBRARY_NAMES)
        set(sci_lib_path "${SCI_LIBRARY_DIR}/lib${sci_lib_name}.a")
        if(NOT EXISTS "${sci_lib_path}")
            message(FATAL_ERROR "EzPC SCI library not found: ${sci_lib_path}")
        endif()
        add_library(EzPC::${sci_lib_name} STATIC IMPORTED GLOBAL)
        set_target_properties(EzPC::${sci_lib_name} PROPERTIES
            IMPORTED_LOCATION "${sci_lib_path}"
            INTERFACE_INCLUDE_DIRECTORIES "${SCI_INCLUDE_DIR}")
    endforeach()
endif()

function(configure_transformer_demo target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CKKS_MATRIX_SRC_DIR}")

    target_compile_definitions(${target_name} PRIVATE
        HIPPO_ENABLE_PHANTOM=$<BOOL:${HIPPO_ENABLE_PHANTOM}>
        HIPPO_ENABLE_NVTX=$<BOOL:${HIPPO_HAS_NVTX}>
        HIPPO_NVTX_USE_LEGACY=$<BOOL:${HIPPO_NVTX_USE_LEGACY}>)

    if(HIPPO_ENABLE_CUDA)
        target_compile_definitions(${target_name} PRIVATE
            CKKS_MATRIX_HAS_PPMM_BACKEND=1)
    endif()
    if(HIPPO_ENABLE_CUDA)
        target_compile_definitions(${target_name} PRIVATE
            CKKS_MATRIX_USE_CUDA_PPMM=1)
    endif()
    if(TRANSFORMER_CKKS_USE_EZPC_SCI)
        target_include_directories(${target_name} PRIVATE
            "${EZPC_ROOT}/emp_build/emp-ot"
            "${EZPC_ROOT}/emp_build/emp-tool")
        target_compile_definitions(${target_name} PRIVATE
            TRANSFORMER_CKKS_USE_EZPC_SCI=1)
        if(TRANSFORMER_CKKS_USE_VOLE_OT)
            target_compile_definitions(${target_name} PRIVATE USE_VOLE=1)
        else()
            target_compile_definitions(${target_name} PRIVATE USE_VOLE=0)
        endif()
    else()
        target_compile_definitions(${target_name} PRIVATE
            TRANSFORMER_CKKS_USE_EZPC_SCI=0
            USE_VOLE=0)
    endif()

    target_link_libraries(${target_name} PRIVATE
        OpenSSL::SSL
        OpenSSL::Crypto
        gmp
        Threads::Threads)

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_libraries(${target_name} PRIVATE supc++)
    endif()

    if(HIPPO_ENABLE_CUDA)
        target_link_libraries(${target_name} PRIVATE
            CUDA::cudart
            CUDA::cublas)
        if(HIPPO_NVTX_USE_LEGACY AND HIPPO_NVTOOLSEXT_LIBRARY)
            target_link_libraries(${target_name} PRIVATE
                "${HIPPO_NVTOOLSEXT_LIBRARY}")
        endif()
        set_target_properties(${target_name} PROPERTIES
            CUDA_ARCHITECTURES "${HIPPO_CUDA_ARCHITECTURES}")
    endif()

    if(HIPPO_ENABLE_PHANTOM)
        target_include_directories(${target_name} PRIVATE
            "${HIPPO_PHANTOM_INCLUDE_DIR}")
        target_link_libraries(${target_name} PRIVATE
            ${HIPPO_PHANTOM_TARGET})
    endif()

    if(TRANSFORMER_CKKS_USE_EZPC_SCI)
        target_link_libraries(${target_name} PRIVATE
            EzPC::SCI-OT
            EzPC::SCI-BuildingBlocks
            EzPC::SCI-LinearOT
            EzPC::SCI-GC
            EzPC::SCI-Math
            EzPC::SCI-FloatingPoint)
    endif()

    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-maes>
        $<$<COMPILE_LANGUAGE:CXX>:-mrdseed>
        $<$<COMPILE_LANGUAGE:CXX>:-msse4.1>
        $<$<COMPILE_LANGUAGE:CXX>:-mavx>
        $<$<COMPILE_LANGUAGE:CXX>:-mavx2>
        $<$<COMPILE_LANGUAGE:CXX>:-faligned-new>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-declarations>)

    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target_name} PRIVATE OpenMP::OpenMP_CXX)
    endif()
endfunction()

set(TRANSFORMER_CKKS_NO_SEAL_RUNTIME_SOURCES
    src/linear/linear_QKV_runtime.cpp
    src/linear/attention_head_runtime.cpp
    src/linear/linear_fc1_runtime.cpp
    src/linear/linear_fc2_runtime.cpp
    src/linear/linear_score_runtime.cpp
    src/linear/multi_head_attention_runtime.cpp
    src/nolinear/gelu_moai_runtime.cpp
    src/nolinear/layernorm_euston_runtime.cpp
    src/nolinear/softmax_euston_runtime.cpp
    "${CKKS_MATRIX_SRC_DIR}/gpu_ckks_backend.cpp"
    "${CKKS_MATRIX_SRC_DIR}/gpu_ckks_context.cpp"
    "${CKKS_MATRIX_SRC_DIR}/native_gpu_ckks_backend.cpp"
    "${CKKS_MATRIX_SRC_DIR}/gpu_mlwe_pipeline.cpp"
    "${CKKS_MATRIX_SRC_DIR}/cuda_ppmm.cu"
    "${CKKS_MATRIX_SRC_DIR}/gpu_ckks_core.cu"
    "${CKKS_MATRIX_SRC_DIR}/modular_arith.cpp"
    ${CKKS_MATRIX_NO_SEAL_PHANTOM_SOURCES}
    ${CKKS_MATRIX_LIGHT_SOURCES})

add_library(transformer_ckks_no_seal_runtime STATIC
    ${TRANSFORMER_CKKS_NO_SEAL_RUNTIME_SOURCES})
configure_transformer_demo(transformer_ckks_no_seal_runtime)
target_compile_definitions(transformer_ckks_no_seal_runtime PRIVATE
    CKKS_MATRIX_USE_CUDA_NATIVE_NTT=1)

add_executable(demo_encoder_24layer
    demo/demo_encoder_24layer.cpp)
configure_transformer_demo(demo_encoder_24layer)
target_compile_definitions(demo_encoder_24layer PRIVATE
    CKKS_MATRIX_USE_CUDA_NATIVE_NTT=1)
target_link_libraries(demo_encoder_24layer PRIVATE
    transformer_ckks_no_seal_runtime)

add_executable(demo_no_seal_linear_modpack_correctness
    demo/demo_no_seal_linear_modpack_correctness.cpp)
configure_transformer_demo(demo_no_seal_linear_modpack_correctness)
target_compile_definitions(demo_no_seal_linear_modpack_correctness PRIVATE
    CKKS_MATRIX_USE_CUDA_NATIVE_NTT=1)
target_link_libraries(demo_no_seal_linear_modpack_correctness PRIVATE
    transformer_ckks_no_seal_runtime)

function(add_transformer_no_seal_operator_demo target_name operator_kind)
    add_executable(${target_name}
        demo/demo_no_seal_operator_smoke.cpp)
    configure_transformer_demo(${target_name})
    target_compile_definitions(${target_name} PRIVATE
        CKKS_MATRIX_USE_CUDA_NATIVE_NTT=1
        HIPPO_NO_SEAL_OPERATOR_KIND=${operator_kind})
    target_link_libraries(${target_name} PRIVATE
        transformer_ckks_no_seal_runtime)
endfunction()

add_transformer_no_seal_operator_demo(demo_no_seal_linear_qkv 1)
add_transformer_no_seal_operator_demo(demo_no_seal_linear_fc1 2)
add_transformer_no_seal_operator_demo(demo_no_seal_linear_fc2 3)
add_transformer_no_seal_operator_demo(demo_no_seal_linear_score 4)
add_transformer_no_seal_operator_demo(demo_no_seal_attention_head 5)
add_transformer_no_seal_operator_demo(demo_no_seal_multi_head_attention 6)
add_transformer_no_seal_operator_demo(demo_no_seal_softmax_euston 7)
add_transformer_no_seal_operator_demo(demo_no_seal_layernorm_euston 8)
add_transformer_no_seal_operator_demo(demo_no_seal_gelu_moai 9)
