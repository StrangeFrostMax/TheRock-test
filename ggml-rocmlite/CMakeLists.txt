if (DEFINED ENV{ROCM_PATH})
    set(ROCM_PATH $ENV{ROCM_PATH})
elseif (DEFINED ENV{HIP_PATH})
    set(ROCM_PATH $ENV{HIP_PATH})
elseif (EXISTS /opt/rocm)
    set(ROCM_PATH /opt/rocm)
else()
    set(ROCM_PATH /usr)
endif()

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

if (NOT GGML_ROCMLITE_ARCH)
    set(GGML_ROCMLITE_ARCH "gfx1031" CACHE STRING "RocmLite GPU target architecture")
endif()
if (NOT GPU_TARGETS)
    set(GPU_TARGETS ${GGML_ROCMLITE_ARCH})
endif()

find_package(hip REQUIRED)

option(GGML_ROCMLITE_HIPBLASLT "Use patched hipBLASLt (TensileLite gfx1031 library) for F16/F32 matmuls" ON)
set(GGML_ROCMLITE_HIPBLASLT_ROOT "C:/Users/rr/Desktop/hipblaslt-rocmlite-build" CACHE PATH "Patched hipBLASLt build directory (hipblaslt.lib + hipblaslt.dll)")
set(GGML_ROCMLITE_HIPBLASLT_INCLUDE_DIR "C:/Users/rr/Desktop/rocm-libs-sparse/projects/hipblaslt/library/include" CACHE PATH "hipBLASLt headers")
set(GGML_ROCMLITE_TENSILE_LIBPATH "C:/Users/rr/Desktop/hipblaslt-rocmlite-devlib/gfx1031/library/gfx1031" CACHE PATH "Generated gfx1031 TensileLite device library directory")

message(STATUS "RocmLite backend: ROCm/HIP at ${ROCM_PATH}, target ${GPU_TARGETS}")

# Device kernels are compiled as HIP (clang++ -x hip --offload-arch=<target>).
add_library(ggml-rocmlite-kernels OBJECT
    rocmlite-kernels.cpp
)
target_include_directories(ggml-rocmlite-kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/rocmlite
)
target_link_libraries(ggml-rocmlite-kernels PRIVATE hip::device)
if (EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
    target_compile_options(ggml-rocmlite-kernels PRIVATE
        "--rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
endif()

# Host side of the backend.
ggml_add_backend_library(ggml-rocmlite
    ggml-rocmlite.cpp
    $<TARGET_OBJECTS:ggml-rocmlite-kernels>
)
target_include_directories(ggml-rocmlite PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(ggml-rocmlite PRIVATE hip::host)

if (GGML_ROCMLITE_HIPBLASLT)
    find_library(RL_HIPBLASLT_LIBRARY NAMES hipblaslt PATHS "${GGML_ROCMLITE_HIPBLASLT_ROOT}" NO_DEFAULT_PATH)
    if (RL_HIPBLASLT_LIBRARY AND EXISTS "${GGML_ROCMLITE_HIPBLASLT_INCLUDE_DIR}/hipblaslt/hipblaslt.h")
        target_sources(ggml-rocmlite PRIVATE rocmlite-hipblaslt.cpp)
        target_include_directories(ggml-rocmlite PRIVATE
            "${GGML_ROCMLITE_HIPBLASLT_INCLUDE_DIR}"
            "${GGML_ROCMLITE_HIPBLASLT_ROOT}/library/include"
        )
        target_compile_definitions(ggml-rocmlite PRIVATE
            RL_HAVE_HIPBLASLT=1
            "RL_HIPBLASLT_TENSILE_LIBPATH=\"${GGML_ROCMLITE_TENSILE_LIBPATH}\""
        )
        # Deliberately no import-library link: rocmlite-hipblaslt.cpp loads our
        # patched hipblaslt.dll at runtime (after setting
        # HIPBLASLT_TENSILE_LIBPATH) so the system hipBLASLt is never used.
        message(STATUS "RocmLite backend: hipBLASLt enabled (runtime-loaded patched hipblaslt.dll, libpath ${GGML_ROCMLITE_TENSILE_LIBPATH})")
    else()
        message(WARNING "GGML_ROCMLITE_HIPBLASLT=ON but hipBLASLt lib/header not found; F16/F32 matmul stays on CPU fallback")
    endif()
endif()

# Standalone microbenchmark + accuracy check for the RocmLite kernels.
add_executable(rocmlite-bench
    rocmlite-bench.cpp
    $<TARGET_OBJECTS:ggml-rocmlite-kernels>
)
target_include_directories(rocmlite-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/rocmlite
)
target_link_libraries(rocmlite-bench PRIVATE hip::host)
set_target_properties(rocmlite-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
target_compile_definitions(ggml-rocmlite PRIVATE HIP_API_PER_THREAD_DEFAULT_STREAM=1)
