# GPUEnsemble engine. Builds on the ggml that llama.cpp carries at the tag in LLAMA_CPP_TAG: point
# GPUE_LLAMA_CPP_DIR at a checkout of that tag (the engine itself only uses its ggml; llama.cpp is linked into the comparison tool).
cmake_minimum_required(VERSION 3.20)
project(gpuensemble-engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(GPUE_LLAMA_CPP_DIR "" CACHE PATH "checkout of llama.cpp at the tag in LLAMA_CPP_TAG")
option(GPUE_BUILD_COMPARE "build gpue-compare, which checks the engine against llama.cpp" ON)
option(GPUE_BUILD_SERVER "build gpue-server (needs GPUE_BUILD_COMPARE: it uses llama.cpp's tokenizer and chat templates)" ON)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/LLAMA_CPP_TAG" GPUE_LLAMA_CPP_TAG LIMIT_COUNT 1)
if (NOT GPUE_LLAMA_CPP_DIR OR NOT EXISTS "${GPUE_LLAMA_CPP_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "set -DGPUE_LLAMA_CPP_DIR=<llama.cpp checkout at ${GPUE_LLAMA_CPP_TAG}> "
                        "(git clone --depth 1 --branch ${GPUE_LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp)")
endif()

set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
if (GPUE_BUILD_COMPARE)
    foreach (opt LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TOOLS LLAMA_BUILD_SERVER LLAMA_CURL LLAMA_OPENSSL)
        set(${opt} OFF CACHE BOOL "" FORCE)
    endforeach()
    # llama.cpp's common library (chat templates, their parsers) and its copy of cpp-httplib, for gpue-server
    set(LLAMA_BUILD_COMMON ${GPUE_BUILD_SERVER} CACHE BOOL "" FORCE)
    add_subdirectory("${GPUE_LLAMA_CPP_DIR}" llama.cpp EXCLUDE_FROM_ALL)
else()
    add_subdirectory("${GPUE_LLAMA_CPP_DIR}/ggml" ggml EXCLUDE_FROM_ALL)
endif()

# Newer llama.cpp: ggml's CUDA backend includes <nvml.h> (when it runs it loads the NVML library to ask for a
# card's brand; nothing of NVML is linked). The full CUDA Toolkit has that header; the redistributable CUDA
# packages do not. Where the toolkit in use has none, the few declarations come from compat/nvml.
if (TARGET ggml-cuda AND EXISTS "${GPUE_LLAMA_CPP_DIR}/ggml/src/ggml-cuda/ggml-cuda.cu")
    file(STRINGS "${GPUE_LLAMA_CPP_DIR}/ggml/src/ggml-cuda/ggml-cuda.cu" GPUE_CUDA_USES_NVML REGEX "#include <nvml.h>")
    if (GPUE_CUDA_USES_NVML)
        find_package(CUDAToolkit QUIET)
        find_file(GPUE_NVML_HEADER nvml.h PATHS ${CUDAToolkit_INCLUDE_DIRS} NO_DEFAULT_PATH)
        if (NOT GPUE_NVML_HEADER)
            message(STATUS "gpue: the CUDA toolkit has no nvml.h, using engine/compat/nvml/nvml.h")
            target_include_directories(ggml-cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compat/nvml")
        endif()
    endif()
endif()

add_library(gpue STATIC src/model.cpp src/forward.cpp src/split.cpp)
target_include_directories(gpue PUBLIC src)
find_package(Threads REQUIRED)
target_link_libraries(gpue PUBLIC ggml ggml-cpu Threads::Threads)
if (MSVC)
    target_compile_options(gpue PRIVATE /W3 /utf-8)
else()
    target_compile_options(gpue PRIVATE -Wall -Wextra)
endif()

# one attention step on each device with the same inputs (no model needed), see the file's head
add_executable(gpue-attention-check tools/attention-check.cpp)
target_link_libraries(gpue-attention-check PRIVATE ggml)
if (MSVC)
    target_compile_options(gpue-attention-check PRIVATE /utf-8)
endif()

# the hyper-connection mix alone on each device against the exact numbers, and its time (see the file's head)
add_executable(gpue-hc-mix-check tools/hc-mix-check.cpp)
target_link_libraries(gpue-hc-mix-check PRIVATE ggml)
if (MSVC)
    target_compile_options(gpue-hc-mix-check PRIVATE /utf-8)
endif()

# an experiment: a small load now and then on a card, from a process of its own (see the file's head)
add_executable(gpue-kick tools/kick.cpp)
target_link_libraries(gpue-kick PRIVATE ggml Threads::Threads)
if (MSVC)
    target_compile_options(gpue-kick PRIVATE /utf-8)
endif()

# the CPU's part of a generated token alone: the experts kept in RAM, with made-up weights (see the file's head)
add_executable(gpue-expert-bench tools/expert-bench.cpp)
target_link_libraries(gpue-expert-bench PRIVATE gpue)
if (MSVC)
    target_compile_options(gpue-expert-bench PRIVATE /utf-8)
endif()

if (GPUE_BUILD_COMPARE)
    add_executable(gpue-compare tools/compare.cpp)
    target_link_libraries(gpue-compare PRIVATE gpue llama)
    if (MSVC)
        target_compile_options(gpue-compare PRIVATE /utf-8)
    endif()
endif()

if (GPUE_BUILD_COMPARE AND GPUE_BUILD_SERVER)
    add_executable(gpue-server tools/server.cpp)
    target_link_libraries(gpue-server PRIVATE gpue llama-common llama cpp-httplib)
    target_include_directories(gpue-server PRIVATE "${GPUE_LLAMA_CPP_DIR}/vendor/cpp-httplib")
    # llama.cpp changed two things gpue-server uses from its chat code between b12375 (the engine's base until
    # GPUEnsemble 0.1.6) and b13263 (a prompt part says whether it is input through a function; the tool
    # choice is parsed from the request's JSON with the tools). The engine is built and released with the tag
    # in LLAMA_CPP_TAG; this lets it be built against the older base too, to compare the two.
    file(STRINGS "${GPUE_LLAMA_CPP_DIR}/common/chat.h" GPUE_CHAT_PART_FN REGEX "bool is_input\\(\\) const")
    file(STRINGS "${GPUE_LLAMA_CPP_DIR}/common/chat.h" GPUE_CHAT_CHOICE_JSON
         REGEX "common_chat_tool_choice_parse_oaicompat\\(const common_json")
    if (GPUE_CHAT_PART_FN)
        target_compile_definitions(gpue-server PRIVATE GPUE_CHAT_PART_FN=1)
    endif()
    if (GPUE_CHAT_CHOICE_JSON)
        target_compile_definitions(gpue-server PRIVATE GPUE_CHAT_CHOICE_JSON=1)
    endif()
    if (MSVC)
        target_compile_options(gpue-server PRIVATE /utf-8 /bigobj)
    endif()
endif()
