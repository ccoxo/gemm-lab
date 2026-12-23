cmake_minimum_required(VERSION 3.16)
project(mini_edge_llm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" OR ANDROID_ABI STREQUAL "arm64-v8a")
    set(MINI_LLM_FLAGS -O3 -march=armv8.2-a+dotprod+fp16+i8mm -Wall -Wextra)
else()
    set(MINI_LLM_FLAGS -O2 -Wall -Wextra)
endif()

add_executable(mini_llm
    src/main.cpp
)
target_include_directories(mini_llm PRIVATE include)
target_compile_options(mini_llm PRIVATE ${MINI_LLM_FLAGS})

add_executable(test_tensor
    tests/test_tensor.cpp
)
target_include_directories(test_tensor PRIVATE include)
target_compile_options(test_tensor PRIVATE ${MINI_LLM_FLAGS})

add_executable(test_ops
    tests/test_ops.cpp
    src/ops/ops_f32.cpp
)
target_include_directories(test_ops PRIVATE include)
target_compile_options(test_ops PRIVATE ${MINI_LLM_FLAGS})

add_executable(test_model
    tests/test_model.cpp
    src/model.cpp
    src/ops/ops_f32.cpp
)
target_include_directories(test_model PRIVATE include)
target_compile_options(test_model PRIVATE ${MINI_LLM_FLAGS})
