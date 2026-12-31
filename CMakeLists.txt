cmake_minimum_required(VERSION 3.20)
project(TinLab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(metal_core STATIC
    src/metal_impl.cpp
)

target_include_directories(metal_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/metal-cpp
)

target_compile_options(metal_core PRIVATE
    -Wall
    -Wextra
)

target_link_libraries(metal_core PUBLIC
    "-framework Metal"
    "-framework Foundation"
    "-framework QuartzCore"
)

add_executable(test_shared_arena
    tests/test_shared_arena.cpp
)
target_link_libraries(test_shared_arena PRIVATE metal_core)