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

add_executable(test_particles
    tests/test_particles.cpp
)
target_link_libraries(test_particles PRIVATE metal_core)
target_compile_definitions(test_particles PRIVATE
    TINLAB_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

add_executable(test_rigid_body tests/test_rigid_body.cpp)
target_link_libraries(test_rigid_body PRIVATE metal_core)
target_compile_definitions(test_rigid_body PRIVATE
    TINLAB_SHADER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/shaders/rigid_body.metal"
    TINLAB_INCLUDE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/include"
)
add_test(NAME rigid_body COMMAND test_rigid_body)

# testing stuff
enable_testing()
add_test(NAME shared_arena COMMAND test_shared_arena)
add_test(NAME particles COMMAND test_particles)

