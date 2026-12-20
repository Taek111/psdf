cmake_minimum_required(VERSION 3.19)
project(gjk_muli LANGUAGES CXX)
include(FetchContent)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
# Use the pybind11 headers already shipped with the benchmark's PyTorch.
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'include')"
    OUTPUT_VARIABLE TORCH_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT EXISTS "${TORCH_INCLUDE}/pybind11/numpy.h")
    message(FATAL_ERROR "Missing PyTorch pybind11 headers for ${Python3_EXECUTABLE}")
endif()

set(MULI_COMMIT 9b4d4193646c69c03c73a8b4d08999556e31d0de)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(muli
    URL https://codeload.github.com/Sopiro/Muli/tar.gz/${MULI_COMMIT}
    URL_HASH SHA256=d4f1be082bd8341300aa14032db3a9815181e71c349eaf7d5facbcd021d8f691
    SOURCE_SUBDIR no_demo_or_engine)
FetchContent_MakeAvailable(muli)

# Build only the geometry and collision sources, in isolated extension modules.
function(add_query name root)
    Python3_add_library(${name} MODULE WITH_SOABI query.cpp
        ${root}/src/util/math.cpp
        ${root}/src/geometry/geometry.cpp
        ${root}/src/geometry/circle_shape.cpp
        ${root}/src/geometry/polygon_shape.cpp
        ${root}/src/geometry/raycast.cpp
        ${root}/src/collision/collision.cpp
        ${root}/src/collision/simplex.cpp
        ${root}/src/collision/polytope.cpp)
    target_include_directories(${name} PRIVATE "${TORCH_INCLUDE}" "${root}/include")
    target_compile_features(${name} PRIVATE cxx_std_20)
    target_compile_definitions(${name} PRIVATE MODULE_NAME=${name} MULI_COMMIT="${MULI_COMMIT}")
    set_target_properties(${name} PROPERTIES CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../models")
endfunction()

add_query(_gjk_muli32 "${muli_SOURCE_DIR}")
set(fp64_dir "${CMAKE_CURRENT_BINARY_DIR}/muli_fp64")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS prepare_fp64.py)
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_fp64.py"
    "${muli_SOURCE_DIR}" "${fp64_dir}" COMMAND_ERROR_IS_FATAL ANY)
add_query(_gjk_muli64 "${fp64_dir}")
