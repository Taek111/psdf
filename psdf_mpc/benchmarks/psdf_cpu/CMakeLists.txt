cmake_minimum_required(VERSION 3.19)
project(psdf_cpu LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'include')"
    OUTPUT_VARIABLE TORCH_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT EXISTS "${TORCH_INCLUDE}/pybind11/numpy.h")
    message(FATAL_ERROR "Expected pybind11 headers in the selected Python's PyTorch installation")
endif()
Python3_add_library(_psdf_cpu MODULE WITH_SOABI query.cpp)
target_include_directories(_psdf_cpu PRIVATE "${TORCH_INCLUDE}")
target_compile_features(_psdf_cpu PRIVATE cxx_std_20)
# Preserve exact comparisons and explicit rounding in the witness reductions.
target_compile_options(_psdf_cpu PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
set_target_properties(_psdf_cpu PROPERTIES CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../models")
