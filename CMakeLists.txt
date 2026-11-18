cmake_minimum_required(VERSION 3.20)
project(junqi VERSION 0.1.0 LANGUAGES CXX)

option(JUNQI_PYTHON "Build the NumPy/Python interface" OFF)
option(JUNQI_BENCHMARK "Build the native benchmark" ON)

if(MSVC)
  add_compile_options(/utf-8)
endif()

set(JUNQI_NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src/native")
add_library(junqi STATIC
  ${JUNQI_NATIVE}/engine/board.cpp
  ${JUNQI_NATIVE}/engine/engine.cpp
  ${JUNQI_NATIVE}/engine/observation.cpp
  ${JUNQI_NATIVE}/engine/batch.cpp
)
target_include_directories(junqi PUBLIC ${JUNQI_NATIVE}/include)
target_compile_features(junqi PUBLIC cxx_std_20)
set_target_properties(junqi PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
if(MSVC)
  target_compile_options(junqi PRIVATE /W4)
else()
  target_compile_options(junqi PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(junqi_tests tests/test_engine.cpp)
  target_link_libraries(junqi_tests PRIVATE junqi)
  add_test(NAME junqi_engine COMMAND junqi_tests)
endif()

if(JUNQI_BENCHMARK)
  add_executable(junqi_benchmark utils/benchmarks/benchmark.cpp)
  target_link_libraries(junqi_benchmark PRIVATE junqi)
endif()

if(JUNQI_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
  )
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_junqi ${JUNQI_NATIVE}/bindings/python.cpp)
  target_link_libraries(_junqi PRIVATE junqi)
  install(TARGETS _junqi LIBRARY DESTINATION . RUNTIME DESTINATION .)
  if(BUILD_TESTING)
    if(WIN32)
      set(JUNQI_PATH_SEPARATOR ";")
    else()
      set(JUNQI_PATH_SEPARATOR ":")
    endif()
    foreach(test_script IN ITEMS python replay web)
      add_test(NAME junqi_${test_script}
        COMMAND "${CMAKE_COMMAND}" -E env
          "PYTHONPATH=${CMAKE_SOURCE_DIR}/src${JUNQI_PATH_SEPARATOR}${CMAKE_SOURCE_DIR}${JUNQI_PATH_SEPARATOR}$<TARGET_FILE_DIR:_junqi>"
          "${Python_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_${test_script}.py")
    endforeach()
  endif()
endif()
