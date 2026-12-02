cmake_minimum_required(VERSION 3.20)
project(junqi VERSION 0.1.0 LANGUAGES CXX)

option(JUNQI_PYTHON "Build the NumPy/Python interface" OFF)
option(JUNQI_BENCHMARK "Build the native benchmark" ON)

if(MSVC)
  add_compile_options(/utf-8)
endif()

set(JUNQI_NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src/native")
add_library(junqi_four_dark STATIC
  ${JUNQI_NATIVE}/engine/four_dark/board.cpp
  ${JUNQI_NATIVE}/engine/four_dark/engine.cpp
  ${JUNQI_NATIVE}/engine/four_dark/observation.cpp
  ${JUNQI_NATIVE}/engine/four_dark/batch.cpp
)
add_library(junqi_two_dark STATIC
  ${JUNQI_NATIVE}/engine/two_dark/board.cpp
  ${JUNQI_NATIVE}/engine/two_dark/state.cpp
  ${JUNQI_NATIVE}/engine/two_dark/setup_validator.cpp
  ${JUNQI_NATIVE}/engine/two_dark/setup_generator.cpp
  ${JUNQI_NATIVE}/engine/two_dark/move_generator.cpp
  ${JUNQI_NATIVE}/engine/two_dark/combat_resolver.cpp
  ${JUNQI_NATIVE}/engine/two_dark/observation.cpp
  ${JUNQI_NATIVE}/engine/two_dark/environment.cpp
)

foreach(engine IN ITEMS junqi_four_dark junqi_two_dark)
  target_include_directories(${engine} PUBLIC ${JUNQI_NATIVE})
  target_compile_features(${engine} PUBLIC cxx_std_20)
  set_target_properties(${engine} PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${engine} PRIVATE /W4)
  else()
    target_compile_options(${engine} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endforeach()

include(CTest)
if(BUILD_TESTING)
  add_executable(junqi_tests tests/test_engine.cpp)
  target_link_libraries(junqi_tests PRIVATE junqi_four_dark)
  add_test(NAME junqi_engine COMMAND junqi_tests)
  add_executable(junqi_two_tests tests/test_two_dark.cpp)
  target_link_libraries(junqi_two_tests PRIVATE junqi_two_dark)
  add_test(NAME junqi_two_engine COMMAND junqi_two_tests)
endif()

if(JUNQI_BENCHMARK)
  add_executable(junqi_benchmark utils/benchmarks/benchmark.cpp)
  target_link_libraries(junqi_benchmark PRIVATE junqi_four_dark)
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
  foreach(variant IN ITEMS four_dark two_dark)
    set(engine junqi_${variant})
    pybind11_add_module(${engine}_python ${JUNQI_NATIVE}/engine/${variant}/bindings.cpp)
    target_link_libraries(${engine}_python PRIVATE ${engine})
    # 扩展与静态库使用相同的文件主名，Windows 的导入库使用独立名称。
    set_target_properties(${engine}_python PROPERTIES
      OUTPUT_NAME ${engine}
      ARCHIVE_OUTPUT_NAME ${engine}_python
    )
    install(TARGETS ${engine}_python LIBRARY DESTINATION . RUNTIME DESTINATION .)
  endforeach()
  if(BUILD_TESTING)
    if(WIN32)
      set(JUNQI_PATH_SEPARATOR ";")
    else()
      set(JUNQI_PATH_SEPARATOR ":")
    endif()
    foreach(test_script IN ITEMS python replay web two_dark)
      add_test(NAME junqi_${test_script}
        COMMAND "${CMAKE_COMMAND}" -E env
          "PYTHONPATH=${CMAKE_SOURCE_DIR}/src${JUNQI_PATH_SEPARATOR}${CMAKE_SOURCE_DIR}${JUNQI_PATH_SEPARATOR}$<TARGET_FILE_DIR:junqi_four_dark_python>"
          "${Python_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_${test_script}.py")
    endforeach()
  endif()
endif()
