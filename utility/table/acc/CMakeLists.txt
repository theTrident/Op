cmake_minimum_required(VERSION 2.8.12)
# set project name
set(PKG_NAME lut_500_acc)
project(${PKG_NAME} LANGUAGES CXX)
# set cpp version
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
# find pybind11
find_package(pybind11 REQUIRED)
if(!pybind11_FOUND)
    message(FATAL_ERROR "pybind11 not found!")
endif()

# find OpenMP
find_package(OpenMP REQUIRED)

if(!OPENMP_FOUND)
    message(FATAL_ERROR "openmp not found!")
endif()

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")

add_definitions(-O2)
# file directoried
set(ROOT ./)
set(SRC_DIR ${ROOT}/src)
set(INC_DIR ${ROOT}/include)
# set install path
# add include file
include_directories(${INC_DIR})
# find all source file
aux_source_directory(${SRC_DIR} ALL_SOURCE)
# add source file to pybind
pybind11_add_module(${PKG_NAME} pybind.cc ${ALL_SOURCE})
