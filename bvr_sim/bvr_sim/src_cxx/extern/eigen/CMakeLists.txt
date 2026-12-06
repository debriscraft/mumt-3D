# Placeholder CMake project for Eigen 3 header-only library.
#
# Why this file exists: upstream bvr_sim pulls Eigen in as a git submodule
# (bvr_sim/src_cxx/extern/eigen -> gitlab.com/libeigen/eigen). The gitlab source
# is unreachable from this host (502 via the tunnel proxy, SSL handshake timeout
# when bypassing it), so Eigen 3.4 headers are installed from conda-forge into
# the Python environment instead, and this wrapper only exposes them as the
# `Eigen3::Eigen` INTERFACE target that bvr_sim/src_cxx links against.
#
# Override the header location at configure time if the environment moves:
#   cmake -DEIGEN3_INCLUDE_DIR=/path/to/include/eigen3 ...
set(EIGEN3_INCLUDE_DIR "$ENV{EIGEN3_INCLUDE_DIR}" CACHE PATH "Eigen3 include directory")

if(NOT EIGEN3_INCLUDE_DIR)
    set(EIGEN3_INCLUDE_DIR
        "C:/ProgramData/anaconda3/envs/bvr/Library/include/eigen3"
        CACHE PATH "Eigen3 include directory" FORCE)
endif()

if(NOT EXISTS "${EIGEN3_INCLUDE_DIR}/Eigen/Core")
    message(FATAL_ERROR
        "Eigen3 headers not found under ${EIGEN3_INCLUDE_DIR} "
        "(expected ${EIGEN3_INCLUDE_DIR}/Eigen/Core). "
        "Install with: conda install -p <env> -c conda-forge eigen")
endif()

cmake_minimum_required(VERSION 3.15)
project(eigen_wrapper LANGUAGES CXX)

add_library(Eigen3 INTERFACE)
target_include_directories(Eigen3 INTERFACE "${EIGEN3_INCLUDE_DIR}")
target_compile_features(Eigen3 INTERFACE cxx_std_17)
add_library(Eigen3::Eigen ALIAS Eigen3)

message(STATUS "Using Eigen3 headers from: ${EIGEN3_INCLUDE_DIR}")