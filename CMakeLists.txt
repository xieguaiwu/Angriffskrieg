cmake_minimum_required(VERSION 3.18)
# Angriffskrieg CTM Prover C++ Core
project(angriffskrieg-ctm VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- Find Dependencies ----
# LibTorch (PyTorch C++ API)
find_package(Torch REQUIRED)

# OpenMP for parallel computation
find_package(OpenMP)

# ---- CTM subproject ----
add_subdirectory(cpp/ctm)
