# CTM Prover C++ Core (LibTorch)
cmake_minimum_required(VERSION 3.18)
project(ctm VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find LibTorch. On CUDA systems, pass -DCMAKE_CUDA_ARCHITECTURES=86 (for RTX 3080)
find_package(Torch REQUIRED)

# Filter out NOTFOUND library references from TORCH_LIBRARIES
# (some conda Torch builds include CUDA libs that may be missing)
foreach(_lib ${TORCH_LIBRARIES})
    if(_lib MATCHES "-NOTFOUND$" OR _lib MATCHES "NOTFOUND$")
        message(STATUS "Skipping NOTFOUND Torch library: ${_lib}")
    else()
        list(APPEND TORCH_LIBS_CLEAN "${_lib}")
    endif()
endforeach()
set(TORCH_LIBRARIES ${TORCH_LIBS_CLEAN})
message(STATUS "Filtered TORCH_LIBRARIES: ${TORCH_LIBRARIES}")

# Propagate Torch's ABI flag to FetchContent sub-builds (gtest).
# Check what ABI Torch expects.
string(REPLACE ";" " " _cxx_flags_list "${CMAKE_CXX_FLAGS}")
if(NOT _cxx_flags_list MATCHES "_GLIBCXX_USE_CXX11_ABI")
  # Use old ABI (0) to match conda's gtest and PyTorch builds
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D_GLIBCXX_USE_CXX11_ABI=0")
endif()

# ---- Google Test (local copy via FetchContent) ----
# Look for a local copy of gtest in third_party/ or use FetchContent
if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/googletest/CMakeLists.txt")
    message(STATUS "Using local googletest at third_party/googletest")
    set(GTEST_LOCAL_DIR "${CMAKE_SOURCE_DIR}/third_party/googletest")
    add_subdirectory(${GTEST_LOCAL_DIR} ${CMAKE_BINARY_DIR}/_deps/googletest-build EXCLUDE_FROM_ALL)
elseif(EXISTS "/usr/local/lib/cmake/GTest/GTestConfig.cmake")
    message(STATUS "Using GTest from /usr/local")
    find_package(GTest REQUIRED PATHS /usr/local NO_DEFAULT_PATH)
else()
    message(STATUS "Downloading googletest via FetchContent...")
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

# ---- CTM Sources ----
set(CTM_SOURCES
    src/nlm.cpp
    src/sync_matrix.cpp
    src/synapse.cpp
    src/cross_attn.cpp
    src/feature_encoder.cpp
    src/loss.cpp
    src/ctm_core.cpp
    src/prover_model.cpp
)

set(CTM_HEADERS
    include/ctm/config.h
    include/ctm/nlm.h
    include/ctm/sync_matrix.h
    include/ctm/synapse.h
    include/ctm/cross_attn.h
    include/ctm/feature_encoder.h
    include/ctm/loss.h
    include/ctm/ctm_core.h
    include/ctm/prover_model.h
)

# ---- Object Library (compile CTM sources once) ----
add_library(ctm_objects OBJECT ${CTM_SOURCES})
target_include_directories(ctm_objects PRIVATE include)
target_link_libraries(ctm_objects PRIVATE ${TORCH_LIBRARIES})
target_compile_features(ctm_objects PUBLIC cxx_std_17)

# ---- Shared Library ----
add_library(ctm_core SHARED $<TARGET_OBJECTS:ctm_objects>)
target_include_directories(ctm_core PUBLIC include)
target_link_libraries(ctm_core PRIVATE ${TORCH_LIBRARIES})
target_compile_features(ctm_core PUBLIC cxx_std_17)

# ---- Tests ----
enable_testing()
add_executable(test_nlm tests/test_nlm.cpp $<TARGET_OBJECTS:ctm_objects>)
target_include_directories(test_nlm PRIVATE include)
target_link_libraries(test_nlm PRIVATE
    ${TORCH_LIBRARIES}
    GTest::gtest
    GTest::gtest_main
)
target_compile_features(test_nlm PUBLIC cxx_std_17)
include(GoogleTest)
gtest_discover_tests(test_nlm)

add_executable(test_prover tests/test_prover.cpp $<TARGET_OBJECTS:ctm_objects>)
target_include_directories(test_prover PRIVATE include)
target_link_libraries(test_prover PRIVATE
    ${TORCH_LIBRARIES}
    GTest::gtest
    GTest::gtest_main
)
target_compile_features(test_prover PUBLIC cxx_std_17)
gtest_discover_tests(test_prover)

# ---- Install ----
install(TARGETS ctm_core
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES ${CTM_HEADERS} DESTINATION include/ctm)
