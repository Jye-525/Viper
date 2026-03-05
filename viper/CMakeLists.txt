project(Viper) # Replace 'my_project' with the name of your project
cmake_minimum_required(VERSION 3.18...3.22)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()
message(STATUS "Viper build type: ${CMAKE_BUILD_TYPE}")

set(CMAKE_CXX_STANDARD 20)
# enable cuda 
enable_language(CUDA)
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# detect python interpreter and module development headers
find_package(Python 3.8 COMPONENTS Interpreter Development.Module Development.Embed REQUIRED)
message("Python_EXECUTABLE: ${Python_EXECUTABLE}")

# find Threads and MPI
find_package(Threads REQUIRED)
set(libraries Threads::Threads)
find_package(MPI REQUIRED)
set(libraries ${libraries} MPI::MPI_C)

# find HDF5 library
find_package              (HDF5 REQUIRED COMPONENTS C HL)
message                   ("HDF5_C_LIBRARIES = " ${HDF5_C_LIBRARIES})
message                   ("HDF5_HL_LIBRARIES = " ${HDF5_HL_LIBRARIES})
message                   ("HDF5_C_LIBRARY_hdf5 = " ${HDF5_C_LIBRARY_hdf5})
message                   ("HDF5_C_LIBRARY_z = " ${HDF5_C_LIBRARY_z})
set                       (HDF5_LIBRARY ${HDF5_C_LIBRARIES} ${HDF5_HL_LIBRARIES} ${HDF5_C_LIBRARY_hdf5} ${HDF5_C_LIBRARY_z})
set                       (libraries ${libraries} ${HDF5_LIBRARY})

# Detect the installed nanobind package and import it into CMake
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# Path where hiredis, redis++, rapidjson, and HDF5 are installed
set(VIPER_DEP_INSTALL_DIR "/usr/local" CACHE PATH
    "Install prefix for third-party dependencies (hiredis, redis++, rapidjson, HDF5)")
list(APPEND CMAKE_PREFIX_PATH "${VIPER_DEP_INSTALL_DIR}")
# <------------ add hiredis dependency --------------->
find_path(HIREDIS_HEADER hiredis)
message("HIREDIS_HEADER: ${HIREDIS_HEADER}")
find_library(HIREDIS_LIB hiredis)
message("HIREDIS_LIB: ${HIREDIS_LIB}")
set(libraries ${libraries} ${HIREDIS_LIB})
# <------------ add redis-plus-plus dependency -------------->
# NOTE: this should be *sw* NOT *redis++*
find_path(REDIS_PLUS_PLUS_HEADER sw)
find_library(REDIS_PLUS_PLUS_LIB redis++)
message("REDIS_PLUS_PLUS_HEADER: ${REDIS_PLUS_PLUS_HEADER}")
message("REDIS_PLUS_PLUS_LIB: ${REDIS_PLUS_PLUS_LIB}")
set(libraries ${libraries} ${REDIS_PLUS_PLUS_LIB})

# Path to NVTX source directory (header-only, contains c/nvtxImportedTargets.cmake)
set(NVTX_DIR "" CACHE PATH "Path to NVTX source directory")
include(${NVTX_DIR}/c/nvtxImportedTargets.cmake)
# build the viper module
nanobind_add_module(viper SHARED src/viper.cpp src/AsyncSaveModel.cpp src/sendRecvWeights.cpp src/LoadModelThread.cpp src/ModelThread.cpp)
target_include_directories(viper PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(viper PRIVATE ${HIREDIS_HEADER})
target_include_directories(viper PRIVATE ${REDIS_PLUS_PLUS_HEADER})
target_include_directories(viper PRIVATE ${VIPER_DEP_INSTALL_DIR}/include)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -target-accel=nvidia80")
target_link_libraries(viper PRIVATE ${libraries} ${CUDA_LIBRARIES} nvtx3-cpp)

# Install the nanobind module into the Python site-packages
install(TARGETS viper LIBRARY DESTINATION .)
