cmake_minimum_required(VERSION 3.23)
if(${CMAKE_VERSION} VERSION_LESS 3.23)
    cmake_policy(VERSION ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION})
endif()

project(search LANGUAGES CXX)

# Check if we can compile CUDA on this system. If we cannot, check whether we
# can compile HIP (for AMD GPUs) instead.
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  check_language(HIP)
endif()

if(CMAKE_CUDA_COMPILER)
  set(HAVE_CUDA 1)
  enable_language(CUDA)
  add_definitions(-DHAVE_CUDA=1)

  # Set the CUDA compile options if we are using a recent CUDA compiler.
  if (NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 11.0)
    set(CMAKE_CUDA17_STANDARD_COMPILE_OPTION "-std=c++17")
    set(CMAKE_CUDA17_EXTENSION_COMPILE_OPTION "-std=c++17")
  endif()
elseif(CMAKE_HIP_COMPILER)
  # The HIP build compiles the same kernel files and uses the same code paths
  # as the CUDA build, so it also sets HAVE_CUDA to enable them.
  set(HAVE_HIP 1)
  enable_language(HIP)
  add_definitions(-DHAVE_CUDA=1 -DHAVE_HIP=1)
else()
  message(STATUS "Not building for GPU.")
  message(STATUS "CMAKE_CUDA_COMPILER = ${CMAKE_CUDA_COMPILER}")
  message(STATUS "CMAKE_HIP_COMPILER = ${CMAKE_HIP_COMPILER}")
endif()

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

add_subdirectory(lib/pybind11)

set(CMAKE_CXX_STANDARD 17)

include_directories(
    include/
    include/eigen
)


# Create the python module via pybind11.
pybind11_add_module(search MODULE
    src/kbmod/search/bindings.cpp
)

set_target_properties(search PROPERTIES
    CXX_VISIBILITY_PRESET "hidden"
    PREFIX "${PYTHON_MODULE_PREFIX}"
    SUFFIX "${PYTHON_MODULE_EXTENSION}"
)
if(ipo_supported)
    set_property(TARGET search PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# Use aggressive compilation (-O3) and hidden symbol visibility.
target_compile_options(search PRIVATE $<$<COMPILE_LANGUAGE:CXX>:
    -O3
    -fvisibility=hidden
>)

# Link in the OpenMP libraries if they are found.  As of cmake 3.9, it handles setting
# the linking flags and as of cmake 3.12 it works on MacOS (if openmp is installed).
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(search PUBLIC OpenMP::OpenMP_CXX)
    add_definitions(-DHAVE_OPENMP=1)
endif()

# If we have CUDA or HIP, build the kernel libraries and link them in as well.
set(KERNEL_SOURCES
    src/kbmod/search/kernels/image_kernels.cu
    src/kbmod/search/kernels/kernel_memory.cu
    src/kbmod/search/kernels/kernels.cu
)

if(HAVE_HIP)
  message(STATUS "Building HIP Libraries")
  set_source_files_properties(${KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
  add_library(searchcu STATIC ${KERNEL_SOURCES})

  set_target_properties(searchcu PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      HIP_STANDARD 17
      HIP_VISIBILITY_PRESET "hidden"
      PREFIX "${PYTHON_MODULE_PREFIX}"
      SUFFIX "${PYTHON_MODULE_EXTENSION}"
  )

  # The HIP compiler fuses multiplies and adds by default, including the ones
  # written with the __dadd_rn() and __dmul_rn() intrinsics. Turn that off so
  # the kernels compute the same pixel positions as the host code.
  target_compile_options(searchcu PRIVATE -ffp-contract=off)

  # Link the module with the C++ compiler that built its object files. The HIP
  # compiler is clang, which cannot read another compiler's LTO objects.
  set_target_properties(search PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(search PRIVATE searchcu)
elseif(HAVE_CUDA)
  message(STATUS "Building CUDA Libraries")
  add_library(searchcu STATIC ${KERNEL_SOURCES})

  set_target_properties(searchcu PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CUDA_VISIBILITY_PRESET "hidden"
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
      CUDA_ARCHITECTURES "all"
      PREFIX "${PYTHON_MODULE_PREFIX}"
      SUFFIX "${PYTHON_MODULE_EXTENSION}"
  )
  if(ipo_supported)
      set_property(TARGET searchcu PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
  endif()

  target_link_libraries(search PRIVATE searchcu)
else()
  message(STATUS "Skipping CUDA Libraries")
endif()
