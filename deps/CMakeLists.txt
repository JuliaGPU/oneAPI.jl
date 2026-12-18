cmake_minimum_required(VERSION 3.13)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


project(oneAPISupport)

add_library(oneapi_support SHARED
  src/sycl.h
  src/sycl.hpp
  src/sycl.cpp
  src/onemkl.h
  src/onemkl.cpp
  src/onemkl_dft.h
  src/onemkl_dft.cpp
)

# only the oneMKL domains that are wrapped, rather than all of them through `mkl_sycl`,
# and the host libraries, which the SYCL domains expect to be loaded
set(ONEMKL_LIBRARIES
  mkl_sycl_blas
  mkl_sycl_lapack
  mkl_sycl_sparse
  mkl_sycl_dft
  mkl_intel_ilp64
  mkl_sequential
  mkl_core
)

if(WIN32)
  # Intel's libraries use the MSVC C++ ABI, and the headers use C99 `_Complex` types,
  # which Clang accepts in C++ but cl.exe doesn't
  if(NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"))
    message(FATAL_ERROR "Building the support library on Windows requires Clang targeting the MSVC ABI (e.g. clang-cl)")
  endif()

  # keep the `lib` prefix of the other platforms' library name, and export the C API,
  # whose declarations carry no `dllexport` attribute (like on ELF, this also exports
  # the C++ template instantiations, which is harmless)
  set_target_properties(oneapi_support PROPERTIES
    PREFIX "lib"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
  )

  # oneMKL's import libraries for its DLLs carry a `_dll` suffix
  list(TRANSFORM ONEMKL_LIBRARIES APPEND _dll)
  target_link_libraries(oneapi_support ${ONEMKL_LIBRARIES} sycl)
else()
  target_link_libraries(oneapi_support
    ${ONEMKL_LIBRARIES}
    sycl

    # XXX: we don't want to link against this plugin, but otherwise the run-time
    #      loader doesn't find it (since it's located in the non-global Conda
    #      library directory, and we can't set LD_LIBRARY_PATH from within Julia).
    ur_adapter_level_zero
  )
endif()

install(TARGETS oneapi_support
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin)
