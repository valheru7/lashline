# Downloads the official ONNX Runtime release for this platform and ships its shared library in
# the plugin's data folder (onnxruntime/), where src/onnx-runtime.cpp loads it by full path.
# Only the headers are used at build time; nothing links against it.
#
# The release comes from Microsoft's NuGet package, which holds every platform's libraries
# (runtimes/<platform>/native) and the headers (build/native/include). The GitHub release
# downloads used before broke when github.com/microsoft/onnxruntime started returning 404 (Dec 2026).
# The files are laid out as in those releases (include/ and lib/, same library names), so nothing
# else changes.

include_guard(GLOBAL)

set(ONNXRUNTIME_VERSION 1.30.0)
set(
  _ort_url
  "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg"
)
set(_ort_sha256 30df119bd9164eaa187666d93147448fdd4a9a1a3caf83f1505daf7af2d1c5d2)

# Each library is "<file in the package's runtimes/<platform>/native>" then "<name we ship it as>".
if(OS_WINDOWS)
  set(_ort_platform win-x64)
  set(_ort_package_libraries onnxruntime.dll onnxruntime_providers_shared.dll)
  set(_ort_libraries lib/onnxruntime.dll lib/onnxruntime_providers_shared.dll)
elseif(OS_MACOS)
  set(_ort_platform osx-arm64)
  set(_ort_package_libraries libonnxruntime.dylib)
  set(_ort_libraries "lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
elseif(OS_LINUX)
  set(_ort_platform linux-x64)
  set(_ort_package_libraries libonnxruntime.so)
  set(_ort_libraries "lib/libonnxruntime.so.${ONNXRUNTIME_VERSION}")
else()
  message(FATAL_ERROR "No ONNX Runtime release is set up for this platform")
endif()

set(_ort_download "${CMAKE_BINARY_DIR}/deps/onnxruntime-${ONNXRUNTIME_VERSION}.nupkg.zip")
set(_ort_extracted "${CMAKE_BINARY_DIR}/deps/onnxruntime-nupkg-${ONNXRUNTIME_VERSION}")
set(ONNXRUNTIME_DIR "${CMAKE_BINARY_DIR}/deps/onnxruntime-${_ort_platform}-${ONNXRUNTIME_VERSION}")

if(NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
  message(STATUS "Downloading ONNX Runtime ${ONNXRUNTIME_VERSION}")
  file(DOWNLOAD "${_ort_url}" "${_ort_download}" EXPECTED_HASH SHA256=${_ort_sha256} SHOW_PROGRESS)
  file(
    ARCHIVE_EXTRACT
    INPUT "${_ort_download}"
    DESTINATION "${_ort_extracted}"
    PATTERNS "build/native/include/*" "runtimes/${_ort_platform}/native/*"
  )
  file(REMOVE "${_ort_download}")

  file(COPY "${_ort_extracted}/build/native/include" DESTINATION "${ONNXRUNTIME_DIR}")
  file(MAKE_DIRECTORY "${ONNXRUNTIME_DIR}/lib")
  foreach(package_library library IN ZIP_LISTS _ort_package_libraries _ort_libraries)
    file(
      COPY_FILE
      "${_ort_extracted}/runtimes/${_ort_platform}/native/${package_library}"
      "${ONNXRUNTIME_DIR}/${library}"
      ONLY_IF_DIFFERENT
    )
  endforeach()
  file(REMOVE_RECURSE "${_ort_extracted}")
endif()

# The file name src/onnx-runtime.cpp loads, inside the data folder.
list(GET _ort_libraries 0 _ort_main_library)
cmake_path(GET _ort_main_library FILENAME ONNXRUNTIME_LIBRARY_NAME)

# Adds the headers to `target` and ships the libraries with it.
function(target_add_onnxruntime target)
  target_include_directories(${target} SYSTEM PRIVATE "${ONNXRUNTIME_DIR}/include")
  target_compile_definitions(${target} PRIVATE ONNXRUNTIME_LIBRARY_NAME="${ONNXRUNTIME_LIBRARY_NAME}")

  foreach(library IN LISTS _ort_libraries)
    set(library_path "${ONNXRUNTIME_DIR}/${library}")
    if(OS_MACOS)
      target_sources(${target} PRIVATE "${library_path}")
      set_property(SOURCE "${library_path}" PROPERTY MACOSX_PACKAGE_LOCATION "Resources/onnxruntime")
    else()
      if(OS_WINDOWS)
        set(data_destination "${target}/data")
      else()
        set(data_destination "${CMAKE_INSTALL_DATAROOTDIR}/obs/obs-plugins/${target}")
      endif()
      install(FILES "${library_path}" DESTINATION "${data_destination}/onnxruntime")
      add_custom_command(
        TARGET ${target}
        POST_BUILD
        COMMAND
          "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/rundir/$<CONFIG>/${target}/onnxruntime"
        COMMAND
          "${CMAKE_COMMAND}" -E copy_if_different "${library_path}"
          "${CMAKE_CURRENT_BINARY_DIR}/rundir/$<CONFIG>/${target}/onnxruntime"
        VERBATIM
      )
    endif()
  endforeach()
endfunction()
