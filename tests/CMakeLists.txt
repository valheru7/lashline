# Standalone checks for the parts of the plugin that don't need OBS.
#   cmake -S tests -B build-tests -DONNXRUNTIME_DIR=<extracted onnxruntime release> && cmake --build build-tests
#   ctest --test-dir build-tests
cmake_minimum_required(VERSION 3.28)
project(eyeliner-tests CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

set(ONNXRUNTIME_DIR "" CACHE PATH "An extracted ONNX Runtime release (only its headers are used)")

add_executable(track-video track-video.cpp ../src/face-tracker.cpp ../src/one-euro-filter.cpp ../src/onnx-runtime.cpp)
target_include_directories(track-video PRIVATE ../src "${ONNXRUNTIME_DIR}/include")
target_link_libraries(track-video PRIVATE ${CMAKE_DL_LIBS})

add_executable(
  render-video
  render-video.cpp
  ../src/eyeliner-shape.cpp
  ../src/face-tracker.cpp
  ../src/one-euro-filter.cpp
  ../src/onnx-runtime.cpp
)
target_include_directories(render-video PRIVATE ../src "${ONNXRUNTIME_DIR}/include")
target_link_libraries(render-video PRIVATE ${CMAKE_DL_LIBS})

# Checks of the liner shape on a made-up face; needs no models.
enable_testing()
add_executable(shape-test shape-test.cpp ../src/eyeliner-shape.cpp)
target_include_directories(shape-test PRIVATE ../src "${ONNXRUNTIME_DIR}/include")
add_test(NAME shape COMMAND shape-test)

# Checks of the tracker's lost-face fading and lid snapping on made-up scores and images; needs
# no models (ONNX Runtime is only loaded when a tracker is made, which this never does).
add_executable(tracker-test tracker-test.cpp ../src/face-tracker.cpp ../src/one-euro-filter.cpp ../src/onnx-runtime.cpp)
target_include_directories(tracker-test PRIVATE ../src "${ONNXRUNTIME_DIR}/include")
target_link_libraries(tracker-test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME tracker COMMAND tracker-test)

# Checks of how the filter tells a break in the video (filter off, source hidden) from skipped
# frames; header only.
add_executable(video-gap-test video-gap-test.cpp)
target_include_directories(video-gap-test PRIVATE ../src)
add_test(NAME video-gap COMMAND video-gap-test)
