cmake_minimum_required(VERSION 3.22)
project(sms_android C CXX)

set(SMS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../..")
get_filename_component(SMS_ROOT "${SMS_ROOT}" ABSOLUTE)

# SDL2's source (third_party/SDL2-android, not in the repository): 2.32.10,
# the version of the Java side in android/app/src/main/java/org/libsdl.
# Downloaded once from libsdl.org's GitHub release when it is missing.
set(SMS_SDL2_DIR "${SMS_ROOT}/third_party/SDL2-android")
if(NOT EXISTS "${SMS_SDL2_DIR}/CMakeLists.txt")
  set(_sdl_tgz "${SMS_ROOT}/third_party/SDL2-2.32.10.tar.gz")
  message(STATUS "Downloading SDL 2.32.10 into ${SMS_SDL2_DIR}")
  file(DOWNLOAD
    "https://github.com/libsdl-org/SDL/releases/download/release-2.32.10/SDL2-2.32.10.tar.gz"
    "${_sdl_tgz}"
    EXPECTED_HASH SHA256=5f5993c530f084535c65a6879e9b26ad441169b3e25d789d83287040a9ca5165
    SHOW_PROGRESS)
  file(ARCHIVE_EXTRACT INPUT "${_sdl_tgz}" DESTINATION "${SMS_ROOT}/third_party")
  file(RENAME "${SMS_ROOT}/third_party/SDL2-2.32.10" "${SMS_SDL2_DIR}")
  file(REMOVE "${_sdl_tgz}")
endif()

# Meta Quest: the Khronos OpenXR loader (org.khronos.openxr:openxr_loader_for_android
# in app/build.gradle, through prefab). sms_gx presents in the headset with it
# (platform/gx/src/gx_xr.cpp); without a runtime it keeps the window.
find_package(OpenXR REQUIRED CONFIG)

# Build SDL2 from bundled source
set(SDL_SHARED ON CACHE BOOL "" FORCE)
set(SDL_STATIC OFF CACHE BOOL "" FORCE)
set(SDL_TEST OFF CACHE BOOL "" FORCE)
add_subdirectory("${SMS_SDL2_DIR}" SDL2)

set(SMS_GLES ON CACHE BOOL "" FORCE)
set(SMS_ARCH "64" CACHE STRING "" FORCE)

# Point to real python executable for code generator scripts
if(EXISTS "C:/Users/migue/AppData/Local/Programs/Python/Python313/python.exe")
  set(Python3_EXECUTABLE "C:/Users/migue/AppData/Local/Programs/Python/Python313/python.exe" CACHE FILEPATH "" FORCE)
endif()

add_subdirectory("${SMS_ROOT}" sms_core)
