cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
find_package(AICPU REQUIRED)
project(ascend950_probe LANGUAGES ASC AICPU CXX)

add_executable(probe main.asc missing.aicpu)
set_target_properties(probe PROPERTIES LINKER_LANGUAGE ASC)
target_compile_options(probe PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>)
