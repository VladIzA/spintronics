cmake_minimum_required(VERSION 3.10)
project(dynamicsMagnetic)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenMP REQUIRED)

add_executable(dynamicsMagnetic main.cpp)

if(OpenMP_CXX_FOUND)
    target_link_libraries(dynamicsMagnetic PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP found")
else()
    message(WARNING "OpenMP not found")
endif()
