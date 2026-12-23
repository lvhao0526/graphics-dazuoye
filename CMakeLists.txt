cmake_minimum_required(VERSION 3.16)
project(toon_player C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(TinyGLTF CONFIG REQUIRED)

add_executable(toon_player main.cpp third_party/glad/src/gl.c)

target_include_directories(toon_player PRIVATE
    third_party/glad/include
    third_party/include        # nlohmann/json.hpp
    third_party                # stb_*.h
)

target_link_libraries(toon_player PRIVATE
    glfw
    glm::glm
    TinyGLTF::TinyGLTF
    OpenGL::GL
    ${CMAKE_DL_LIBS}
)
