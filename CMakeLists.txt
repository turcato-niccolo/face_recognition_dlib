
cmake_minimum_required(VERSION 3.10.0)

project(face_rec_with_dlib)

find_package(OpenCV REQUIRED)

add_subdirectory(../../dlib dlib_build)

add_executable(face_rec_with_dlib main.cpp)

# Link libraries
target_link_libraries(face_rec_with_dlib
    dlib::dlib
    ${OpenCV_LIBS}
)

# Include OpenCV headers
target_include_directories(face_rec_with_dlib PRIVATE ${OpenCV_INCLUDE_DIRS})