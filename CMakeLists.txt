cmake_minimum_required(VERSION 3.16)

project(HippoCKKS LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

message(STATUS "Hippo-GPU is configured as a no-SEAL project; SEAL/HEXL targets are not generated")
