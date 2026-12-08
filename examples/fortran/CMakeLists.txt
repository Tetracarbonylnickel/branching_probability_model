cmake_minimum_required(VERSION 3.18)
project(branching_probability_model_example C Fortran)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_Fortran_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/modules)
set(MODEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../../fortran/src)

find_package(HDF5 REQUIRED COMPONENTS Fortran)

add_library(branching_probability_model STATIC
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_Types.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_BSpline.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_Interp1D.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_Classifier.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_MLP.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_Grid.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel_IO.f90
  ${MODEL_SRC}/MOD_BranchingProbabilityModel.f90
)
target_include_directories(branching_probability_model PUBLIC ${CMAKE_Fortran_MODULE_DIRECTORY} ${HDF5_Fortran_INCLUDE_DIRS})
target_link_libraries(branching_probability_model PUBLIC ${HDF5_Fortran_LIBRARIES})
target_compile_options(branching_probability_model PRIVATE -Wall -std=f2008)

add_executable(monte_carlo_walk monte_carlo_walk.f90)
target_link_libraries(monte_carlo_walk PRIVATE branching_probability_model)
target_include_directories(monte_carlo_walk PRIVATE ${CMAKE_Fortran_MODULE_DIRECTORY})
