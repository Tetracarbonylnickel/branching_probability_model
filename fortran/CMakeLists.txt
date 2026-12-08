cmake_minimum_required(VERSION 3.18)
# C is enabled alongside Fortran only because conda-forge's HDF5 CMake config
# pulls in FindThreads, which requires C or CXX to be enabled in the project
# even though this library itself is pure Fortran.
project(branching_probability_model C Fortran)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_Fortran_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/modules)

find_package(HDF5 REQUIRED COMPONENTS Fortran)

# Module order matters: each depends only on the ones listed before it.
add_library(branching_probability_model STATIC
  src/MOD_BranchingProbabilityModel_Types.f90
  src/MOD_BranchingProbabilityModel_BSpline.f90
  src/MOD_BranchingProbabilityModel_Interp1D.f90
  src/MOD_BranchingProbabilityModel_Classifier.f90
  src/MOD_BranchingProbabilityModel_MLP.f90
  src/MOD_BranchingProbabilityModel_Grid.f90
  src/MOD_BranchingProbabilityModel_IO.f90
  src/MOD_BranchingProbabilityModel.f90
)
target_include_directories(branching_probability_model PUBLIC ${CMAKE_Fortran_MODULE_DIRECTORY} ${HDF5_Fortran_INCLUDE_DIRS})
target_link_libraries(branching_probability_model PUBLIC ${HDF5_Fortran_LIBRARIES})
target_compile_options(branching_probability_model PRIVATE -Wall -std=f2008)

enable_testing()
add_executable(test_branching_probability_model test/test_branching_probability_model.f90)
target_link_libraries(test_branching_probability_model PRIVATE branching_probability_model)
target_include_directories(test_branching_probability_model PRIVATE ${CMAKE_Fortran_MODULE_DIRECTORY})
add_test(NAME branching_probability_model_cross_validation COMMAND test_branching_probability_model
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/test)
