cmake_minimum_required(VERSION 3.8)
project(grasp_simulation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(control_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(PCL REQUIRED COMPONENTS common segmentation)
find_package(pcl_conversions REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(yolo_msgs REQUIRED)

add_executable(cup_pose_estimator src/cup_pose_estimator.cpp)
target_include_directories(cup_pose_estimator SYSTEM PRIVATE ${PCL_INCLUDE_DIRS})
target_link_libraries(cup_pose_estimator ${PCL_LIBRARIES})
ament_target_dependencies(cup_pose_estimator
  cv_bridge
  geometry_msgs
  message_filters
  pcl_conversions
  rclcpp
  sensor_msgs
  tf2
  tf2_geometry_msgs
  tf2_ros
  yolo_msgs
)
install(TARGETS cup_pose_estimator DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS
  scripts/cup_grasp_executor
  scripts/grasp_pose_generator
  scripts/real_hardware_adapter
  scripts/sim_hardware_adapter
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES scripts/robotiq_wire.py DESTINATION lib/${PROJECT_NAME})

install(
  DIRECTORY config launch models worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  FILES README.md
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
