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

add_executable(cup_pose_estimator ../../real/src/cup_pose_estimator.cpp)
add_executable(sim_cup_pose_estimator ../../sim/src/cup_pose_estimator.cpp)
foreach(estimator IN ITEMS cup_pose_estimator sim_cup_pose_estimator)
  target_include_directories(${estimator} SYSTEM PRIVATE ${PCL_INCLUDE_DIRS})
  target_link_libraries(${estimator} ${PCL_LIBRARIES})
  ament_target_dependencies(${estimator}
    cv_bridge
    geometry_msgs
    message_filters
    pcl_conversions
    rclcpp
    sensor_msgs
    tf2
    tf2_geometry_msgs
    tf2_ros
  )
endforeach()
install(TARGETS cup_pose_estimator sim_cup_pose_estimator DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS
  scripts/cup_grasp_executor
  scripts/chips_grasp_pose_generator
  ../../real/scripts/grasp_pose_generator
  ../../sim/scripts/sim_grasp_pose_generator
  ../../real/scripts/real_hardware_adapter
  ../../real/scripts/realsense_camera
  ../../sim/scripts/sim_hardware_adapter
  vision/vision_ros_bridge
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES ../../real/scripts/robotiq_wire.py DESTINATION lib/${PROJECT_NAME})
install(FILES vision/object_geometry.py DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch)
install(DIRECTORY ../../sim/launch/ DESTINATION share/${PROJECT_NAME}/launch)
install(DIRECTORY ../../real/launch/ DESTINATION share/${PROJECT_NAME}/launch)
install(DIRECTORY ../../real/ui/ DESTINATION share/${PROJECT_NAME}/ui
  FILES_MATCHING PATTERN "*.py" PATTERN "*.html" PATTERN "*.css" PATTERN "*.js"
  PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY ../../sim/config/ DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY ../../sim/models/ DESTINATION share/${PROJECT_NAME}/models)
install(DIRECTORY ../../sim/worlds/ DESTINATION share/${PROJECT_NAME}/worlds)
install(DIRECTORY vision/ DESTINATION share/${PROJECT_NAME}/vision)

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
