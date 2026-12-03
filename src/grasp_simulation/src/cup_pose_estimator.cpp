#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <Eigen/Core>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/imgproc.hpp>
#include <pcl/ModelCoefficients.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/centroid.h>
#include <pcl/PointIndices.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/exceptions.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <yolo_msgs/msg/detection_array.hpp>

using DetectionArray = yolo_msgs::msg::DetectionArray;
using Image = sensor_msgs::msg::Image;
using CameraInfo = sensor_msgs::msg::CameraInfo;
using SyncPolicy = message_filters::sync_policies::ApproximateTime<DetectionArray, Image>;

class CupPoseEstimator : public rclcpp::Node {
 public:
  CupPoseEstimator()
      : Node("cup_pose_estimator"),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_),
        detections_sub_(this, "detections", rmw_qos_profile_sensor_data),
        depth_sub_(this, "depth_image", rmw_qos_profile_sensor_data) {
    target_frame_ = declare_parameter<std::string>("target_frame", "fr3_link0");
    cup_label_ = declare_parameter<std::string>("cup_label", "cup");
    detection_threshold_ = declare_parameter<double>("detection_threshold", 0.10);
    cup_height_ = declare_parameter<double>("cup_height", 0.0566667);
    cup_radius_ = declare_parameter<double>("cup_radius", 0.0266667);
    plane_distance_threshold_ = declare_parameter<double>("plane_distance_threshold", 0.012);
    min_mask_points_ = declare_parameter<int>("min_mask_points", 40);

    cup_pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("cup_pose", 10);
    camera_info_sub_ = create_subscription<CameraInfo>(
        "camera_info", rclcpp::SensorDataQoS(),
        std::bind(&CupPoseEstimator::on_camera_info, this, std::placeholders::_1));

    synchronizer_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(30), detections_sub_, depth_sub_);
    synchronizer_->registerCallback(
        std::bind(&CupPoseEstimator::process, this, std::placeholders::_1,
                  std::placeholders::_2));
    RCLCPP_INFO(get_logger(), "Cup pose estimator targets '%s' in frame '%s'",
                cup_label_.c_str(), target_frame_.c_str());
  }

 private:
  using Cloud = pcl::PointCloud<pcl::PointXYZ>;

  void on_camera_info(const CameraInfo::ConstSharedPtr message) {
    latest_camera_info_ = message;
  }

  static float depth_at(const cv::Mat& depth, int row, int col, const std::string& encoding) {
    if (encoding == "32FC1") {
      return depth.at<float>(row, col);
    }
    if (encoding == "16UC1") {
      return static_cast<float>(depth.at<uint16_t>(row, col)) * 0.001F;
    }
    return std::numeric_limits<float>::quiet_NaN();
  }

  static bool finite_point(const pcl::PointXYZ& point) {
    return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z) && point.z > 0.0F;
  }

  bool project_pixel(int u, int v, float depth, const CameraInfo& info, pcl::PointXYZ& point) const {
    if (!std::isfinite(depth) || depth < 0.05F || depth > 4.0F) {
      return false;
    }
    const double fx = info.k[0];
    const double fy = info.k[4];
    const double cx = info.k[2];
    const double cy = info.k[5];
    if (fx <= 0.0 || fy <= 0.0) {
      return false;
    }
    point.x = static_cast<float>((u - cx) * depth / fx);
    point.y = static_cast<float>((v - cy) * depth / fy);
    point.z = depth;
    return finite_point(point);
  }

  void process(const DetectionArray::ConstSharedPtr& detections,
               const Image::ConstSharedPtr& depth_msg) {
    const auto info = latest_camera_info_;
    if (!info) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Waiting for camera calibration info");
      return;
    }
    const yolo_msgs::msg::Detection* cup = nullptr;
    for (const auto& detection : detections->detections) {
      std::string label = detection.class_name;
      std::transform(label.begin(), label.end(), label.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      std::string wanted = cup_label_;
      std::transform(wanted.begin(), wanted.end(), wanted.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (label == wanted && detection.score >= detection_threshold_) {
        cup = &detection;
        break;
      }
    }
    if (cup == nullptr) {
      return;
    }

    cv_bridge::CvImageConstPtr cv_depth;
    try {
      cv_depth = cv_bridge::toCvShare(depth_msg, depth_msg->encoding);
    } catch (const cv_bridge::Exception& error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Depth conversion failed: %s", error.what());
      return;
    }
    if (depth_msg->encoding != "32FC1" && depth_msg->encoding != "16UC1") {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "Unsupported depth encoding '%s'", depth_msg->encoding.c_str());
      return;
    }

    const int width = depth_msg->width;
    const int height = depth_msg->height;
    cv::Mat mask = cv::Mat::zeros(height, width, CV_8UC1);
    std::vector<cv::Point> polygon;
    polygon.reserve(cup->mask.data.size());
    for (const auto& vertex : cup->mask.data) {
      polygon.emplace_back(std::clamp(static_cast<int>(std::lround(vertex.x)), 0, width - 1),
                           std::clamp(static_cast<int>(std::lround(vertex.y)), 0, height - 1));
    }
    if (polygon.size() < 3) {
      const int cx = static_cast<int>(std::lround(cup->bbox.center.position.x));
      const int cy = static_cast<int>(std::lround(cup->bbox.center.position.y));
      const int dx = static_cast<int>(std::lround(cup->bbox.size.x * 0.5));
      const int dy = static_cast<int>(std::lround(cup->bbox.size.y * 0.5));
      cv::rectangle(mask, cv::Point(std::max(0, cx - dx), std::max(0, cy - dy)),
                    cv::Point(std::min(width - 1, cx + dx), std::min(height - 1, cy + dy)),
                    cv::Scalar(255), cv::FILLED);
    } else {
      cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(255));
    }

    const int center_u = std::clamp(static_cast<int>(std::lround(cup->bbox.center.position.x)), 0, width - 1);
    const int center_v = std::clamp(static_cast<int>(std::lround(cup->bbox.center.position.y)), 0, height - 1);
    const int half_width = std::max(25, static_cast<int>(cup->bbox.size.x * 0.85));
    const int half_height = std::max(25, static_cast<int>(cup->bbox.size.y * 0.85));
    const int x0 = std::max(0, center_u - half_width);
    const int x1 = std::min(width - 1, center_u + half_width);
    const int y0 = std::max(0, center_v - half_height);
    const int y1 = std::min(height - 1, center_v + half_height);

    auto background = std::make_shared<Cloud>();
    auto foreground = std::make_shared<Cloud>();
    std::vector<cv::Point> mask_pixels;
    mask_pixels.reserve(static_cast<size_t>(cv::countNonZero(mask)));
    for (int v = y0; v <= y1; ++v) {
      for (int u = x0; u <= x1; ++u) {
        const float z = depth_at(cv_depth->image, v, u, depth_msg->encoding);
        pcl::PointXYZ point;
        if (!project_pixel(u, v, z, *info, point)) {
          continue;
        }
        if (mask.at<uint8_t>(v, u) != 0) {
          foreground->push_back(point);
          mask_pixels.emplace_back(u, v);
        } else {
          background->push_back(point);
        }
      }
    }
    if (foreground->size() < static_cast<size_t>(min_mask_points_) || background->size() < 30) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Insufficient cup/table depth points (%zu/%zu)",
                           foreground->size(), background->size());
      return;
    }

    pcl::SACSegmentation<pcl::PointXYZ> plane_fit;
    plane_fit.setOptimizeCoefficients(true);
    plane_fit.setModelType(pcl::SACMODEL_PLANE);
    plane_fit.setMethodType(pcl::SAC_RANSAC);
    plane_fit.setDistanceThreshold(plane_distance_threshold_);
    plane_fit.setMaxIterations(120);
    plane_fit.setInputCloud(background);
    pcl::PointIndices inliers;
    pcl::ModelCoefficients coefficients;
    plane_fit.segment(inliers, coefficients);
    if (coefficients.values.size() < 4 || inliers.indices.size() < 20) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "RANSAC could not fit the table plane");
      return;
    }

    Eigen::Vector3f normal(coefficients.values[0], coefficients.values[1], coefficients.values[2]);
    const float norm = normal.norm();
    if (norm < 1e-6F) {
      return;
    }
    normal /= norm;
    Eigen::Vector4f bg_centroid4;
    pcl::compute3DCentroid(*background, inliers.indices, bg_centroid4);
    const Eigen::Vector3f bg_centroid = bg_centroid4.head<3>();
    if (normal.dot(-bg_centroid) < 0.0F) {
      normal = -normal;
    }

    geometry_msgs::msg::TransformStamped transform;
    try {
      transform = tf_buffer_.lookupTransform(
          target_frame_, info->header.frame_id,
          rclcpp::Time(depth_msg->header.stamp), rclcpp::Duration::from_seconds(0.2));
    } catch (const tf2::TransformException& error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Cannot transform camera frame '%s' to '%s': %s",
                           info->header.frame_id.c_str(), target_frame_.c_str(), error.what());
      return;
    }

    const Eigen::Quaternionf camera_rotation(
        static_cast<float>(transform.transform.rotation.w),
        static_cast<float>(transform.transform.rotation.x),
        static_cast<float>(transform.transform.rotation.y),
        static_cast<float>(transform.transform.rotation.z));
    const Eigen::Vector3f translation(
        static_cast<float>(transform.transform.translation.x),
        static_cast<float>(transform.transform.translation.y),
        static_cast<float>(transform.transform.translation.z));
    const Eigen::Vector3f normal_target = (camera_rotation * normal).normalized();
    const Eigen::Vector3f plane_point_target = camera_rotation * bg_centroid + translation;
    Eigen::Vector3f basis_x = Eigen::Vector3f::UnitX() -
                              normal_target * normal_target.x();
    if (basis_x.norm() < 0.1F) {
      basis_x = Eigen::Vector3f::UnitY() - normal_target * normal_target.y();
    }
    basis_x.normalize();
    const Eigen::Vector3f basis_y = normal_target.cross(basis_x).normalized();

    auto cup_cross_section = std::make_shared<Cloud>();
    for (const auto& point : *foreground) {
      const Eigen::Vector3f camera_point(point.x, point.y, point.z);
      const Eigen::Vector3f target_point = camera_rotation * camera_point + translation;
      const float height = normal_target.dot(target_point - plane_point_target);
      if (height < static_cast<float>(cup_height_ * 0.15) ||
          height > static_cast<float>(cup_height_ * 0.85)) {
        continue;
      }
      const Eigen::Vector3f planar = target_point - plane_point_target -
                                     normal_target * height;
      cup_cross_section->push_back(pcl::PointXYZ(
          basis_x.dot(planar), basis_y.dot(planar), 0.0F));
    }
    if (cup_cross_section->size() < 20) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Insufficient cup side points for cylinder fitting (%zu)",
                           cup_cross_section->size());
      return;
    }

    pcl::SACSegmentation<pcl::PointXYZ> circle_fit;
    circle_fit.setOptimizeCoefficients(true);
    circle_fit.setModelType(pcl::SACMODEL_CIRCLE2D);
    circle_fit.setMethodType(pcl::SAC_RANSAC);
    circle_fit.setDistanceThreshold(0.003);
    circle_fit.setRadiusLimits(cup_radius_ * 0.65, cup_radius_ * 1.35);
    circle_fit.setMaxIterations(200);
    circle_fit.setInputCloud(cup_cross_section);
    pcl::PointIndices circle_inliers;
    pcl::ModelCoefficients circle_coefficients;
    circle_fit.segment(circle_inliers, circle_coefficients);
    if (circle_coefficients.values.size() < 3 || circle_inliers.indices.size() < 20) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "RANSAC could not fit the cup cylinder (%zu inliers)",
                           circle_inliers.indices.size());
      return;
    }

    const Eigen::Vector3f cup_center =
        plane_point_target + basis_x * circle_coefficients.values[0] +
        basis_y * circle_coefficients.values[1] +
        normal_target * static_cast<float>(cup_height_ * 0.5);

    geometry_msgs::msg::PoseStamped cup_target;
    cup_target.header.frame_id = target_frame_;
    cup_target.header.stamp = depth_msg->header.stamp;
    cup_target.pose.position.x = cup_center.x();
    cup_target.pose.position.y = cup_center.y();
    cup_target.pose.position.z = cup_center.z();
    cup_target.pose.orientation.w = 1.0;
    cup_pose_pub_->publish(cup_target);
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
                         "Cup center in %s: [%.3f, %.3f, %.3f], fitted radius %.3f m (%zu points)",
                         target_frame_.c_str(), cup_target.pose.position.x,
                         cup_target.pose.position.y, cup_target.pose.position.z,
                         circle_coefficients.values[2], circle_inliers.indices.size());
  }

  std::string target_frame_;
  std::string cup_label_;
  double detection_threshold_{0.10};
  double cup_height_{0.0566667};
  double cup_radius_{0.0266667};
  double plane_distance_threshold_{0.012};
  int min_mask_points_{40};
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  message_filters::Subscriber<DetectionArray> detections_sub_;
  message_filters::Subscriber<Image> depth_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr camera_info_sub_;
  CameraInfo::ConstSharedPtr latest_camera_info_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> synchronizer_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr cup_pose_pub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CupPoseEstimator>());
  rclcpp::shutdown();
  return 0;
}
