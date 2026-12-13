#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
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
using Image = sensor_msgs::msg::Image;
using CameraInfo = sensor_msgs::msg::CameraInfo;
using SyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

class CupPoseEstimator : public rclcpp::Node {
 public:
  CupPoseEstimator()
      : Node("cup_pose_estimator"),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_),
        mask_sub_(this, "mask", rmw_qos_profile_sensor_data),
        depth_sub_(this, "depth_image", rmw_qos_profile_sensor_data) {
    target_frame_ = declare_parameter<std::string>("target_frame", "fr3_link0");
    cup_height_ = declare_parameter<double>("cup_height", 0.0566667);
    cup_radius_ = declare_parameter<double>("cup_radius", 0.0266667);
    plane_distance_threshold_ = declare_parameter<double>("plane_distance_threshold", 0.006);
    min_mask_points_ = declare_parameter<int>("min_mask_points", 40);

    cup_pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("cup_pose", 10);
    camera_info_sub_ = create_subscription<CameraInfo>(
        "camera_info", rclcpp::SensorDataQoS(),
        std::bind(&CupPoseEstimator::on_camera_info, this, std::placeholders::_1));

    synchronizer_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(10), mask_sub_, depth_sub_);
    synchronizer_->registerCallback(
        std::bind(&CupPoseEstimator::process, this, std::placeholders::_1,
                  std::placeholders::_2));
    RCLCPP_INFO(get_logger(), "Cup pose estimator targets frame '%s'", target_frame_.c_str());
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
    const double x_distorted = (u - cx) / fx;
    const double y_distorted = (v - cy) / fy;
    double x = x_distorted;
    double y = y_distorted;
    const auto& d = info.d;
    if (info.distortion_model == "plumb_bob" ||
        info.distortion_model == "rational_polynomial") {
      if (!d.empty()) {
        const double k1 = d[0];
        const double k2 = d.size() > 1 ? d[1] : 0.0;
        const double p1 = d.size() > 2 ? d[2] : 0.0;
        const double p2 = d.size() > 3 ? d[3] : 0.0;
        const double k3 = d.size() > 4 ? d[4] : 0.0;
        const double k4 = d.size() > 5 ? d[5] : 0.0;
        const double k5 = d.size() > 6 ? d[6] : 0.0;
        const double k6 = d.size() > 7 ? d[7] : 0.0;
        for (int iteration = 0; iteration < 8; ++iteration) {
          const double r2 = x * x + y * y;
          const double r4 = r2 * r2;
          const double r6 = r4 * r2;
          const double numerator = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
          const double denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
          const double radial = numerator / denominator;
          if (!std::isfinite(radial) || std::abs(radial) < 1e-9) {
            return false;
          }
          const double tangential_x = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
          const double tangential_y = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
          x = (x_distorted - tangential_x) / radial;
          y = (y_distorted - tangential_y) / radial;
        }
      }
    } else if (info.distortion_model == "equidistant") {
      if (d.size() < 4) {
        return false;
      }
      const double distorted_radius = std::hypot(x_distorted, y_distorted);
      if (distorted_radius > 1e-12) {
        const double k1 = d[0], k2 = d[1], k3 = d[2], k4 = d[3];
        double theta = distorted_radius;
        for (int iteration = 0; iteration < 8; ++iteration) {
          const double t2 = theta * theta;
          const double t4 = t2 * t2;
          const double t6 = t4 * t2;
          const double t8 = t4 * t4;
          const double value = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)
                               - distorted_radius;
          const double derivative = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 +
                                    7.0 * k3 * t6 + 9.0 * k4 * t8;
          if (!std::isfinite(derivative) || std::abs(derivative) < 1e-9) {
            return false;
          }
          theta -= value / derivative;
        }
        const double scale = std::tan(theta) / distorted_radius;
        x = x_distorted * scale;
        y = y_distorted * scale;
      }
    } else if (!d.empty()) {
      return false;
    }
    point.x = static_cast<float>(x * depth);
    point.y = static_cast<float>(y * depth);
    point.z = depth;
    return finite_point(point);
  }

  void process(const Image::ConstSharedPtr& mask_msg,
               const Image::ConstSharedPtr& depth_msg) {
    const auto info = latest_camera_info_;
    if (!info) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Waiting for camera calibration info");
      return;
    }
    cv_bridge::CvImageConstPtr cv_mask;
    cv_bridge::CvImageConstPtr cv_depth;
    try {
      cv_mask = cv_bridge::toCvShare(mask_msg, "mono8");
      cv_depth = cv_bridge::toCvShare(depth_msg, depth_msg->encoding);
    } catch (const cv_bridge::Exception& error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Mask/depth conversion failed: %s", error.what());
      return;
    }
    if (depth_msg->encoding != "32FC1" && depth_msg->encoding != "16UC1") {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "Unsupported depth encoding '%s'", depth_msg->encoding.c_str());
      return;
    }

    const int width = depth_msg->width;
    const int height = depth_msg->height;
    if (mask_msg->width != depth_msg->width || mask_msg->height != depth_msg->height) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                           "Cup mask and depth image dimensions differ");
      return;
    }
    cv::Mat mask = cv_mask->image;
    std::vector<cv::Point> mask_pixels;
    cv::findNonZero(mask, mask_pixels);
    if (mask_pixels.size() < static_cast<size_t>(min_mask_points_)) {
      return;
    }
    const cv::Rect bounds = cv::boundingRect(mask_pixels);

    const int center_u = bounds.x + bounds.width / 2;
    const int center_v = bounds.y + bounds.height / 2;
    const int half_width = std::max(25, static_cast<int>(bounds.width * 0.85));
    const int half_height = std::max(25, static_cast<int>(bounds.height * 0.85));
    const int x0 = std::max(0, center_u - half_width);
    const int x1 = std::min(width - 1, center_u + half_width);
    const int y0 = std::max(0, center_v - half_height);
    const int y1 = std::min(height - 1, center_v + half_height);

    auto background = std::make_shared<Cloud>();
    auto foreground = std::make_shared<Cloud>();
    for (int v = y0; v <= y1; ++v) {
      for (int u = x0; u <= x1; ++u) {
        const float z = depth_at(cv_depth->image, v, u, depth_msg->encoding);
        pcl::PointXYZ point;
        if (!project_pixel(u, v, z, *info, point)) {
          continue;
        }
        if (mask.at<uint8_t>(v, u) != 0) {
          foreground->push_back(point);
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
    // The cup is tapered, so the visible middle-wall cross-section can be
    // appreciably smaller than the configured mouth radius.
    circle_fit.setRadiusLimits(cup_radius_ * 0.50, cup_radius_ * 1.35);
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
  double cup_height_{0.0566667};
  double cup_radius_{0.0266667};
  double plane_distance_threshold_{0.012};
  int min_mask_points_{40};
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  message_filters::Subscriber<Image> mask_sub_;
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
