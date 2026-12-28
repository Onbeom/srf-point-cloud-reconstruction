// 저장한 지도에서 위치를 찾는 중에 지도 자리가 뛰면 (initialpose): 뛰기 전에 본 장이 지도에 없는 벽으로 남지 않는다
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "srf_engine/cloud_io.hpp"
#include "srf_engine/context.hpp"
#include "srf_engine/node.hpp"
#include "srf_engine/qos.hpp"
#include "srf_point_cloud_reconstruction/nodes/point_cloud_reconstruction_node.hpp"
#include "srf_tf/tf_topics.hpp"
#include "test_framework.hpp"

namespace {
using namespace srf_engine;

template <class Done>
bool settles(const Done& done) {
  for (int i = 0; i < 300; ++i) {
    if (done()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return done();
}

struct World {  // 카메라는 odom 에 붙어 있고, 그 앞 1 m 에 벽
  Context context;
  srf_point_cloud_reconstruction::PointCloudReconstructionNode node{
      context, "pcr", {{"device", std::string("cpu")}, {"cloud_topic", std::string("in")}, {"slam_status_topic", std::string("slam_status")}, {"integrate_period", 0.01}, {"odom_timeout", 0.0}}};
  Node io{context, "io"};
  srf_tf::StaticTransformBroadcaster statics{io};
  srf_tf::TransformBroadcaster transforms{io};
  std::mutex mutex;
  float left = 0.0F, right = 0.0F;  // 낸 표면의 x 범위 (비었으면 0 · 0)
  std::size_t shown = 0;
  Subscription<msgs::PointCloud2> watching = io.subscribe<msgs::PointCloud2>(MAP_SURFACE_TOPIC_NAME, [this](const msgs::PointCloud2& m) {
    std::vector<std::array<float, 3>> points;
    std::vector<std::array<std::uint8_t, 3>> colors;
    (void)read_cloud(m, points, colors);
    std::lock_guard<std::mutex> lock(mutex);
    shown = points.size(), left = right = points.empty() ? 0.0F : points[0][0];
    for (const auto& p : points) left = std::min(left, p[0]), right = std::max(right, p[0]);
  }, QOS_LATCHED);

  World() {
    msgs::TransformStamped camera;
    camera.header.frame_id = "odom", camera.child_frame_id = "camera", camera.transform.rotation = {0.0, 0.0, 0.0, 1.0};
    statics.send_transform(camera);
  }
  void mode(const std::string& name) { io.publish("slam_status", msgs::String{name}, QOS_LATCHED); }
  void map_at(double x, double from, double to) {  // map → odom
    for (double stamp = from; stamp <= to + 1e-9; stamp += 0.05) {
      msgs::TransformStamped t;
      t.header = {stamp, "map"}, t.child_frame_id = "odom", t.transform.translation = {x, 0.0, 0.0}, t.transform.rotation = {0.0, 0.0, 0.0, 1.0};
      transforms.send_transform(t);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  void see(double stamp) {
    std::vector<std::array<float, 3>> points;
    for (int a = -60; a <= 60; ++a)
      for (int b = -40; b <= 40; ++b) points.push_back({static_cast<float>(a) * 0.006F, static_cast<float>(b) * 0.006F, 1.0F});
    io.publish("in", make_cloud(points, {}, "camera", stamp));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  }
  bool wall_only_near(float x) {
    std::lock_guard<std::mutex> lock(mutex);
    return shown > 100 && left > x - 0.6F && right < x + 0.6F;
  }
};
}  // namespace

SRF_TEST(reconstruction_forgets_what_was_seen_before_the_robot_was_placed_on_the_map) {
  World world;
  world.mode("localization");
  world.map_at(0.0, 0.5, 1.5);  // 불러온 지도에서 아직 엉뚱한 자리
  for (const double stamp : {0.8, 0.9, 1.0}) world.see(stamp);  // 한 장으로는 표면이 안 나온다 (min_weight)
  CHECK(settles([&] { return world.wall_only_near(0.0F); }));
  world.map_at(3.0, 1.55, 3.0);  // initialpose: 3 m 옆이었다
  world.see(1.2);                // 늦게 온 앞의 장
  world.see(2.0);
  world.see(2.5);
  world.see(1.4);
  world.see(2.9);
  CHECK(settles([&] { return world.wall_only_near(3.0F); }));
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // 마지막 장까지 표면에 담긴 뒤에도
  CHECK(world.wall_only_near(3.0F));
}

SRF_TEST(reconstruction_keeps_the_map_while_localization_corrects_a_little) {
  World world;
  world.mode("localization");
  world.map_at(0.0, 0.5, 1.5);
  for (const double stamp : {0.8, 0.9, 1.0}) world.see(stamp);  // 한 장으로는 표면이 안 나온다 (min_weight)
  CHECK(settles([&] { return world.wall_only_near(0.0F); }));
  const auto before = world.node.stats().clouds;
  world.map_at(0.05, 1.55, 3.0);
  world.see(2.0);
  world.see(2.5);
  CHECK(settles([&] { return world.node.stats().clouds >= before + 2; }));  // 비우지 않고 이어 쌓는다
}
