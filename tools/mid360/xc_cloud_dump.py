#!/usr/bin/env python3
"""Dump /cloud_registered and /Odometry from a replay into one npz."""
import sys, time
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
out, secs = sys.argv[1], float(sys.argv[2])
st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
clouds, stamps, recv, odom = [], [], [], []
rclpy.init(); n = Node("cloud_dump")
def on_c(m):
    off = {f.name: f.offset for f in m.fields}
    a = np.frombuffer(m.data, np.uint8).reshape(m.height * m.width, m.point_step)
    xyz = np.stack([np.frombuffer(a[:, off[k]:off[k]+4].tobytes(), "<f4") for k in "xyz"], 1)
    clouds.append(xyz.astype(np.float32)); stamps.append(st(m)); recv.append(time.time())
def on_o(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    odom.append((time.time(), st(m), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
n.create_subscription(PointCloud2, "/cloud_registered", on_c, QoSProfile(depth=50))
n.create_subscription(Odometry, "/Odometry", on_o, 50)
t0 = time.time(); last = t0
while time.time() - t0 < secs:
    rclpy.spin_once(n, timeout_sec=0.05)
    if clouds and time.time() - recv[-1] > 15: break
sizes = np.array([len(c) for c in clouds])
np.savez(out, pts=np.concatenate(clouds) if clouds else np.zeros((0, 3), np.float32), sizes=sizes,
         stamps=np.array(stamps), recv=np.array(recv), odom=np.array(odom))
print("clouds", len(clouds), "points per cloud p5/p50/p95", np.percentile(sizes, [5, 50, 95]) if len(sizes) else None, "odom", len(odom)); print("saved", out)
