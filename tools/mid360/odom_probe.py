import sys, time, rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
import numpy as np
secs = float(sys.argv[1]); rows = []; imu = [0.0]
st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec*1e-9
rclpy.init(); n = Node("odom_probe")
n.create_subscription(Imu, "/livox/imu", lambda m: imu.__setitem__(0, st(m)), 100)
n.create_subscription(Odometry, "/Odometry", lambda m: rows.append((time.time(), st(m), imu[0])), 50)
t0 = time.time()
while time.time() - t0 < secs: rclpy.spin_once(n, timeout_sec=0.05)
a = np.array(rows)
if len(a) < 5: print("  no odom", len(a)); sys.exit()
a = a[len(a)//3:]
late = (a[:,2]-a[:,1])*1e3; g = np.diff(a[:,0])*1e3
print("  n %d rate %.2f Hz | age vs newest IMU, ms p1 %.0f p50 %.0f p99 %.0f | gap ms p50 %.0f p95 %.0f max %.0f" % (len(a), (len(a)-1)/(a[-1,0]-a[0,0]), *np.percentile(late,[1,50,99]), *np.percentile(g,[50,95]), g.max()))
