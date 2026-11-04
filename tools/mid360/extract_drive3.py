#!/usr/bin/env python3
"""Pull /Odometry, /livox/imu, /livox/lidar stamps and the wheel log into one npz."""
import json, sqlite3, struct, sys, time, urllib.request
import numpy as np
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
BAG = sys.argv[1]; LOG = sys.argv[2]; OUT = sys.argv[3]
# 1. the clock: wall - state t, freshest of many fast samples, and log t - state t
rows = []; last = None
for i in range(400):
    t0 = time.time(); s = json.load(urllib.request.urlopen("http://127.0.0.1:8080/api/state", timeout=1)); t1 = time.time()
    rows.append((t0 + t1) / 2 - s["t"]); last = s; time.sleep(0.004)
rows.sort(); wall_minus_state = rows[0]
step_s, t_s = last["step"], last["t"]
time.sleep(1.0)
log_minus_state = None
with open(LOG) as f:
    f.seek(0, 2); f.seek(max(0, f.tell() - 3000000))
    f.readline()
    for line in f:
        if ("\"step\":%d," % step_s) in line:
            r = json.loads(line); log_minus_state = r["t"] - t_s; break
print("wall-state min %.4f p50 %.4f; log-state %s" % (rows[0], rows[len(rows)//2], log_minus_state))
wall_minus_log = wall_minus_state - (log_minus_state or 0.0)
# 2. the bag
db = sqlite3.connect(BAG); c = db.cursor()
tid = {n: i for i, n in c.execute("select id,name from topics")}
od = []
for ts, d in c.execute("select timestamp,data from messages where topic_id=? order by timestamp", (tid["/Odometry"],)):
    m = deserialize_message(d, Odometry); p = m.pose.pose.position; q = m.pose.pose.orientation
    od.append((ts * 1e-9, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
imu = []
for ts, d in c.execute("select timestamp,data from messages where topic_id=? order by timestamp", (tid["/livox/imu"],)):
    m = deserialize_message(d, Imu); g = m.angular_velocity; a = m.linear_acceleration
    imu.append((ts * 1e-9, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, g.x, g.y, g.z, a.x, a.y, a.z))
li = []
for ts, d in c.execute("select timestamp,substr(data,1,80) from messages where topic_id=? order by timestamp", (tid["/livox/lidar"],)):
    sec, nsec = struct.unpack_from("<iI", d, 4)
    n = struct.unpack_from("<I", d, 12)[0]; o = 16 + n
    o += (-(o - 4)) % 8
    tb = struct.unpack_from("<Q", d, o)[0]; pn = struct.unpack_from("<I", d, o + 8)[0]
    li.append((ts * 1e-9, sec + nsec * 1e-9, tb * 1e-9, pn))
od = np.array(od); imu = np.array(imu); li = np.array(li)
print("odom", od.shape, "imu", imu.shape, "lidar", li.shape)
# 3. the wheel log, every step
K = []; ph = {}; md = {}; st = {}; vs = {}
last_i2c = None
def code(d, x): return d.setdefault(str(x), len(d))
import os
with open(LOG) as f:
    f.seek(max(0, os.path.getsize(LOG) - 150000000)); f.readline()
    for line in f:
        if not line.startswith("{\"type\":\"step\""): continue
        r = json.loads(line); e = r.get("enc") or [float("nan")] * 2
        K.append((r["t"], r["step"], code(ph, r["phase"]), code(md, r["mode"]), r["x"], r["y"], r["yaw"], r["v"], r["w"], r["wl"], r["wr"], e[0], e[1], code(st, r["state"]), code(vs, r.get("vsrc")), (r.get("tms") or {}).get("loop", float("nan"))))
        last_i2c = r.get("i2c")
K = np.array(K)
np.savez(OUT, odom=od, imu=imu, lidar=li, log=K, wall_minus_log=wall_minus_log, phases=json.dumps(ph), modes=json.dumps(md), states=json.dumps(st), vsrcs=json.dumps(vs), i2c=json.dumps(last_i2c))
print("log", K.shape, "i2c", last_i2c, "phases", ph, "states", st, "vsrc", vs); print("saved", OUT)
