#!/bin/bash
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp; BAG=$(ls -dt /mnt/ssd/bags/mid360_* | head -1)
set +u; source $W/tank_env.sh >/dev/null 2>&1
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { kill -INT -- -"$1" 2>/dev/null; for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 1; }
P=$(detach $T/lr_play.log ros2 bag play $BAG --topics /livox/lidar /livox/imu); sleep 2
F=$(detach $T/lr_fl_R4.log ros2 launch fast_lio mapping.launch.py config_file:=mid360.yaml rviz:=false)
n=0; until grep -q "IMU Initial Done" $T/lr_fl_R4.log 2>/dev/null || [ $n -ge 60 ]; do sleep 0.5; n=$((n+1)); done; sleep 2
rm -rf $T/lr_bag; B=$(detach $T/lr_bag.log ros2 bag record -o $T/lr_bag /livox/lidar /livox/imu /Odometry); sleep 3
echo "R4 replay WITH the recorder running:"; python3 $T/odom_probe.py 25
Q=$(pgrep -x fastlio_mapping | head -1); [ -n "$Q" ] && echo "  fastlio cpu: $(top -b -n1 -p $Q | tail -1 | awk "{print \$9}")%"
stop $B; stop $F; stop $P; sleep 1
python3 - "$T/lr_bag/lr_bag_0.db3" <<"PY"
import sqlite3,sys,numpy as np
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
c=sqlite3.connect(sys.argv[1]).cursor(); tid={n:i for i,n in c.execute("select id,name from topics")}
st=lambda m:m.header.stamp.sec+m.header.stamp.nanosec*1e-9
od=np.array([(ts*1e-9,st(deserialize_message(d,Odometry))) for ts,d in c.execute("select timestamp,data from messages where topic_id=? order by timestamp",(tid["/Odometry"],))])
im=np.array([(ts*1e-9,st(deserialize_message(d,Imu))) for ts,d in c.execute("select timestamp,data from messages where topic_id=? order by timestamp",(tid["/livox/imu"],))])
r=im[:,0][np.searchsorted(im[:,1],od[:,1]).clip(0,len(im)-1)]
late=(od[:,0]-r)*1e3; g=np.diff(od[:,0])*1e3
print("  in the RECORDED bag: odom %d, recv minus when that IMU time arrived, ms p1 %.0f p50 %.0f p99 %.0f | gap ms p50 %.0f p95 %.0f max %.0f"%(len(od),*np.percentile(late,[1,50,99]),*np.percentile(g,[50,95]),g.max()))
PY
rm -rf $T/lr_bag; echo done
