#!/bin/bash
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp
[ "$(cat /sys/class/net/enP8p1s0/carrier)" = 1 ] && ping -c1 -W1 192.168.1.167 >/dev/null || { echo "NO LIDAR"; exit 1; }
set +u; source $W/tank_env.sh >/dev/null 2>&1
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { kill -INT -- -"$1" 2>/dev/null; for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 1; }
fresh_driver() { D=$(detach $T/ld_drv.log ros2 launch livox_ros_driver2 msg_MID360s_launch.py); until timeout 4 ros2 topic echo /livox/imu --once >/dev/null 2>&1; do sleep 0.2; done; }
start_fl() { F=$(detach $T/ld_fl_$1.log ros2 launch fast_lio mapping.launch.py config_file:=mid360.yaml rviz:=false); until grep -q "IMU Initial Done" $T/ld_fl_$1.log 2>/dev/null; do sleep 1; done; }
finish() { stop $F; stop $D; sleep 2; }
echo "E: echo /Odometry during startup, nothing else"
fresh_driver; start_fl E; until timeout 4 ros2 topic echo /Odometry --once >/dev/null 2>&1; do :; done; python3 $T/odom_probe.py 15; finish
echo "F: echo, then the recorder under timeout, as the script does"
fresh_driver; start_fl F; until timeout 4 ros2 topic echo /Odometry --once >/dev/null 2>&1; do :; done; rm -rf $T/ld_bag; B=$(detach $T/ld_bag.log timeout -s INT 600 ros2 bag record -o $T/ld_bag /livox/lidar /livox/imu /Odometry); sleep 3; python3 $T/odom_probe.py 15; stop $B; finish
echo "G: no echo, 2 s wait, then the recorder under timeout"
fresh_driver; start_fl G; sleep 2; rm -rf $T/ld_bag; B=$(detach $T/ld_bag.log timeout -s INT 600 ros2 bag record -o $T/ld_bag /livox/lidar /livox/imu /Odometry); sleep 3; python3 $T/odom_probe.py 15; stop $B; finish
echo "H: no echo, recorder started IMMEDIATELY after IMU Initial Done"
fresh_driver; start_fl H; rm -rf $T/ld_bag; B=$(detach $T/ld_bag.log ros2 bag record -o $T/ld_bag /livox/lidar /livox/imu /Odometry); sleep 3; python3 $T/odom_probe.py 15; stop $B; finish
echo "I: as A again, to prove the control still reads clean"
fresh_driver; start_fl I; sleep 2; python3 $T/odom_probe.py 15; finish
rm -rf $T/ld_bag; echo done
