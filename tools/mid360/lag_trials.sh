#!/bin/bash
W=/mnt/ssd/tank_ros_ws; C=$W/install/fast_lio/share/fast_lio/config; T=/mnt/ssd/tank_tmp
[ "$(cat /sys/class/net/enP8p1s0/carrier)" = 1 ] && ping -c1 -W1 192.168.1.167 >/dev/null || { echo "NO LIDAR"; exit 1; }
set +u; source $W/tank_env.sh >/dev/null 2>&1
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { kill -INT -- -"$1" 2>/dev/null; for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 1; }
D=$(detach $T/lt_drv.log ros2 launch livox_ros_driver2 msg_MID360s_launch.py)
until timeout 4 ros2 topic echo /livox/imu --once >/dev/null 2>&1; do sleep 0.5; done; echo "driver up"
trial() { # name yaml seconds [bag]
  F=$(detach $T/lt_fl_$1.log ros2 launch fast_lio mapping.launch.py config_file:=$2 rviz:=false)
  until grep -q "IMU Initial Done" $T/lt_fl_$1.log 2>/dev/null; do sleep 0.5; done; sleep 2
  B=""; [ -n "${4:-}" ] && { rm -rf $T/lt_bag; B=$(detach $T/lt_bag.log ros2 bag record -o $T/lt_bag /livox/lidar /livox/imu /Odometry); sleep 2; }
  echo "$1:"; python3 $T/odom_probe.py $3
  P=$(pgrep -x fastlio_mapping | head -1); [ -n "$P" ] && { echo "  fastlio cpu now: $(top -b -n1 -p $P | tail -1 | awk "{print \$9}")%  threads busy: $(top -H -b -n1 -p $P | awk "NR>7 && \$9>5{c++} END{print c+0}")"; }
  [ -n "$B" ] && stop $B; stop $F; sleep 1
}
sed -E "s/^( *filter_size_surf:).*/\1 0.5/; s/^( *filter_size_map:).*/\1 0.5/" $C/mid360.yaml > $C/mid360_t_f05.yaml
sed -E "s/^( *point_filter_num:).*/\1 6/" $C/mid360.yaml > $C/mid360_t_p6.yaml
trial A_current_no_bag mid360.yaml 20
trial B_current_with_bag mid360.yaml 20 bag
trial C_voxel_0.5_no_bag mid360_t_f05.yaml 20
trial D_every_6th_point_no_bag mid360_t_p6.yaml 20
stop $D; rm -f $C/mid360_t_f05.yaml $C/mid360_t_p6.yaml; rm -rf $T/lt_bag; echo done
