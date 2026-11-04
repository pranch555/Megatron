#!/bin/bash
W=/mnt/ssd/tank_ros_ws; C=$W/install/fast_lio/share/fast_lio/config; T=/mnt/ssd/tank_tmp; BAG=$(ls -dt /mnt/ssd/bags/mid360_* | head -1)
set +u; source $W/tank_env.sh >/dev/null 2>&1
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { kill -INT -- -"$1" 2>/dev/null; for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 1; }
trial() { # name yaml seconds
  P=$(detach $T/lr_play.log ros2 bag play $BAG --topics /livox/lidar /livox/imu); sleep 2
  F=$(detach $T/lr_fl_$1.log ros2 launch fast_lio mapping.launch.py config_file:=$2 rviz:=false)
  n=0; until grep -q "IMU Initial Done" $T/lr_fl_$1.log 2>/dev/null || [ $n -ge 60 ]; do sleep 0.5; n=$((n+1)); done; sleep 2
  echo "$1:"; python3 $T/odom_probe.py $3
  Q=$(pgrep -x fastlio_mapping | head -1); [ -n "$Q" ] && echo "  fastlio cpu: $(top -b -n1 -p $Q | tail -1 | awk "{print \$9}")%  busy threads $(top -H -b -n1 -p $Q | awk "NR>7 && \$9>5{c++} END{print c+0}")"
  stop $F; stop $P; sleep 1
}
sed -E "s/^( *filter_size_surf:).*/\1 0.5/; s/^( *filter_size_map:).*/\1 0.5/" $C/mid360.yaml > $C/mid360_t_f05.yaml
sed -E "s/^( *point_filter_num:).*/\1 6/" $C/mid360.yaml > $C/mid360_t_p6.yaml
trial R1_current mid360.yaml 20
trial R2_voxel_0.5 mid360_t_f05.yaml 20
trial R3_every_6th_point mid360_t_p6.yaml 20
rm -f $C/mid360_t_f05.yaml $C/mid360_t_p6.yaml; echo done
