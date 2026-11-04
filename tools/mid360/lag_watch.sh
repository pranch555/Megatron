#!/bin/bash
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp
[ "$(cat /sys/class/net/enP8p1s0/carrier)" = 1 ] && ping -c1 -W1 192.168.1.167 >/dev/null || { echo "NO LIDAR"; exit 1; }
set +u; source $W/tank_env.sh >/dev/null 2>&1
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { local k; kill -INT -- -"$1" 2>/dev/null; for k in $(seq 1 24); do kill -0 "$1" 2>/dev/null || break; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 0.5; kill -KILL -- -"$1" 2>/dev/null; }
drops() { awk "NR>1{s+=\$NF} END{print s+0}" /proc/net/udp; }
for run in 1 2 3 4 5 6; do
  D=$(detach $T/lw_drv.log ros2 launch livox_ros_driver2 msg_MID360s_launch.py)
  n=0; until timeout 4 ros2 topic echo /livox/imu --once >/dev/null 2>&1 || [ $n -ge 8 ]; do n=$((n+1)); done
  F=$(detach $T/lw_fl.log ros2 launch fast_lio mapping.launch.py config_file:=mid360.yaml rviz:=false)
  n=0; until grep -q "IMU Initial Done" $T/lw_fl.log 2>/dev/null || [ $n -ge 30 ]; do sleep 0.5; n=$((n+1)); done; sleep 2
  d0=$(drops); Q=$(pgrep -x fastlio_mapping | head -1); R=$(ps -eo pid,cmd | grep "[l]ivox_ros_driver2_node " | grep -v launch | awk "NR==1{print \$1}")
  echo "run $run: $(python3 $T/odom_probe.py 10 2>&1 | cut -c3-100)"
  echo "    udp drops +$(( $(drops) - d0 )) | fastlio cpu $(top -b -n1 -p $Q | tail -1 | awk "{print \$9}")%, shm maps $(grep -c fastrtps /proc/$Q/maps), udp Recv-Q $(ss -uanp 2>/dev/null | grep "pid=$Q," | awk "{s+=\$2} END{print s+0}"), core $(awk "{print \$39}" /proc/$Q/stat) | driver pid ${R:-?} cpu $(top -b -n1 -p ${R:-1} | tail -1 | awk "{print \$9}")%, shm maps $(grep -c fastrtps /proc/${R:-1}/maps 2>/dev/null), core $(awk "{print \$39}" /proc/${R:-1}/stat)"
  stop $F; stop $D; sleep 1.5
done
echo done
