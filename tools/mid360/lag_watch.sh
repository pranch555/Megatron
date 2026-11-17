#!/bin/bash
# Why is FAST-LIO's pose 1.3 s late on some starts? (MID360_PLAN 5, CLAUDE.md 40.5)
# Six fresh starts of the Livox driver and FAST-LIO, each measured: pose age (p50
# behind the IMU), UDP drops, CPU, shared memory maps and the core each ran on.
# Clean starts read 17-31 ms and late ones 1319-1353 ms; nothing so far has told
# them apart. Run it with the AMR PARKED and nothing else running (no
# ./run_tank.sh), about 6 minutes:
#
#   cd /mnt/ssd/Megatron && bash tools/mid360/lag_watch.sh
#
# Every start's logs go to logs/lag_watch_<stamp>/, and the last line counts
# clean against late by run_tank.sh's own bar (100 ms).
W=/mnt/ssd/tank_ros_ws; M=/mnt/ssd/Megatron
T=$M/logs/lag_watch_$(date +%Y-%m-%d_%H-%M-%S); mkdir -p "$T"
[ "$(cat /sys/class/net/enP8p1s0/carrier)" = 1 ] && ping -c1 -W1 192.168.1.167 >/dev/null || { echo "NO LIDAR"; exit 1; }
if pgrep -x fastlio_mapping >/dev/null || pgrep -f "[l]ivox_ros_driver2_node" >/dev/null; then
  echo "the driver or FAST-LIO is already running: stop ./run_tank.sh first"; exit 1
fi
set +u; source $W/tank_env.sh >/dev/null 2>&1
clean=0; late=0; unread=0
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
  probe=$(python3 $M/tools/mid360/odom_probe.py 10 2>&1)
  echo "run $run: $(echo "$probe" | cut -c3-100)" | tee -a "$T/summary.txt"
  age=$(echo "$probe" | sed -nE 's/.*ms p1 -?[0-9]+ p50 (-?[0-9]+) p99.*/\1/p' | head -1)
  if [ -z "$age" ]; then unread=$((unread+1)); elif [ "$age" -lt 100 ]; then clean=$((clean+1)); else late=$((late+1)); fi
  echo "    udp drops +$(( $(drops) - d0 )) | fastlio cpu $(top -b -n1 -p $Q | tail -1 | awk "{print \$9}")%, shm maps $(grep -c fastrtps /proc/$Q/maps), udp Recv-Q $(ss -uanp 2>/dev/null | grep "pid=$Q," | awk "{s+=\$2} END{print s+0}"), core $(awk "{print \$39}" /proc/$Q/stat) | driver pid ${R:-?} cpu $(top -b -n1 -p ${R:-1} | tail -1 | awk "{print \$9}")%, shm maps $(grep -c fastrtps /proc/${R:-1}/maps 2>/dev/null), core $(awk "{print \$39}" /proc/${R:-1}/stat)"
  stop $F; stop $D; sleep 1.5
done
echo "starts: $clean clean, $late late (p50 100 ms or more), $unread unreadable. Logs in $T" | tee -a "$T/summary.txt"
