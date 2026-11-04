#!/bin/bash
# Replay a recorded drive through FAST-LIO with a TEMPORARY config, dumping the
# cloud the map would read. Live configs are not touched. Args: bag_dir dense(true|false) out.npz seconds
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp; BAG=$1; DENSE=$2; OUT=$3; SECS=$4
set +u; source $W/tank_env.sh >/dev/null 2>&1
CFG=$T/xc_cfg_$DENSE; mkdir -p $CFG
sed "s/dense_publish_en: false/dense_publish_en: $DENSE/" $W/install/fast_lio/share/fast_lio/config/mid360.yaml > $CFG/mid360.yaml
grep -n dense_publish_en $CFG/mid360.yaml
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { kill -INT -- -"$1" 2>/dev/null; for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 1; }
$T/lw_clean.sh >/dev/null 2>&1
F=$(detach $T/xc_fl_$DENSE.log ros2 launch fast_lio mapping.launch.py config_path:=$CFG config_file:=mid360.yaml rviz:=false); sleep 4
python3 $T/xc_cloud_dump.py $OUT $SECS &
DP=$!; sleep 2
P=$(detach $T/xc_play_$DENSE.log ros2 bag play $BAG --topics /livox/lidar /livox/imu)
wait $DP
stop $P; stop $F; $T/lw_clean.sh >/dev/null 2>&1
grep -c "IMU Initial Done" $T/xc_fl_$DENSE.log; tail -3 $T/xc_fl_$DENSE.log | cut -c1-120
echo finished
