#!/bin/bash
# Same drive through FAST-LIO with point_filter_num 1, dense cloud. Live configs untouched.
# Records FAST-LIO CPU beside it, so the cost is measured rather than assumed.
W=/mnt/ssd/tank_ros_ws; T=/mnt/ssd/tank_tmp; BAG=/mnt/ssd/bags/mid360_2026-11-03_01-07-50
set +u; source $W/tank_env.sh >/dev/null 2>&1
for PF in 3 1; do
CFG=$T/xc_cfg_pf$PF; mkdir -p $CFG
sed -e "s/dense_publish_en: false/dense_publish_en: true/" -e "s/point_filter_num: 3/point_filter_num: $PF/" $W/install/fast_lio/share/fast_lio/config/mid360.yaml > $CFG/mid360.yaml
detach() { python3 -c "import os,signal,sys
signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid()
log=os.open(sys.argv[1], os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644); os.dup2(log,1); os.dup2(log,2)
os.execvp(sys.argv[2], sys.argv[2:])" "$@" & echo $!; }
stop() { kill -INT -- -"$1" 2>/dev/null; for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.25; done; kill -TERM -- -"$1" 2>/dev/null; sleep 1; }
bash $T/lw_clean.sh >/dev/null 2>&1
F=$(detach $T/xc_fl_pf$PF.log ros2 launch fast_lio mapping.launch.py config_path:=$CFG config_file:=mid360.yaml rviz:=false); sleep 4
python3 $T/xc_cloud_dump.py $T/xc_drive4_pf$PF.npz 200 > $T/xc_dump_pf$PF.log 2>&1 &
DP=$!; sleep 2
P=$(detach $T/xc_play_pf$PF.log ros2 bag play $BAG --topics /livox/lidar /livox/imu)
sleep 30; Q=$(pgrep -x fastlio_mapping | head -1)
: > $T/xc_cpu_pf$PF.log
for i in $(seq 1 40); do top -b -n1 -p $Q | tail -1 | awk '{print $9}' >> $T/xc_cpu_pf$PF.log; sleep 3; done
wait $DP; stop $P; stop $F; bash $T/lw_clean.sh >/dev/null 2>&1
done
echo ALLPTS_DONE > $T/xc_allpts.done
