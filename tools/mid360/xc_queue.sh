#!/bin/bash
T=/mnt/ssd/tank_tmp
bash $T/xc_replay_dense.sh /mnt/ssd/bags/mid360_2026-11-03_01-07-50 false $T/xc_drive4_sparse.npz 70 > $T/xc_replay_false.log 2>&1
bash $T/xc_replay_dense.sh /mnt/ssd/bags/mid360_2026-11-03_00-57-07 true $T/xc_drive3_dense.npz 150 > $T/xc_replay3_true.log 2>&1
bash $T/lag_watch.sh > $T/xc_lag_watch.log 2>&1
bash $T/lw_clean.sh >> $T/xc_lag_watch.log 2>&1
echo QUEUE_DONE > $T/xc_queue.done
