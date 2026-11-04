#!/bin/bash
# Copy every Mid-360 era recording from the Jetson. Fails loudly, one source at a time.
D=/Users/pranav/Downloads/Megatron_mid360_data; J=jetson1@100.91.139.105; fail=0
pull() { echo "== $1"; rsync -a --partial -e "ssh -o ConnectTimeout=15 -o ServerAliveInterval=15" "$J:$1" "$2" || { echo "FAILED $1"; fail=1; }; }
mkdir -p $D/bags $D/captures $D/extracted $D/logs
pull /mnt/ssd/mid360_captures/ $D/captures/
for f in drive2.npz drive3.npz drive4.npz xc_drive4_dense.npz; do pull /mnt/ssd/tank_tmp/$f $D/extracted/; done
for b in mid360_2026-11-03_01-07-50 mid360_2026-11-03_00-57-07 mid360_2026-11-03_00-05-45 l2_2026-10-19_14-45-46 mid360_2026-11-02_22-31-33; do pull /mnt/ssd/bags/$b $D/bags/; done
for f in $(ssh -o ConnectTimeout=15 $J 'cd /mnt/ssd/Megatron/logs; ls livox_s_2026-1[01]-* fastlio_mid360_2026-11-0* bag_mid360_2026-11-0* drive_v3_2026-11-0*'); do pull /mnt/ssd/Megatron/logs/$f $D/logs/; done
[ $fail = 0 ] && echo PULL_ALL_OK || echo PULL_HAD_FAILURES
du -sh $D/bags $D/captures $D/extracted $D/logs
