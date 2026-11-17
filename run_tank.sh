#!/usr/bin/env bash
#
# run_tank.sh - bring the whole tank up with one command.
#
#   ./run_tank.sh              live map on the console, motors DISABLED
#   ./run_tank.sh --drive      the same, with the motors armed
#
# 2026-11-02: THE LIDAR IS OPTIONAL, AND IT IS OFF BY DEFAULT. The Unitree L2 is
# gone and the Mid-360 has no FAST-LIO chain yet (MID360_PLAN section 0), so the
# default is --lidar none: no LiDAR needed at all, no driver, no FAST-LIO, the
# console up in seconds, and the AMR driven BY HAND from it. The pose comes from
# the wheels, nothing stops the AMR for obstacles, and goals are refused.
# --lidar l2 starts the old L2 and FAST-LIO chain described below.
#
# 2026-11-05: --lidar mid360 IS THE CHAIN THAT LETS THE POLICY DRIVE AGAIN
# (CLAUDE.md 44.1). The Livox driver, a check that the AMR rests where its
# level calibration says, FAST-LIO on mid360.yaml, a pose age probe that
# restarts the pair until a start is clean (the 1.3 s delay of MID360_PLAN 5
# flips between driver starts), then the control node with the Mid-360's
# calibration files, which it refuses to run without. The policy is
# tank_api.DEPLOYED_CKPT, the Mid-360 model. Goals are accepted.
#
# 2026-11-17: EVERY --lidar mid360 RUN IS RECORDED. /livox/lidar, /livox/imu
# and /Odometry go to /mnt/ssd/bags/mid360_<stamp> from the moment the pose is
# clean, so a drive whose position goes wrong can be replayed through
# FAST-LIO afterwards (CLAUDE.md 48: the 2026-11-09 drive could not be).
# It stops by itself after --record-minutes (60), refuses to start with under
# 20 GB free, and Ctrl-C closes it FIRST so it is never cut off mid-write.
# --no-record leaves it out. tools/mid360/bag_record.sh does the work.
#
# 2026-08-23: obs 13/14 now come from the ENCODERS by default, differenced
# over 150 ms. Until this change the policy's sense of its own rotation was a
# model of its own COMMAND, which the drive logs measured reading 1.3-1.5
# rad/s while the chassis turned at 0.25-1.05. Pass --vel-source model to get
# the old behaviour back for an A/B. Check the drive log's `vsrc` field to see
# which one actually ran; it falls back to the model whenever the encoder
# window is cold or the read fails. See CLAUDE.md 17.3.
#
# With --lidar l2 it starts the three things that must run, in the one order
# that works, and waits for each to be genuinely ready before starting the next:
#
#   1. the Unitree L2 driver          publishes /unilidar/cloud + /unilidar/imu
#   2. FAST-LIO2                      publishes /Odometry + /cloud_registered
#   3. control_node_v3.py             the policy, the map and the web console
#
# and, first and alongside them, the rest of the frontend:
#
#   0. twin_server.py on :8090        the doors page at /, the warehouse,
#                                     weld and room twins (CLAUDE.md 29-33)
#
# The twins need nothing from the AMR, so they come up before the LiDAR and
# the doors page is there to open while the LiDAR is still spinning up.
# --no-twin leaves them out. One that is already running is reused, not
# replaced, and is left running on exit; one started here stops with Ctrl-C.
# The ROOM twin follows the AMR live and a tap on its floor can send the AMR
# there (CLAUDE.md 36, 37); --twin-view-only starts it watch-only. --token is
# handed to the twin server too, or it could neither follow nor drive.
#
# START ORDER IS NOT COSMETIC. Started into silence FAST-LIO stalls at
# "Node init finished" forever, never reaches "IMU Initial Done", and never
# recovers when data appears later. It has to be restarted. So this script
# refuses to start FAST-LIO until the LiDAR topics are actually live, and
# refuses to start the control node until /Odometry actually carries a message.
#
# Ctrl-C once shuts all of it down in reverse order (twins last, and only
# if this script started them).

set -uo pipefail

# ---------------------------------------------------------------- paths
# TANK_HOME, not TANK_DIR: tank_env.sh exports its own stale TANK_DIR that
# points at an old Desktop copy, and sourcing it would clobber ours.
# /mnt/ssd/Megatron, NOT /mnt/ssd/simTankJetson101. The old tree is the
# pre-2026-08-20-evening copy and it is WRONG for the v3 policy in two silent
# ways: SENSOR_DEAD_ZONE_M is 0.15 there against the 0.36 this model trained
# under (CLAUDE.md 14.8), and its tank_runtime_v3.py still takes the
# WORLD-frame req_heading that CLAUDE.md 14.1 records as the defect this
# model was retrained to fix. Neither would raise; both would just drive
# badly. Megatron is the tree the checkpoint was trained from.
TANK_HOME=/mnt/ssd/Megatron
ROS_ENV=/mnt/ssd/tank_ros_ws/tank_env.sh
VENV_PY=/mnt/ssd/tank_venv/bin/python
# 2026-11-05: THE MID-360 MODEL, 2026-11-05_21-37-48/model_1999. Trained on
# commit 4099f84, the sim matched to the Mid-360 and the motor chain
# (CLAUDE.md 41, 43): laptop to iteration 900, then Colab to 1999. Not the
# August model_1999; the run folder is what tells them apart. Same contract
# as model_4000 (258 inputs, 2 actions, gimbal off), so the node needs no
# other change to load it, and it needs cmd_lead ON, which is the default.
# Graded frozen in tank_api.DEPLOYED_CKPT's record. --lidar mid360 is the
# chain that runs it (CLAUDE.md 44.1); --lidar none drives by hand and
# refuses goals, and --lidar l2 starts a sensor that is no longer fitted.
#
# 2026-10-15: model_4000 AGAIN, ON INSTRUCTION. The Intel D455 was removed
# from the AMR, and model_3400 below trained with a live camera channel and
# two gimbal outputs, so without the camera it drives on inputs that never
# fire. model_4000 is 258 inputs, 2 actions, no camera, no gimbal: the AMR
# as it now is. tank_api.DEPLOYED_CKPT carries the measurements behind the
# choice over model_3000. Everything from here to CKPT is the record of the
# model_3400 period, 2026-09-09 to 2026-10-15.
#
# 263-dim v3 policy, and it AIMS THE CAMERA. model_3400 (2026-09-09) is the
# first policy on the gimbal contract, which is why it supersedes
# model_4000 - a different observation and action width, not just newer
# weights:
#
#   model_4000      258 inputs, 2 actions      v, w
#   model_3400      263 inputs, 4 actions      v, w, pan, tilt
#
# Nothing here has to be told which: the checkpoint RECORDS its own contract
# ("gimbal": "learned", obs_dim 263, n_act 4) and control_node_v3 reads it
# and configures the stack from it. The banner prints what it found.
#
# It keeps everything model_4000 had - the section 25 rooms (1.8 to 7.5 m,
# short side then long, so 29.2% are at or under the real 2.44 m corridor),
# the modelled SAFETY VETO, the modelled BODY ERASER, the low channel off on
# both sides - and it is still phase 1: 4096 envs, --max_level 4, STATIC
# ROOMS ONLY, no dynamic obstacles and no map lies.
#
# Measured from the two runs' own event files, both AT the level-4 cap:
#
#                      model_4000    model_3400
#   success_rate          82.1%         87.2%
#   bump_rate             17.5%         14.7%
#   goals_reached          3.39          3.50
#
# Better on every comparable metric while carrying two more action
# dimensions. mean_reward is NOT comparable across the two contracts - the
# newer one includes W_LOOK, the aiming term.
#
# Flat from about iteration 2000; the run stopped at 3405 without a final
# checkpoint, so this file is 5 iterations shy of the end of a curve that
# had been flat for 1400.
#
# NOT graded frozen and NOT driven. Phase 2 (--resume_ckpt, --max_level 7,
# movers and map lies) has still never been trained, so this policy has
# never seen a moving obstacle.
#
# THE GIMBAL IS A SEPARATE FLAG. This names the policy; --gimbal PORT is
# what gives it something to aim. Without it the tank drives correctly and
# its two aim outputs go nowhere, which the banner says.
#
# Superseded model_4000 from 2026-09-09; superseded BY it again 2026-10-15.
#
# KEEP THIS IN STEP WITH tank_api.DEPLOYED_CKPT. It is passed explicitly so
# an operator reading this file can see which policy is about to drive, but
# that makes it a SECOND copy of the path, which is how CLAUDE.md 18.1
# happened. verify_fixlists 21.1 fails if the two ever disagree.
CKPT=checkpoints/2026-11-05_21-37-48/model_1999.pt
LIDAR_IF=enP8p1s0
I2C_BUS=7
FASTLIO_CFG=unilidar_l2.yaml
# The ROS workspace, and the ONE value in it this repo cannot function without.
# See check_fastlio_blind below for why 0.15 and not something larger.
FASTLIO_WS=/mnt/ssd/tank_ros_ws
BLIND_MAX=0.15
PORT=8080
# twin_server.py: the doors page and the three twins (CLAUDE.md 33.1).
TWIN_PORT=8090

STAMP=$(date +%Y-%m-%d_%H-%M-%S)
LOG_DIR="$TANK_HOME/logs"
LIDAR_LOG="$LOG_DIR/lidar_$STAMP.log"
FASTLIO_LOG="$LOG_DIR/fastlio_$STAMP.log"

DRIVE=0
RESTART=0
LIDAR_MODE=none
USE_RVIZ=0
SKIP_CHECKS=0
START_TWIN=1
TWIN_VIEW_ONLY=0
CONSOLE_TOKEN=""
RECORD=1
RECORD_MINUTES=60
BAG_ROOT=/mnt/ssd/bags
PASSTHRU=()

# ---------------------------------------------------------------- args
while [ $# -gt 0 ]; do
    case "$1" in
        --drive)       DRIVE=1; shift ;;
        --restart)     RESTART=1; shift ;;
        --lidar)       LIDAR_MODE="${2:-}"; shift; [ $# -gt 0 ] && shift ;;
        --rviz)        USE_RVIZ=1; shift ;;
        --skip-checks) SKIP_CHECKS=1; shift ;;
        --no-twin)     START_TWIN=0; shift ;;
        --twin-view-only) TWIN_VIEW_ONLY=1; shift ;;
        --no-record)   RECORD=0; shift ;;
        --record-minutes) RECORD_MINUTES="${2:-}"; shift; [ $# -gt 0 ] && shift ;;
        --token)       CONSOLE_TOKEN="$2"; PASSTHRU+=(--token "$2"); shift 2 ;;
        --checkpoint)  CKPT="$2"; shift 2 ;;
        --port)        PORT="$2"; PASSTHRU+=(--port "$2"); shift 2 ;;
        -h|--help)
            # The whole header comment, however long it grows: from line 3
            # to the first line that is not a comment. A fixed '3,30p' cut
            # it mid-sentence once the twins paragraph was added.
            sed -n '3,/^[^#]/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'
            echo
            echo "--lidar none   the default. No LiDAR needed: hand driving from the"
            echo "            console, pose from the wheels, no obstacle stop, no goals."
            echo "--lidar l2     start the Unitree L2 driver and FAST-LIO first."
            echo "--lidar mid360 start the Livox Mid-360 driver and FAST-LIO, check"
            echo "            the pose is fresh, then the policy: the AMR drives itself."
            echo "            The LiDAR, IMU and pose are recorded to $BAG_ROOT."
            echo "--no-record     with --lidar mid360, do not record."
            echo "--record-minutes N   stop recording after N minutes (60)."
            echo "--no-twin   do not start twin_server.py (the doors page and the"
            echo "            twins on :$TWIN_PORT). By default it starts first, or an"
            echo "            already running one is reused."
            echo "--twin-view-only   the room twin only WATCHES the AMR; a tap on its"
            echo "            floor sends nothing. By default it can send the AMR to"
            echo "            a spot and stop it, like the AMR map."
            echo
            echo "Anything not listed above is forwarded to control_node_v3.py,"
            echo "for example --speed 0.5, --token secret, --map lab, --scan,\n--vel-source model."
            echo
            echo "COLOUR POINT CLOUD (CLAUDE.md 27):  --camera tcp://<pi>:5556"
            echo "  subscribes to pi_camera_node.py and colours the LiDAR cloud."
            echo "  Add --camera-record sessions to keep the RAW frames for the DGX,"
            echo "  and --clock-offset-ms once the two clocks have been compared."
            echo "  Prove the link with 'pi_camera_node.py --fake' on the Pi first."
            echo "  The extrinsics are TAPE MEASUREMENTS until a board is solved"
            echo "  for, so the room will colour slightly wrong until then."
            echo
            echo "GIMBAL:  --gimbal /dev/ttyUSB0   a board wired to THIS machine"
            echo "         --gimbal tcp://pi5-ts:5557   one wired to the Pi"
            echo "  The pan-tilt board is on the Pi's GPIO UART (/dev/ttyAMA0)"
            echo "  and this machine has no serial link to it, so the network"
            echo "  form goes through 'python3 gimbal_server.py --port"
            echo "  /dev/ttyAMA0 --bind tcp://*:5557' running on the Pi."
            echo "  Commands ride the next port up, derived by both ends."
            echo "  The server PARKS the servo after a couple of seconds of"
            echo "  command silence: the board holds its last target forever"
            echo "  with no timeout of its own. Prove the UART first with"
            echo "  'gimbal_server.py --port /dev/ttyAMA0 --probe', which binds"
            echo "  no socket at all."
            exit 0 ;;
        *)             PASSTHRU+=("$1"); shift ;;
    esac
done

red()  { printf '\033[31m%s\033[0m\n' "$*"; }
grn()  { printf '\033[32m%s\033[0m\n' "$*"; }
ylw()  { printf '\033[33m%s\033[0m\n' "$*"; }
step() { printf '\n\033[1m==== %s\033[0m\n' "$*"; }

die() { red "FAILED: $*"; exit 1; }

case "$LIDAR_MODE" in
    none|l2|mid360) ;;
    *) red "FAILED: --lidar takes none, l2 or mid360, got '$LIDAR_MODE'"; exit 2 ;;
esac
case "$RECORD_MINUTES" in
    ''|*[!0-9]*|0) red "FAILED: --record-minutes takes a whole number of minutes, got '$RECORD_MINUTES'"; exit 2 ;;
esac

# ---------------------------------------------------------------- cleanup
LIDAR_PID=""
FASTLIO_PID=""
TWIN_PID=""
BAG_PID=""
BAG_OUT=""

cleanup() {
    trap - INT TERM EXIT
    echo
    step "shutting down"
    # The recording FIRST, with SIGINT, so it closes while the topics still
    # exist. A TERM to the group mid-write leaves no metadata.yaml.
    if [ -n "$BAG_PID" ]; then
        echo "  closing the recording (pgid $BAG_PID)"
        bash tools/mid360/bag_record.sh stop "$BAG_PID" "$BAG_OUT"
        BAG_PID=""
    fi
    # Reverse order, and kill the whole process GROUP: ros2 launch spawns
    # children that outlive the launcher if you only signal the launcher.
    for entry in "FAST-LIO:$FASTLIO_PID" "LiDAR:$LIDAR_PID" "twins:$TWIN_PID"; do
        name=${entry%%:*}
        pid=${entry#*:}
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            echo "  stopping $name (pgid $pid)"
            kill -TERM -"$pid" 2>/dev/null
        fi
    done
    sleep 2
    for pid in "$FASTLIO_PID" "$LIDAR_PID" "$TWIN_PID"; do
        [ -n "$pid" ] && kill -KILL -"$pid" 2>/dev/null
    done
    grn "  all stopped. logs in $LOG_DIR"
}
# A signal must END the script, not just tidy up. With a bare
# `trap cleanup INT TERM`, bash runs cleanup and then RESUMES where it was:
# Ctrl-C while waiting for the LiDAR stopped everything and then kept
# waiting, up to 180 s, before dying (found 2026-10-06). Only the final,
# foreground control node hid it, because its own exit ends the script.
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

# ---------------------------------------------------------------- helpers
# Wait until a topic exists AND has at least one publisher. Topic presence
# alone is not enough: a topic can be listed by a subscriber with nothing
# behind it.
#
# All three helpers time out on WALL CLOCK, not on loop iterations. Every
# `ros2` invocation spins up its own node and costs a second or two, so a
# counter bumped once per pass runs at roughly half the requested rate.
wait_for_publisher() {
    local topic=$1 timeout=$2 start=$SECONDS info
    while [ $((SECONDS - start)) -lt "$timeout" ]; do
        # NOT `ros2 topic info ... | grep -q`. grep -q exits at the first
        # match, ros2 takes SIGPIPE and returns 141, and `set -o pipefail`
        # then reports the whole pipeline as failed. The check could never
        # succeed no matter how healthy the topic was.
        info=$(ros2 topic info "$topic" 2>/dev/null)
        if [[ "$info" == *"Publisher count: "[1-9]* ]]; then
            printf '\r%*s\r' 60 ''
            return 0
        fi
        printf '\r  waiting for %s ... %ds/%ds ' "$topic" "$((SECONDS - start))" "$timeout"
        sleep 1
    done
    printf '\n'
    return 1
}

# Wait until a topic actually delivers a message. This is the stronger gate:
# a publisher can exist and publish nothing.
wait_for_message() {
    local topic=$1 timeout=$2 start=$SECONDS
    while [ $((SECONDS - start)) -lt "$timeout" ]; do
        if timeout 5 ros2 topic echo "$topic" --once >/dev/null 2>&1; then
            printf '\r%*s\r' 60 ''
            return 0
        fi
        printf '\r  waiting for data on %s ... %ds/%ds ' "$topic" "$((SECONDS - start))" "$timeout"
    done
    printf '\n'
    return 1
}

# Wait for a marker line in a node's log.
wait_for_log() {
    local file=$1 pattern=$2 timeout=$3 start=$SECONDS
    while [ $((SECONDS - start)) -lt "$timeout" ]; do
        if grep -q "$pattern" "$file" 2>/dev/null; then
            printf '\r%*s\r' 60 ''
            return 0
        fi
        printf '\r  waiting for "%s" ... %ds/%ds ' "$pattern" "$((SECONDS - start))" "$timeout"
        sleep 1
    done
    printf '\n'
    return 1
}

show_tail() { echo; ylw "  last 25 lines of $1:"; tail -25 "$1" 2>/dev/null | sed 's/^/    /'; }

# FAST-LIO's near-field cut, and the reason this check exists at all.
#
# `preprocess.blind` deletes every return closer than that many metres to the
# sensor BEFORE /cloud_registered is published. It is upstream of every line of
# Python in this repo, so nothing here can see past it and nothing here can
# report it. Measured on the bench 2026-08-23, tank stationary, 18 cm box
# 20-30 cm ahead:
#
#     blind 0.3   /unilidar/cloud 1127-3474 returns inside 0.30 m slant
#                 /cloud_registered              EXACTLY ZERO
#     blind 0.10  10014 vs 9745, a 97.3% match, and the box's own cells
#                 match to 99.3%
#
# So at 0.3 the tank was structurally blind to anything tall within 0.29 m of
# the sensor, which is inside its own 0.208 m swept radius plus a hand's width.
# That is the "it drives into things right in front of it" fault.
#
# The value lives in the ROS workspace, OUTSIDE this repo and outside version
# control. A fresh Jetson, a clean checkout, or a `colcon build` that copies
# src/ over install/ silently restores 0.3, with nothing to connect the two
# events - which is this project's single most repeated failure mode
# (CLAUDE.md 12.2, 15.8, 17.6, 18.1). Hence a check rather than a note.
#
# 0.15 as the bar, not 0.10: the sensor's own nearest measured return was
# 0.15 m, so anything at or below that has stopped being the binding
# constraint. A tighter bar would fail on a legitimate value.
check_fastlio_blind() {
    local found=0 bad=0 f v
    while IFS= read -r f; do
        v=$(grep -oE '^[[:space:]]*blind:[[:space:]]*[0-9.]+' "$f" \
            | head -1 | awk '{print $2}')
        [ -n "$v" ] || continue
        found=1
        if awk "BEGIN{exit !($v > $BLIND_MAX)}"; then
            red "  FAST-LIO blind: $v   TOO LARGE (max $BLIND_MAX)"
            echo "     $f"
            bad=1
        else
            grn "  FAST-LIO blind: $v  ($(basename "$(dirname "$(dirname "$f")")")/...)"
        fi
    done < <(find "$FASTLIO_WS" -name "$FASTLIO_CFG" 2>/dev/null)

    if [ "$found" -eq 0 ]; then
        ylw "  FAST-LIO blind: no $FASTLIO_CFG found under $FASTLIO_WS"
        echo "     cannot verify the near-field cut; if the tank drives into"
        echo "     things directly ahead, check preprocess.blind by hand"
        return 0
    fi
    if [ "$bad" -eq 1 ]; then
        echo "     the tank will be blind to obstacles within ~0.29 m of the"
        echo "     sensor. Fix EVERY copy, install/ and src/ both:"
        echo "       find $FASTLIO_WS -name $FASTLIO_CFG -print0 | xargs -0 \\"
        echo "         sed -i.bak --follow-symlinks -E 's/^([[:space:]]*blind:[[:space:]]*).*/\\10.10/'"
        if [ "$DRIVE" -eq 1 ]; then
            die "refusing to arm the motors with blind > $BLIND_MAX"
        fi
        ylw "  continuing anyway: motors are disabled"
    fi
}


# ---------------------------------------------------------------- preflight
cd "$TANK_HOME" || die "no $TANK_HOME"

step "preflight"

if [ "$LIDAR_MODE" = l2 ]; then
    [ -f "$CKPT" ] || die "checkpoint not found: $TANK_HOME/$CKPT"
    grn "  checkpoint : $CKPT"

    for f in tank_hw_config.json tank_level_calib.json tank_lidar_offset.json tank_yaw_align.json; do
        [ -f "$f" ] || ylw "  MISSING calibration file $f (the node may fall back to defaults)"
    done

    check_fastlio_blind
elif [ "$LIDAR_MODE" = mid360 ]; then
    [ -f "$CKPT" ] || die "checkpoint not found: $TANK_HOME/$CKPT"
    grn "  checkpoint : $CKPT"
    [ -f tank_hw_config.json ] || ylw "  MISSING tank_hw_config.json (the motor map)"
    # The node refuses to start without these (sensor_geom, CLAUDE.md 44.1);
    # saying so here costs nothing and saves waiting for the LiDAR first.
    for f in tank_level_calib_mid360.json tank_lidar_offset_mid360.json tank_yaw_align_mid360.json; do
        [ -f "$f" ] || die "MISSING $f, the Mid-360's mount calibration. It is in git: git checkout -- $f"
        grep -q '"sensor": "mid360"' "$f" || die "$f is not tagged for the Mid-360"
    done
    grn "  calibration: the Mid-360's three files"
    # FAST-LIO's Mid-360 config lives in the ROS workspace, outside git, the
    # 12.2 shape again. The repo keeps the copy that was measured with
    # (tools/mid360/ros_config); the installed one must be that file.
    MID360_CFG_INSTALLED=$(find "$FASTLIO_WS/install" -path '*fast_lio*config*' -name mid360.yaml 2>/dev/null | head -1)
    if [ -z "$MID360_CFG_INSTALLED" ]; then
        die "FAST-LIO has no installed mid360.yaml under $FASTLIO_WS/install"
    elif ! cmp -s "$MID360_CFG_INSTALLED" tools/mid360/ros_config/mid360.yaml; then
        red "  FAST-LIO's installed mid360.yaml differs from tools/mid360/ros_config/mid360.yaml"
        echo "     $MID360_CFG_INSTALLED"
        echo "     diff them; the repo's copy is the one drive 5 and the sim were measured with"
        [ "$DRIVE" -eq 1 ] && die "refusing to arm the motors on an unmeasured FAST-LIO config"
        ylw "  continuing anyway: motors are disabled"
    else
        grn "  FAST-LIO   : mid360.yaml is the measured copy"
    fi
else
    # Only the motor map matters here: no policy, no LiDAR calibration.
    [ -f tank_hw_config.json ] || ylw "  MISSING tank_hw_config.json (the motor map)"
    grn "  LiDAR      : not needed for this run (--lidar none)"
fi

if [ "$RESTART" -eq 1 ]; then
    echo "  --restart: killing any stale nodes"
    pkill -f unitree_lidar_ros2 2>/dev/null
    pkill -f livox_ros_driver2_node 2>/dev/null
    pkill -f fastlio_mapping 2>/dev/null
    pkill -f control_node_v3 2>/dev/null
    sleep 2
fi

CHECK_PROCS=(control_node_v3)
[ "$LIDAR_MODE" = l2 ] && CHECK_PROCS+=(unitree_lidar_ros2 fastlio_mapping)
[ "$LIDAR_MODE" = mid360 ] && CHECK_PROCS+=(livox_ros_driver2_node fastlio_mapping)
for proc in "${CHECK_PROCS[@]}"; do
    if pgrep -f "$proc" >/dev/null 2>&1; then
        die "$proc is already running. Stop it, or re-run with --restart"
    fi
done

if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    die "port $PORT is already in use. Free it, or pass --port 8081"
fi

if [ "$SKIP_CHECKS" -eq 0 ]; then
    if [ "$LIDAR_MODE" = l2 ]; then
        carrier=$(cat "/sys/class/net/$LIDAR_IF/carrier" 2>/dev/null)
        if [ "$carrier" != "1" ]; then
            red "  LiDAR ethernet $LIDAR_IF has NO LINK (carrier=${carrier:-none})"
            echo "     the L2 is not plugged in, or not powered and spinning."
            echo "     if the cable is in, force the address with:  nmcli connection up Lidar"
            die "no LiDAR link"
        fi
        if ip -br addr show "$LIDAR_IF" 2>/dev/null | grep -q 192.168.123.120; then
            grn "  LiDAR link : up, 192.168.123.120 applied"
        else
            ylw "  LiDAR link is up but 192.168.123.120 is NOT applied yet"
            echo "     trying: nmcli connection up Lidar"
            nmcli connection up Lidar >/dev/null 2>&1
            sleep 2
            ip -br addr show "$LIDAR_IF" | grep -q 192.168.123.120 \
                && grn "  address applied" || die "could not apply the Lidar profile"
        fi
    elif [ "$LIDAR_MODE" = mid360 ]; then
        # The Mid-360 is on the same port at 192.168.1.167, this end
        # 192.168.1.50 (tools/mid360/mid360_drive.sh, MID360s_config.json).
        carrier=$(cat "/sys/class/net/$LIDAR_IF/carrier" 2>/dev/null)
        if [ "$carrier" != "1" ]; then
            red "  LiDAR ethernet $LIDAR_IF has NO LINK (carrier=${carrier:-none})"
            echo "     the Mid-360 is not plugged in or not powered."
            die "no LiDAR link"
        fi
        if ping -c 2 -W 1 192.168.1.167 >/dev/null 2>&1; then
            grn "  LiDAR link : up, the Mid-360 answers at 192.168.1.167"
        else
            die "the link is up but the Mid-360 does not answer at 192.168.1.167 yet; give it 20 s after power-on"
        fi
    fi

    mv_raw=$(i2cget -y "$I2C_BUS" 0x34 0x00 w 2>/dev/null)
    if [ -n "$mv_raw" ]; then
        mv=$((mv_raw))
        volts=$(awk "BEGIN{printf \"%.2f\", $mv/1000}")
        if [ "$mv" -lt 10000 ]; then
            ylw "  motor board: found, battery ${volts} V  <-- LOW, charge before driving"
        else
            grn "  motor board: found on bus $I2C_BUS, battery ${volts} V"
        fi
    else
        if [ "$DRIVE" -eq 1 ]; then
            die "motor board not answering on i2c bus $I2C_BUS, refusing to arm the motors"
        fi
        ylw "  motor board: NOT found on bus $I2C_BUS (fine for a dry run)"
    fi
fi

mkdir -p "$LOG_DIR"

if [ "$LIDAR_MODE" = l2 ] || [ "$LIDAR_MODE" = mid360 ]; then
    # ROS's own setup.bash reads unset variables (AMENT_TRACE_SETUP_FILES and
    # friends), which `set -u` turns into a fatal error. Relax it just here.
    set +u
    # shellcheck disable=SC1090
    source "$ROS_ENV" || die "could not source $ROS_ENV"
    set -u
    # tank_env.sh exports a stale TANK_DIR. Ours is TANK_HOME, so just re-assert
    # the working directory and move on.
    cd "$TANK_HOME" || die "no $TANK_HOME"
    grn "  ros2       : humble, workspace sourced"
fi

# ---------------------------------------------------------------- 0. twins
# The rest of the frontend. It reads the console's /api/state to show the
# AMR behind door 01, so it is told the console's port; everything else it
# serves on its own. Started before the LiDAR on purpose: it depends on
# nothing here, and a failure is a WARNING, never a reason to stop the AMR.
TWIN_NOTE="not started (--no-twin)"
TWIN_OK=0
if [ "$START_TWIN" -eq 1 ]; then
    step "0/3  the doors and the twins (twin_server.py, :$TWIN_PORT)"
    # Asked of the PORT, never of process names: `pgrep -f twin_server.py`
    # also matches any shell or editor whose command line mentions the file,
    # which is exactly what tripped this script's own test on 2026-10-06.
    twin_up() {
        [ "$(curl -s -m 1 -o /dev/null -w '%{http_code}' \
              "http://127.0.0.1:$TWIN_PORT/api/links" 2>/dev/null)" = "200" ]
    }
    if twin_up; then
        held_by=$(ss -ltnpH "sport = :$TWIN_PORT" 2>/dev/null \
                  | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
        TWIN_NOTE="already running (pid ${held_by:-?}), reused; left running on exit"
        TWIN_OK=1
        grn "  $TWIN_NOTE"
    elif ss -ltn 2>/dev/null | grep -q ":$TWIN_PORT "; then
        TWIN_NOTE="NOT started: port $TWIN_PORT is held by something that is not twin_server.py"
        ylw "  $TWIN_NOTE"
    else
        TWIN_LOG="$LOG_DIR/twin_$STAMP.log"
        TWIN_ARGS=(--port "$TWIN_PORT" --console "http://127.0.0.1:$PORT")
        [ -n "$CONSOLE_TOKEN" ] && TWIN_ARGS+=(--console-token "$CONSOLE_TOKEN")
        [ "$TWIN_VIEW_ONLY" -eq 1 ] && TWIN_ARGS+=(--view-only)
        setsid "$VENV_PY" twin_server.py "${TWIN_ARGS[@]}" >"$TWIN_LOG" 2>&1 &
        TWIN_PID=$!
        start=$SECONDS
        until twin_up || ! kill -0 "$TWIN_PID" 2>/dev/null \
              || [ $((SECONDS - start)) -ge 15 ]; do
            sleep 0.5
        done
        if twin_up; then
            TWIN_NOTE="up, pid $TWIN_PID, log $TWIN_LOG"
            TWIN_OK=1
            grn "  $TWIN_NOTE"
        else
            show_tail "$TWIN_LOG"
            kill -TERM -"$TWIN_PID" 2>/dev/null
            TWIN_PID=""
            TWIN_NOTE="FAILED to start, see $TWIN_LOG (the AMR is not affected)"
            ylw "  $TWIN_NOTE"
        fi
    fi
fi

start_lidar_chain() {
# ---------------------------------------------------------------- 1. LiDAR
step "1/3  Unitree L2 driver"
if [ "$USE_RVIZ" -eq 1 ]; then
    echo "  --rviz: using the stock launch file (needs a display)"
    setsid ros2 launch unitree_lidar_ros2 launch.py >"$LIDAR_LOG" 2>&1 &
else
    # Stock launch.py also starts rviz, which aborts with exit code -6 on a
    # headless Jetson and buries the real output in Qt errors.
    setsid ros2 launch "$TANK_HOME/lidar_headless.launch.py" >"$LIDAR_LOG" 2>&1 &
fi
LIDAR_PID=$!
echo "  pid $LIDAR_PID, log $LIDAR_LOG"
echo "  the L2 can take over a minute to bind its socket and start streaming"

# 180s, measured: the node binds UDP port 6201 within a couple of seconds but
# does not create the cloud publisher until frames are actually parsed, and
# that gap ran past 60s on the first cold start of the session.
if ! wait_for_publisher /unilidar/cloud 180; then
    show_tail "$LIDAR_LOG"
    die "/unilidar/cloud never appeared. Is the L2 powered and spinning?"
fi
grn "  /unilidar/cloud publisher up"

if ! wait_for_publisher /unilidar/imu 30; then
    show_tail "$LIDAR_LOG"
    die "/unilidar/imu never appeared. FAST-LIO cannot initialise without IMU"
fi

# The IMU message is small, so echoing one is cheap, and it proves frames are
# really being parsed rather than a publisher merely existing.
if ! wait_for_message /unilidar/imu 30; then
    show_tail "$LIDAR_LOG"
    die "/unilidar/imu carries no data"
fi
grn "  LiDAR is publishing cloud and imu, with real data"

# ---------------------------------------------------------------- 2. FAST-LIO
step "2/3  FAST-LIO2"
setsid ros2 launch fast_lio mapping.launch.py config_file:="$FASTLIO_CFG" \
    >"$FASTLIO_LOG" 2>&1 &
FASTLIO_PID=$!
echo "  pid $FASTLIO_PID, log $FASTLIO_LOG"

if ! wait_for_log "$FASTLIO_LOG" "IMU Initial Done" 60; then
    show_tail "$FASTLIO_LOG"
    red "  FAST-LIO never reached 'IMU Initial Done'."
    red "  This is the classic started-into-silence stall. It does not recover."
    die "FAST-LIO failed to initialise"
fi
grn "  IMU Initial Done"

if wait_for_log "$FASTLIO_LOG" "Initialize the map kdtree" 30; then
    grn "  map kdtree initialised"
else
    ylw "  kdtree marker not seen, continuing on the /Odometry gate"
fi

# The gate that actually matters. FAST-LIO can print its banners and still
# publish nothing, and the control node is useless without pose.
if ! wait_for_message /Odometry 45; then
    show_tail "$FASTLIO_LOG"
    die "/Odometry never carried a message"
fi
grn "  /Odometry is live"
}

if [ "$LIDAR_MODE" = l2 ]; then
    start_lidar_chain
fi

# ---------------------------------------------------------------- Mid-360
# The recording scripts' proven chain (tools/mid360/mid360_go.sh, drive 5
# clean on try 1 at 33 ms), with the control node after it instead of a bag.
#
# THE POSE AGE CHECK IS THE POINT OF THE LOOP. On some driver starts FAST-LIO's
# pose arrives about 1.3 s late and stays late for that whole run, and on the
# next start it is fine (MID360_PLAN 5, cause not found). A policy trained on a
# pose 20-140 ms old cannot drive on one 1.3 s old, so a late start is thrown
# away and the pair restarted, never driven on. 100 ms is mid360_go.sh's bar.
MID360_AGE_LIMIT_MS=100
MID360_TRIES=6
mid360_stop_pair() {
    local pid
    for pid in "$FASTLIO_PID" "$LIDAR_PID"; do
        [ -n "$pid" ] && kill -TERM -"$pid" 2>/dev/null
    done
    sleep 3
    for pid in "$FASTLIO_PID" "$LIDAR_PID"; do
        [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && kill -KILL -"$pid" 2>/dev/null
    done
    FASTLIO_PID=""
    LIDAR_PID=""
    # lw_clean.sh's last step: stale shared-memory segments from a killed
    # DDS participant were one of the things a restart had to clear.
    fastdds shm clean >/dev/null 2>&1
    sleep 1
}
# p50 of "/Odometry stamp behind the newest IMU stamp", from the same probe
# the recording runs used. The p1 can be negative, so the pattern allows it;
# mid360_go.sh's did not, and would have read a clean start as unreadable.
mid360_pose_age_ms() {
    python3 tools/mid360/odom_probe.py 6 2>/dev/null \
        | sed -nE 's/.*ms p1 -?[0-9]+ p50 (-?[0-9]+) p99.*/\1/p'
}
start_mid360_chain() {
local try age stamp_t level_log
for try in $(seq 1 "$MID360_TRIES"); do
    step "1/3  Livox Mid-360 driver (try $try of $MID360_TRIES)"
    stamp_t=$(date +%Y-%m-%d_%H-%M-%S)
    LIDAR_LOG="$LOG_DIR/livox_s_$stamp_t.log"
    FASTLIO_LOG="$LOG_DIR/fastlio_mid360_$stamp_t.log"
    setsid ros2 launch livox_ros_driver2 msg_MID360s_launch.py >"$LIDAR_LOG" 2>&1 &
    LIDAR_PID=$!
    echo "  pid $LIDAR_PID, log $LIDAR_LOG"
    if ! wait_for_message /livox/imu 40; then
        show_tail "$LIDAR_LOG"
        ylw "  no IMU data from the driver; restarting it"
        mid360_stop_pair
        continue
    fi
    grn "  /livox/imu carries data"

    if [ "$try" -eq 1 ]; then
        # FAST-LIO's world frame is the IMU's attitude at its start, and the
        # node levels it with tank_level_calib_mid360.json. Both assume the
        # AMR rests as it did when that file was measured, give or take the
        # 2 deg the sim randomises. On something, or being held, it does not.
        level_log="$LOG_DIR/level_check_$stamp_t.log"
        if "$VENV_PY" measure_tilt.py --check --samples 400 >"$level_log" 2>&1; then
            grn "  level      : $(grep -o '[0-9.]* deg apart' "$level_log" | head -1) from the calibration, limit 4"
        else
            tail -6 "$level_log" | sed 's/^/    /'
            if [ "$DRIVE" -eq 1 ]; then
                die "the AMR is not resting as its level calibration says, or it moved during the check (log $level_log)"
            fi
            ylw "  continuing anyway: motors are disabled"
        fi
    fi

    step "2/3  FAST-LIO2 on mid360.yaml"
    setsid ros2 launch fast_lio mapping.launch.py config_file:=mid360.yaml rviz:=false \
        >"$FASTLIO_LOG" 2>&1 &
    FASTLIO_PID=$!
    echo "  pid $FASTLIO_PID, log $FASTLIO_LOG"
    if ! wait_for_log "$FASTLIO_LOG" "IMU Initial Done" 60; then
        show_tail "$FASTLIO_LOG"
        ylw "  FAST-LIO never reached 'IMU Initial Done'; restarting the pair"
        mid360_stop_pair
        continue
    fi
    if ! wait_for_message /Odometry 45; then
        show_tail "$FASTLIO_LOG"
        ylw "  /Odometry never carried a message; restarting the pair"
        mid360_stop_pair
        continue
    fi
    grn "  /Odometry is live"

    echo "  measuring the pose age for 6 s ..."
    age=$(mid360_pose_age_ms)
    if [ -n "$age" ] && [ "$age" -lt "$MID360_AGE_LIMIT_MS" ]; then
        grn "  pose age   : ${age} ms behind the IMU (limit ${MID360_AGE_LIMIT_MS}), clean on try $try"
        return 0
    fi
    ylw "  pose age ${age:-unreadable} ms, over ${MID360_AGE_LIMIT_MS}: the late start of MID360_PLAN 5. Restarting the pair."
    mid360_stop_pair
done
die "no clean Mid-360 start in $MID360_TRIES tries; the pose never came in under ${MID360_AGE_LIMIT_MS} ms"
}

if [ "$LIDAR_MODE" = mid360 ]; then
    start_mid360_chain
fi

# ---------------------------------------------------------------- recording
# After the pose is clean, so a thrown-away late start is never recorded.
# A recording that will not start is a warning, never a stop: the AMR does
# not need it to drive.
RECORD_NOTE="off"
if [ "$LIDAR_MODE" = mid360 ] && [ "$RECORD" -eq 1 ]; then
    step "recording the LiDAR, IMU and pose"
    BAG_OUT="$BAG_ROOT/mid360_$STAMP"
    if BAG_PID=$(bash tools/mid360/bag_record.sh start "$BAG_OUT" \
            "$RECORD_MINUTES" "$LOG_DIR/bag_mid360_$STAMP.log"); then
        RECORD_NOTE="$BAG_OUT, stops by itself after $RECORD_MINUTES min"
        grn "  recording to $BAG_OUT (pgid $BAG_PID), growing"
        grn "  it stops by itself after $RECORD_MINUTES min; Ctrl-C closes it first"
    else
        BAG_PID=""
        RECORD_NOTE="FAILED to start, see $LOG_DIR/bag_mid360_$STAMP.log"
        ylw "  NOT recording: $RECORD_NOTE. The AMR still runs."
    fi
elif [ "$LIDAR_MODE" = mid360 ]; then
    RECORD_NOTE="off (--no-record)"
fi

# ---------------------------------------------------------------- 3. control
step "control node"

CTRL_ARGS=(--checkpoint "$CKPT")
[ "$LIDAR_MODE" = none ] && CTRL_ARGS+=(--no-lidar)
[ "$LIDAR_MODE" = l2 ] && CTRL_ARGS+=(--lidar-model l2)
[ "$LIDAR_MODE" = mid360 ] && CTRL_ARGS+=(--lidar-model mid360)
if [ "$DRIVE" -eq 1 ]; then
    ylw "  MOTORS ARMED. The AMR can move. Space bar or the red button is STOP."
else
    CTRL_ARGS+=(--dry-run)
    if [ "$LIDAR_MODE" = none ]; then
        grn "  DRY RUN: the console and the encoders, motors disabled."
    else
        grn "  DRY RUN: full perception, map and policy, motors disabled."
    fi
    echo "           re-run with --drive when you want it to move."
fi
if [ "$LIDAR_MODE" = none ]; then
    ylw "  NO LIDAR: drive by hand from the console. NOTHING STOPS THE AMR FOR"
    ylw "  OBSTACLES, so keep it in sight. Goals are refused."
fi
CTRL_ARGS+=("${PASSTHRU[@]+"${PASSTHRU[@]}"}")

# NOT just the first address. `hostname -I` lists the LiDAR link first on
# this machine (192.168.123.x is Unitree's own private subnet, reachable
# only from the L2, and 192.168.1.50 is this end of the Mid-360's cable), so
# the console URL printed here was one no laptop could open while the control
# node printed a different, working one. Prefer any other address.
IP=$(hostname -I | tr ' ' '\n' | grep -v '^192\.168\.123\.' \
     | grep -v '^192\.168\.1\.50$' \
     | grep -v '^169\.254\.' | grep -v '^$' | head -1)
[ -n "$IP" ] || IP=$(hostname -I | awk '{print $1}')
echo
if [ "$TWIN_OK" -eq 1 ]; then
    grn "  OPEN THIS:  http://$IP:$TWIN_PORT/      the doors: AMR map and twins"
    echo "              http://$IP:$PORT/      the AMR map directly"
else
    grn "  OPEN THIS:  http://$IP:$PORT/"
    ylw "  twins: $TWIN_NOTE"
fi
[ "$LIDAR_MODE" = mid360 ] && echo "  RECORDING:  $RECORD_NOTE"
echo

# Foreground, so Ctrl-C lands here and the trap tears the other two down.
"$VENV_PY" control_node_v3.py "${CTRL_ARGS[@]}"
