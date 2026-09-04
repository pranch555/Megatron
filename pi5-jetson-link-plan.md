# Pi 5 to Jetson Orin Nano link: colour point clouds and detections

Plan written 2026-09-02, then updated the same day once both machines were up and
everything in it could be measured rather than estimated. Every figure below was read
off the actual hardware.

## 0. Status at a glance

| Question | Answer |
|---|---|
| Can a coloured point cloud be streamed directly? | **No.** 3.54 Gbps at 720p30. Send depth + colour, rebuild on the Jetson. |
| Does 720p30 fit on gigabit? | **Yes, easily.** 188 Mbps measured, 20% of the link. |
| Does 720p30 fit over Wi-Fi today? | **No.** Only 140 Mbps available. 848x480 at 74 Mbps does fit. |
| Can the Hailo run YOLO from Python on numpy? | **Yes.** 87.5 fps, NMS on chip, boxes straight out. |
| Can the two machines reach each other now? | **Yes**, both directions over Wi-Fi, 10 ms. |
| Is the direct cable run yet? | **No.** Both Ethernet ports are occupied elsewhere. |
| Biggest remaining risk | The Jetson port currently negotiates **100 Mb**. Verify 1000 on the direct link. |

**Recommended next step:** build the whole stack at 848x480 over Wi-Fi now, since it
fits and needs no cabling. Add the cable later purely to unlock 720p.

### Status 2026-09-04: the software for phases 1 to 4 is written

`camera_link.py` (the wire), `pi_camera_node.py` (the Pi end), `camera_client.py`
(the Jetson end) and `colour_fusion.py` (the cloud colouring) exist and are
tested against synthetic frames. CLAUDE.md section 27 is the record. **Nothing
has been run on either machine**, so every phase gate below still has to be
walked - the CODEC is tested and the TRANSPORT is not.

Two things this build settled, both of them already implied by section 3 and
worth stating as decisions:

- **The fusion runs on the JETSON.** REALSENSE_PLAN 16.1 had concluded the
  opposite from a raw-bandwidth estimate; section 3's measurement here
  overturns it, and the offline DGX reconstruction needs the raw frames to
  exist somewhere regardless.
- **`pi_camera_node.py --fake` proves phases 1 and 2 with no camera plugged
  in**, which is what phase 1's gate actually asks for: prove the transport
  before the camera complicates the picture. It renders a geometrically
  consistent room, so a fusion run against it has a checkable answer rather
  than a noise field.

## 1. Goal

Stream RealSense D455 data from the Raspberry Pi 5 to the Jetson Orin Nano over a
direct Ethernet cable, so the Jetson can work with coloured point clouds and object
detection boxes.

## 2. Inventory

### Raspberry Pi 5 (the sensor node)

| Item | Value | Status |
|---|---|---|
| Board | Pi 5, AI Kit, Hailo-8 26 TOPS at `0001:01:00.0`, `/dev/hailo0` | verified |
| OS | Raspberry Pi OS Bookworm, kernel 6.12.93+rpt-rpi-2712 | verified |
| Depth camera | RealSense D455, serial 313522303117, fw 5.17.3.10, USB 3.2 | verified |
| librealsense | 2.56.3 from source, `FORCE_RSUSB_BACKEND`, pyrealsense2 for system python3 | verified |
| Other camera | IMX500 AI Camera on CSI, used by the ugv_rpi web app | verified |
| Wi-Fi | LTTS-Project, 192.168.94.68, cloned MAC 88:A2:9E:D4:A1:F2 | verified |
| `eth0` | `macb`, maxmtu 10222, carrier up at 1000 Mb into something unidentified, no IPv4 | verified |
| Tailscale | `pi5-ugv`, 100.127.194.60 | verified |
| Access | `ssh pi5-ts` | verified |
| `iperf3` | installed 2026-09-02, version 3.12 | verified |
| Hailo Python | `hailo_platform` 4.20.0, models in `/usr/share/hailo-models/` | verified |

### Jetson Orin Nano (the compute node)

| Item | Value | Status |
|---|---|---|
| Board | Orin Nano Engineering Reference Developer Kit **Super** | verified |
| OS | Ubuntu 22.04.5, L4T R36.4.7, kernel 5.15.148-tegra | verified |
| ROS 2 | **Humble already installed** at `/opt/ros/humble` | verified |
| Wi-Fi | `wlP1p1s0`, 192.168.94.77, holds the default route | verified |
| Ethernet | `enP8p1s0`, driver r8168, maxmtu 9194, **currently up at 100 Mb holding 192.168.123.120/24** | verified |
| Tailscale | `jetson1-desktop`, 100.91.139.105 | verified |
| Missing | no `pyzmq`, no `pyrealsense2` | verified |
| `iperf3` | 3.9, present | verified |
| sudo | **not passwordless**, unlike the Pi | verified |
| Access | `ssh jetson1` (192.168.94.77) | verified |

Both machines keep Wi-Fi and Tailscale for management, so the cable would carry only
sensor traffic. Note the Jetson's Ethernet port is **not currently free**: it is
attached to something on 192.168.123.0/24 and negotiating only 100 Mb. That has to be
freed before the direct link can be run.

## 3. The decision that shapes everything: do not send point clouds

A coloured point cloud on the wire is far too large. At 1280x720 there are 921,600
points per frame, and a PointCloud2 XYZRGB point is 16 bytes.

| What you send | Per frame | At 30 fps | Verdict on gigabit |
|---|---|---|---|
| XYZRGB point cloud, 720p | 14.75 MB | **3.54 Gbps** | impossible |
| Raw depth + raw colour, 720p | 4.61 MB | **1.11 Gbps** | still over the limit |
| Raw depth + raw colour, 848x480 | 2.04 MB | 488 Mbps | fits, no headroom |
| Compressed depth + colour, 720p | 0.75 MB | **188 Mbps** | comfortable |
| Compressed depth + colour, 848x480 | 0.29 MB | **74 Mbps** | trivial |

Gigabit Ethernet gives roughly 940 Mbps of real throughput.

**So: send depth and colour images, and reconstruct the cloud on the Jetson.** The
Jetson has a GPU and builds the cloud far faster than the Pi could, and the Pi never
has to materialise a cloud at all. This is the single most important choice in the
design. Sending a cloud is both slower and more work.

### Measured compression, 2026-09-02

These are **measured on the actual D455 on real scenes**, not estimated. Ten aligned
frames per mode, depth through `zstd -1`, colour through OpenCV JPEG quality 85.

| Mode | Depth raw -> zstd-1 | Colour raw -> JPEG85 | Raw | Compressed |
|---|---|---|---|---|
| 848x480 @30 | 795 KB -> 213 KB (**3.72x**) | 1192 KB -> 89 KB (**13.35x**) | 488 Mbps | **74 Mbps** (8% of gigabit) |
| 1280x720 @30 | 1800 KB -> 571 KB (**3.15x**) | 2700 KB -> 194 KB (**13.89x**) | 1106 Mbps | **188 Mbps** (20% of gigabit) |

Both beat the first-principles estimates comfortably: depth compresses better than
the assumed 2 to 3x, and JPEG does far better than the assumed 10x. The conclusion is
that **1280x720 at 30 fps is easily affordable on a gigabit link**, using only a fifth
of it, which leaves ample room for growth or a second stream.

Notes on the choices:

- **Colour**: JPEG quality 85 is the sweet spot here. H.264 would be smaller again but
  the Pi 5 has no hardware H.264 encoder, and at 194 KB per frame there is no need.
- **Depth**: must stay lossless, because lossy artifacts wreck geometry. `zstd -1` is
  the right default. RVL, the Microsoft depth codec, would give roughly 4x and run
  faster, but at 20% link utilisation there is no reason to reach for it yet.

## 4. Recommended architecture

```
  Pi 5                                  direct Cat6              Jetson Orin Nano
  ----------------------------          -----------              --------------------------
  D455 --usb3--> pyrealsense2                                    zmq subscriber
                    |                                                  |
                    +--> colour -> JPEG ---------\                decode, undistort
                    |                             >-- ZeroMQ ---->     |
                    +--> depth  -> zstd ---------/   tcp 10.10.10.1   reconstruct cloud on GPU
                    |                                                  |
                    +--> colour -> Hailo-8 YOLO -> boxes JSON ---> ROS 2 bridge node
                                                                       |
                                                              /points, /detections
```

**Run detection on the Pi, not the Jetson.** You already have a 26 TOPS Hailo-8
sitting idle there, and boxes are a few hundred bytes per frame instead of megabytes.
It also keeps the Jetson GPU free for cloud work.

**Run detection on the D455 colour stream, not the IMX500.** Boxes have to be in the
same coordinate frame as the depth data to be fused with the cloud. The IMX500 is a
physically different camera on the gimbal with its own pose, so its boxes cannot be
projected into D455 depth without a full extrinsic calibration. Leave the IMX500 to
the rover web UI.

### Why ZeroMQ on the Pi rather than ROS 2

ROS 2 Humble is already on the Jetson, so the instinct is ROS 2 end to end. The
problem is the Pi: Humble targets Ubuntu 22.04 and the Pi runs Debian 12 Bookworm, so
there is no official ROS 2 build for it. The options are Docker or building from
source, both of which add moving parts to what is fundamentally one producer and one
consumer.

The recommendation is a plain ZeroMQ publisher on the Pi and a small bridge node on
the Jetson that republishes into ROS 2. You get ROS 2 topics everywhere they matter,
without ROS on the Pi at all.

If you would rather have ROS 2 on both ends, use the `ros:humble-ros-base` arm64
Docker image on the Pi and configure CycloneDDS to bind only to the direct link
interface. Multicast discovery on a point to point link works, but the interface must
be pinned or discovery traffic leaks onto Wi-Fi.

## 5. Network setup

Use a subnet that exists nowhere else, so nothing collides with LTTS-Project
(192.168.94.0/24) or the laptop ICS range (192.168.137.0/24).

| Machine | Interface | Address |
|---|---|---|
| Pi 5 | `eth0` | 10.10.10.1/24 |
| Jetson | `enP8p1s0` | 10.10.10.2/24 |

**Do not set a gateway on these interfaces.** Both machines must keep their default
route on Wi-Fi, or you lose Tailscale and your own access.

On the Pi:

```bash
sudo nmcli connection add type ethernet ifname eth0 con-name jetson-link \
  ipv4.method manual ipv4.addresses 10.10.10.1/24 ipv4.never-default yes \
  ipv6.method disabled connection.autoconnect yes
sudo nmcli connection up jetson-link
```

On the Jetson:

```bash
sudo nmcli connection add type ethernet ifname enP8p1s0 con-name pi-link \
  ipv4.method manual ipv4.addresses 10.10.10.2/24 ipv4.never-default yes \
  ipv6.method disabled connection.autoconnect yes
sudo nmcli connection up pi-link
```

`ipv4.never-default yes` is the important flag. It stops NetworkManager installing a
default route over the cable.

Any straight Cat5e or Cat6 cable works. Both ends are gigabit with auto-MDIX, so no
crossover cable is needed.

### Tuning, in order of value

1. **Socket buffers**, on both machines:
   ```bash
   sudo sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216
   ```
   Persist in `/etc/sysctl.d/99-jetson-link.conf` once you are happy.
2. ~~**`TCP_NODELAY`** on the ZeroMQ sockets~~ **NOTHING TO DO - and this line
   cost a bring-up attempt on 2026-09-04.** The goal is right and the mechanism
   does not exist: **there is no `ZMQ_TCP_NODELAY` socket option**, because
   libzmq sets `TCP_NODELAY` itself on every TCP connection it opens
   (`tcp.cpp: tune_tcp_socket`). Asking for it raises `AttributeError: module
   'zmq' has no attribute 'TCP_NODELAY'` the first time a socket is opened, so
   the link fails closed rather than slowly. Nagle is already off. pyzmq 27.2.0
   / libzmq 4.3.5 offers only `TCP_KEEPALIVE*`, `TCP_MAXRT` and
   `TCP_ACCEPT_FILTER`.
3. **Jumbo frames.** Verified 2026-09-02: the Pi `eth0` (`macb`) reports
   **`maxmtu 10222`** and the Jetson `enP8p1s0` (`r8168`) reports **`maxmtu 9194`**,
   so MTU 9000 is safe on both ends. Set it on both, then prove it with
   `ping -M do -s 8972 10.10.10.2`. At 20% link utilisation this is a nice-to-have
   rather than a requirement, so do it after the link is otherwise working.

## 6. Wire format

One message per frame, multipart ZeroMQ, so the Jetson can drop a whole frame cleanly
rather than desynchronising:

| Part | Content |
|---|---|
| 0 | JSON header: `frame_id`, `t_capture_ns`, sizes, formats, camera intrinsics |
| 1 | colour, JPEG bytes |
| 2 | depth, zstd compressed 16 bit little endian, row major |
| 3 | detections, JSON array of `{cls, conf, x, y, w, h}` in colour pixel coordinates |

Send intrinsics in the header on every frame. They cost about 100 bytes and mean the
Jetson never needs a separate configuration step or a startup ordering dependency.

Use ZeroMQ **PUB/SUB with `CONFLATE`, or a send high water mark of 1 or 2**. If the
Jetson falls behind you want it to drop old frames, not build an unbounded queue. For
point cloud work the freshest frame is the only one that matters.

Align depth to colour on the Pi with `rs.align(rs.stream.color)` before sending, so
the Jetson receives depth already in the colour camera frame. That makes both cloud
reconstruction and box association trivial, and costs the Pi very little.

## 7. Time synchronisation

Stamp every frame with the RealSense hardware timestamp on the Pi and carry it in the
header. For wall clock agreement, run chrony over the direct link with the Jetson as
server and the Pi as client, which holds them within about a millisecond. That is
ample for fusing boxes with clouds. Only consider PTP if you later need sub
millisecond alignment with other sensors.

## 8. Execution phases

Each phase has a gate that must pass before moving on.

**Phase 0, physical link.**
Connect the cable, apply the two `nmcli` commands above.
Gate: `ping -c5 10.10.10.2` from the Pi, then start an iperf3 server and run
`iperf3 -c <peer> -t 30`. Expect 900 Mbps or better. If it is far less, fix that
before writing any code, because everything downstream depends on it.

**Phase 0 baseline over Wi-Fi, measured 2026-09-02.** The cable is not run yet, so
this was measured over LTTS-Project as a stand-in. Both directions work and the
machines reach each other fine.

| Path | Throughput | Retransmits |
|---|---|---|
| **Pi -> Jetson** (the direction that carries sensor data) | **140 Mbps** | 0 |
| Jetson -> Pi | 76 Mbps | 7 |
| Latency, either way | 10 ms average, 0% loss | |

This is the useful conclusion: **over Wi-Fi you can run 848x480 at 30 fps today**
(74 Mbps needed against 140 Mbps available), but **1280x720 at 30 fps will not fit**
(188 Mbps needed). So build and debug the entire stack now at 848x480 over Wi-Fi, and
treat the cable as the upgrade that unlocks 720p. Nothing in the software has to
change when you switch, only the IP addresses and the resolution.

Note the 10 ms Wi-Fi latency and the retransmits in the Jetson to Pi direction. The
direct cable should bring latency under 1 ms and eliminate retransmits, which matters
more for closed-loop control than for raw throughput.

Practical note when running iperf3 over SSH: backgrounding the server with `nohup` or
`-D` does not survive the SSH session here. Use `sudo systemd-run --unit=iperf3srv
--collect iperf3 -s` on the Pi, which has passwordless sudo. The Jetson does **not**
have passwordless sudo, so run the server on the Pi and the client on the Jetson.

**Phase 1, raw streaming at 848x480.**
Pi publishes uncompressed depth and colour, Jetson subscribes and counts frames.
Gate: sustained 30 fps with no growing latency. This proves the transport before
compression complicates the picture.

**Phase 2, compression.**
Add JPEG for colour and zstd for depth. **Ratios already measured**, see section 3:
depth 3.15 to 3.72x, colour 13.35 to 13.89x. Reference script kept at
`/home/ras1/jetson-link/bw.py` on the Pi.
Gate: sustained 30 fps with compression on, and CPU headroom left on the Pi. The
bandwidth question is already answered, so this phase is only about CPU cost.

**Phase 3, detection on the Hailo.**
Run `yolov8s_h8.hef` on the D455 colour frames, add boxes as part 3 of the message.
**Already proven end to end**, see section 9: 87.5 fps, NMS on chip. Reference script
at `/home/ras1/jetson-link/hailo_yolo.py`.
Gate: detection adds no more than a few milliseconds to the frame period, and the Pi
does not thermally throttle. Confirm `vcgencmd get_throttled` still returns 0x0 under
sustained load.

**Phase 4, Jetson side.**
Reconstruct the cloud on GPU from depth plus intrinsics, colourise from the JPEG,
publish `sensor_msgs/PointCloud2` and `vision_msgs/Detection2DArray`.
Gate: cloud visible in RViz2 with correct colours and sane geometry.

**Phase 5, tuning.**
MTU, socket buffers, conflate behaviour, chrony.
Gate: end to end latency measured from RealSense capture timestamp to ROS 2 publish,
and a decision on whether 720p30 or 848x480 at 60 is the better operating point.

## 9. Things to verify before or during Phase 0

Resolved on 2026-09-02:

- ~~Pi `eth0` maximum MTU~~ **Answered**: `maxmtu 10222` on the Pi, `9194` on the
  Jetson. MTU 9000 is safe on both.
- ~~Real compression ratios~~ **Answered**: measured, see section 3. 720p30 fits in
  188 Mbps, a fifth of the link.
- ~~Can the Pi and Jetson already reach each other over LTTS-Project~~ **Answered:
  yes.** From the Pi, `ping 192.168.94.77` succeeds at about 11 ms and port 22 is
  open. You can build and test the whole software stack over Wi-Fi before running any
  cable. It is not a substitute for the cable at full resolution, but it unblocks all
  of Phases 1 to 4 today.

- ~~Whether `hailort` exposes a YOLO pipeline drivable from Python on numpy frames~~
  **Answered: yes, and it is easy.** See below.

Still open:

- **Whether the direct link negotiates 1000 Mbps.** See the risk below, this one
  matters.

### Hailo YOLO from Python, verified 2026-09-02

Ran `yolov8s_h8.hef` on a real D455 colour frame through `hailo_platform` 4.20.0:

```
model input   : yolov8s/input_layer1  (640, 640, 3)
model output  : yolov8s/yolov8_nms_postprocess  (80, 5, 100)
inference     : 87.5 fps, 11.4 ms per frame
detection     : class 0 (person) conf 0.48, box [0.006, 0.732, 0.762, 0.998]
```

Three things make Phase 3 much easier than feared:

1. **The full Python API is present**: `VDevice`, `HEF`, `InferVStreams`,
   `ConfigureParams`, `InputVStreamParams`, `OutputVStreamParams`, `FormatType`. It
   takes numpy arrays directly, so no `rpicam-apps` dependency and no GStreamer.
2. **NMS runs on the Hailo.** The output is already boxes as
   `[y0, x0, y1, x1, score]` normalised to 0..1, grouped per class, up to 100 per
   class. There is no anchor decoding or NMS to implement.
3. **87.5 fps against a 30 fps camera.** Detection uses about a third of the frame
   budget and leaves the Hailo two thirds idle.

Models shipped in `/usr/share/hailo-models/`, note the `_h8` suffix builds are for
your Hailo-8 rather than the smaller 8L: `yolov8s_h8.hef`, `yolov6n_h8.hef`,
`yolov5n_seg_h8.hef`, `yolov8s_pose_h8.hef`.

The only work left for Phase 3 is scaling boxes from 640x640 normalised coordinates
back into full colour-frame pixels, and mapping the 80 COCO class indices to names.

Working reference scripts, saved outside `/tmp` so they survive a reboot:

| Path on the Pi | What it does |
|---|---|
| `/home/ras1/jetson-link/hailo_yolo.py` | grabs a D455 frame, runs YOLOv8 on the Hailo, prints boxes and fps |
| `/home/ras1/jetson-link/bw.py` | measures depth/colour compression ratios and bandwidth at both resolutions |

### Current cabling, for reference

As of 2026-09-02 the Pi and Jetson are **not** cabled to each other. Both Ethernet
ports are in use elsewhere:

| Port | State |
|---|---|
| Pi `eth0` | carrier up, **1000 Mb**, no IPv4 address, plugged into something unidentified |
| Jetson `enP8p1s0` | carrier up, **100 Mb**, holds 192.168.123.120/24 |
| Laptop `Ethernet`, `Ethernet 2` | both disconnected |

Whatever the Jetson is currently attached to on 192.168.123.0/24 will have to be
unplugged, or moved, to free the port for this link.

## 10. Risks and notes

- **The Jetson Ethernet port is currently running at 100 Mbps, not 1000.** Verified
  2026-09-02: `enP8p1s0` reports `speed=100Mb`. That is almost certainly the cable or
  the device it is presently attached to rather than the port itself, since the Orin
  Nano has gigabit and the `r8168` driver supports it. **But if the direct link ends
  up negotiating 100 Mbps, the whole plan changes**: 720p30 at 188 Mbps would not fit,
  and you would be forced down to 848x480 at 74 Mbps with little headroom. Check
  `cat /sys/class/net/enP8p1s0/speed` reads `1000` immediately after connecting the
  cable, before anything else. A cheap or damaged cable is the usual cause of a
  gigabit port falling back to 100.
- **The Jetson has no passwordless sudo**, the Pi does. Anything needing root on the
  Jetson has to be done interactively. This is why the iperf3 server was run on the Pi.
- **`iperf3` is now installed on both** (Pi 3.12, Jetson 3.9), done 2026-09-02.
- **The Pi has been unreliable about staying on the network.** It has dropped off
  Tailscale several times, including while this plan was being written. Work out
  whether that is Wi-Fi power management, the cloned MAC, or power, before relying on
  it as a sensor node. The direct cable helps here by giving a second independent path.
- **A correction to an earlier assumption.** The Pi being unreachable at
  192.168.94.68 from the laptop was previously attributed to AP client isolation on
  LTTS-Project. That explanation is wrong: the Jetson is also on Wi-Fi, at
  192.168.94.77, and is reachable from the laptop. The real cause is unknown and worth
  revisiting. The cloned MAC is the obvious first suspect.
- **Thermals.** The Pi now has the active cooler and idles near 32C with plenty of
  headroom. Recheck under sustained JPEG encode plus Hailo inference.
- **Power.** The rover servo rail is fed from the barrel jack and has been found at
  0.1V more than once. Unrelated to this link, but it will look like a mysterious
  failure if the gimbal is part of the same test.
- **USB is the real ceiling.** The D455 measured 30.0 Hz at 720p and 48 Hz at
  848x480 for depth plus colour over USB 3.2. There is no point sizing the network
  for more than the camera can deliver.

## 11. Alternative worth considering first

If the Jetson sits physically close to the rover, connecting the D455 directly to the
Jetson removes this entire link and all of its failure modes. The Pi would keep the
IMX500, the gimbal and rover control, and the Jetson would own depth end to end. That
is strictly simpler and worth a moment of thought before building any of the above.
This plan assumes you have a reason to keep the camera on the Pi, most likely that it
has to ride on the moving platform.
