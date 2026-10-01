#!/bin/bash
# setup_blackfly.sh - one-time setup so the FLIR Blackfly S BFS-U3-50S4C
# (USB 1e10:4000, WELD_INSPECTION.md section 3) can be opened by the jetson1
# user, from tank_venv, through Aravis.
#
#   sudo bash /mnt/ssd/Megatron-weld/setup_blackfly.sh
#
# Three things, all of which need root, and nothing else:
#
#   1. Aravis 0.8 from Ubuntu's own repositories: the open-source driver for
#      USB3 Vision (GenICam) cameras. FLIR's own Spinnaker SDK is behind a
#      login on Teledyne's site. python3-gi is already installed and
#      tank_venv has include-system-site-packages = true, so this package is
#      all the robot's Python is missing ("Namespace Aravis not available").
#   2. A udev rule giving the plugdev group (jetson1 is in it) read and write
#      on the camera. Without it the node is crw-rw-r-- root root and only
#      root can open the camera.
#   3. The USB buffer. usbfs_memory_mb is 16; FLIR asks for 1000 for a camera
#      this size, or frames arrive incomplete. A boot service makes it stick,
#      so it does not silently fall back to 16 after a reboot.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run it with sudo:  sudo bash $0"; exit 1; }

echo "== 1/3  Aravis"
apt-get install -y aravis-tools gir1.2-aravis-0.8 \
  || { apt-get update && apt-get install -y aravis-tools gir1.2-aravis-0.8; }

echo "== 2/3  camera access for the plugdev group"
cat > /etc/udev/rules.d/40-flir-blackfly.rules <<'RULE'
# FLIR / Point Grey USB3 Vision cameras (vendor 1e10): plugdev may open them.
# Written by /mnt/ssd/Megatron-weld/setup_blackfly.sh (weld-inspection branch).
SUBSYSTEM=="usb", ATTRS{idVendor}=="1e10", MODE="0664", GROUP="plugdev"
RULE
udevadm control --reload-rules
udevadm trigger --subsystem-match=usb --attr-match=idVendor=1e10

echo "== 3/3  USB buffer, now and at every boot"
cat > /etc/systemd/system/usbfs-memory.service <<'UNIT'
[Unit]
Description=USB buffer large enough for the FLIR Blackfly S (1000 MB)
Documentation=file:///mnt/ssd/Megatron-weld/WELD_INSPECTION.md

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'echo 1000 > /sys/module/usbcore/parameters/usbfs_memory_mb'

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now usbfs-memory.service

echo
echo "usbfs_memory_mb : $(cat /sys/module/usbcore/parameters/usbfs_memory_mb)   (want 1000)"
cam=$(lsusb -d 1e10: | awk '{printf "/dev/bus/usb/%s/%s", $2, substr($4, 1, 3)}')
if [ -n "$cam" ]; then
  echo "camera node     : $(ls -l "$cam")   (want group plugdev, rw-rw-r--)"
else
  echo "camera node     : NOT FOUND - is it plugged into a USB-A port on the Jetson?"
fi
echo "Done. Tell Claude it is installed."
