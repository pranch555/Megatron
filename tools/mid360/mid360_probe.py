#!/usr/bin/env python3
"""mid360_probe.py - does the Mid-360 answer, on which port, and what does it say?

READ ONLY. It sends the search broadcast the SDK sends and asks a few read-only
questions (Livox command 0x0101). It writes no sensor setting, and needs no root.
Packet layout and checksums from Livox-SDK2 sdk_core/comm/sdk_protocol.cpp.
"""
import select
import socket
import struct
import sys
import time

HOST, LIDAR = "192.168.1.50", "192.168.1.167"
SOF, VER = 0xAA, 0
CMD_SEARCH, CMD_QUERY = 0x0000, 0x0101
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0

DEV = {9: "Mid-360", 35: "Mid-360S", 10: "HAP industrial", 15: "HAP", 16: "PA"}
KEYS = {0x0000: "pcl_data_type", 0x0001: "pattern_mode", 0x0003: "point_send_en",
        0x0004: "lidar_ip_cfg", 0x0005: "state_info_host", 0x0006: "point_host",
        0x0007: "imu_host", 0x000A: "work_mode_set", 0x8000: "sn", 0x8001: "product",
        0x8002: "version_app", 0x8003: "version_loader", 0x8004: "version_hw",
        0x8005: "mac", 0x8006: "cur_work_state", 0x800D: "status_code", 0x8011: "time_sync_type"}


def crc16(b):
    c = 0xFFFF
    for x in b:
        c ^= x << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def crc32(b):
    import zlib
    return zlib.crc32(b) & 0xFFFFFFFF


assert crc16(b"123456789") == 0x29B1        # CRC-16/CCITT-FALSE check value


def pack(cmd, seq, data=b""):
    n = 24 + len(data)
    head = struct.pack("<BBHIHBB6x", SOF, VER, n, seq, cmd, 0, 0)
    return head + struct.pack("<HI", crc16(head), crc32(data) if data else 0) + data


def parse(b):
    if len(b) < 24 or b[0] != SOF:
        return None
    _, ver, n, seq, cmd, ctype, sender = struct.unpack("<BBHIHBB", b[:12])
    crc_ok = struct.unpack("<H", b[18:20])[0] == crc16(b[:18])
    return dict(ver=ver, len=n, seq=seq, cmd=cmd, type=ctype, sender=sender,
                crc_ok=crc_ok, data=b[24:n])


def bound(addr, port, broadcast=True):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if broadcast:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.bind((addr, port))
    return s


# The SDK's own two sockets on 56000, plus its listen port and command port.
send = bound(HOST, 56000)
socks = {send: "host:56000", bound("255.255.255.255", 56000): "broadcast:56000",
         bound("0.0.0.0", 56001): "any:56001", bound(HOST, 56101): "host:56101",
         bound(HOST, 56201): "host:56201"}
cmd = [s for s, n in socks.items() if n == "host:56101"][0]

keys = list(KEYS)
query = struct.pack("<HH", len(keys), 0) + b"".join(struct.pack("<H", k) for k in keys)
replies = {}
t_end = time.monotonic() + SECONDS
next_send = 0.0
seq = 1
sent = 0
while time.monotonic() < t_end:
    now = time.monotonic()
    if now >= next_send:
        send.sendto(pack(CMD_SEARCH, seq), ("255.255.255.255", 56000))
        send.sendto(pack(CMD_SEARCH, seq + 1), (LIDAR, 56000))
        cmd.sendto(pack(CMD_QUERY, seq + 2, query), (LIDAR, 56100))
        seq += 3
        sent += 1
        next_send = now + 1.0
    r, _, _ = select.select(list(socks), [], [], 0.1)
    for s in r:
        b, a = s.recvfrom(4096)
        if a[0] == HOST:
            continue                        # our own broadcast coming back
        replies.setdefault((socks[s], a[0], a[1]), []).append(b)

print(f"sent {sent} rounds of: search broadcast, search unicast, query to :56100")
if not replies:
    print("NO REPLY AT ALL on any socket")
for (sock, ip, port), pkts in sorted(replies.items()):
    p = parse(pkts[-1])
    print(f"\n{len(pkts)} packets on {sock} from {ip}:{port}, {len(pkts[-1])} bytes")
    if p is None:
        print("  not a Livox command packet:", pkts[-1][:24].hex())
        continue
    print(f"  cmd 0x{p['cmd']:04x} type {p['type']} sender {p['sender']} ver {p['ver']} header crc ok {p['crc_ok']}")
    d = p["data"]
    if p["cmd"] == CMD_SEARCH and len(d) >= 18:
        print(f"  ret {d[0]} dev_type {d[1]} = {DEV.get(d[1], 'unknown')}  sn {d[2:18].rstrip(bytes(1)).decode(errors='replace')}")
        if len(d) >= 24:
            print(f"  says its ip {'.'.join(map(str, d[18:22]))} cmd port {struct.unpack('<H', d[22:24])[0]}")
    elif p["cmd"] == CMD_QUERY and len(d) >= 3:
        ret, n = d[0], struct.unpack("<H", d[1:3])[0]
        print(f"  ret {ret}, {n} keys")
        o = 3
        for _ in range(n):
            if o + 4 > len(d):
                break
            k, ln = struct.unpack("<HH", d[o:o + 4])
            v = d[o + 4:o + 4 + ln]
            o += 4 + ln
            name = KEYS.get(k, hex(k))
            if k == 0x8000:
                show = v.rstrip(bytes(1)).decode(errors="replace")
            elif k in (0x0004, 0x0005, 0x0006, 0x0007):
                show = (".".join(map(str, v[:4])) + "  " + v[4:].hex())
            elif k in (0x8002, 0x8003, 0x8004):
                show = ".".join(map(str, v))
            else:
                show = v.hex()
            print(f"    {name:18s} {show}")
