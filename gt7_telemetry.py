"""Pure-Python GT7 UDP telemetry client (PS5 port 33739/33740, Salsa20 decrypted).

Provides exact 60 Hz world position (x, y, z), velocity, speed_kph, fuel_pct,
lap count, and pause/on-track flags with zero external crypto dependencies.
"""

import select
import socket
import struct
import time

KEY = b"Simulator Interface Packet GT7 ver 0.0"[:32]
MAGIC = 0x47375330
SEND_PORT = 33739
RECV_PORT = 33740


def _rotl32(v, c):
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def _salsa20_block(key32, nonce8, counter64):
    sigma = b"expand 32-byte k"
    c = struct.unpack("<4I", sigma)
    k = struct.unpack("<8I", key32)
    n = struct.unpack("<2I", nonce8)
    ctr = (counter64 & 0xFFFFFFFF, (counter64 >> 32) & 0xFFFFFFFF)
    state = [
        c[0], k[0], k[1], k[2],
        k[3], c[1], n[0], n[1],
        ctr[0], ctr[1], c[2], k[4],
        k[5], k[6], k[7], c[3],
    ]
    x = list(state)
    for _ in range(10):
        # Column rounds
        x[4] ^= _rotl32((x[0] + x[12]) & 0xFFFFFFFF, 7)
        x[8] ^= _rotl32((x[4] + x[0]) & 0xFFFFFFFF, 9)
        x[12] ^= _rotl32((x[8] + x[4]) & 0xFFFFFFFF, 13)
        x[0] ^= _rotl32((x[12] + x[8]) & 0xFFFFFFFF, 18)

        x[9] ^= _rotl32((x[5] + x[1]) & 0xFFFFFFFF, 7)
        x[13] ^= _rotl32((x[9] + x[5]) & 0xFFFFFFFF, 9)
        x[1] ^= _rotl32((x[13] + x[9]) & 0xFFFFFFFF, 13)
        x[5] ^= _rotl32((x[1] + x[13]) & 0xFFFFFFFF, 18)

        x[14] ^= _rotl32((x[10] + x[6]) & 0xFFFFFFFF, 7)
        x[2] ^= _rotl32((x[14] + x[10]) & 0xFFFFFFFF, 9)
        x[6] ^= _rotl32((x[2] + x[14]) & 0xFFFFFFFF, 13)
        x[10] ^= _rotl32((x[6] + x[2]) & 0xFFFFFFFF, 18)

        x[3] ^= _rotl32((x[15] + x[11]) & 0xFFFFFFFF, 7)
        x[7] ^= _rotl32((x[3] + x[15]) & 0xFFFFFFFF, 9)
        x[11] ^= _rotl32((x[7] + x[3]) & 0xFFFFFFFF, 13)
        x[15] ^= _rotl32((x[11] + x[7]) & 0xFFFFFFFF, 18)
        # Row rounds
        x[1] ^= _rotl32((x[0] + x[3]) & 0xFFFFFFFF, 7)
        x[2] ^= _rotl32((x[1] + x[0]) & 0xFFFFFFFF, 9)
        x[3] ^= _rotl32((x[2] + x[1]) & 0xFFFFFFFF, 13)
        x[0] ^= _rotl32((x[3] + x[2]) & 0xFFFFFFFF, 18)

        x[6] ^= _rotl32((x[5] + x[4]) & 0xFFFFFFFF, 7)
        x[7] ^= _rotl32((x[6] + x[5]) & 0xFFFFFFFF, 9)
        x[4] ^= _rotl32((x[7] + x[6]) & 0xFFFFFFFF, 13)
        x[5] ^= _rotl32((x[4] + x[7]) & 0xFFFFFFFF, 18)

        x[11] ^= _rotl32((x[10] + x[9]) & 0xFFFFFFFF, 7)
        x[8] ^= _rotl32((x[11] + x[10]) & 0xFFFFFFFF, 9)
        x[9] ^= _rotl32((x[8] + x[11]) & 0xFFFFFFFF, 13)
        x[10] ^= _rotl32((x[9] + x[8]) & 0xFFFFFFFF, 18)

        x[12] ^= _rotl32((x[15] + x[14]) & 0xFFFFFFFF, 7)
        x[13] ^= _rotl32((x[12] + x[15]) & 0xFFFFFFFF, 9)
        x[14] ^= _rotl32((x[13] + x[12]) & 0xFFFFFFFF, 13)
        x[15] ^= _rotl32((x[14] + x[13]) & 0xFFFFFFFF, 18)
    return struct.pack("<16I", *((x[i] + state[i]) & 0xFFFFFFFF for i in range(16)))


def decrypt_packet(data):
    """Decrypt a raw 296-byte GT7 telemetry packet. Returns bytes or None."""
    if len(data) < 296:
        return None
    iv1 = struct.unpack("<I", data[0x40:0x44])[0]
    iv2 = iv1 ^ 0xDEADBEAF
    nonce = struct.pack("<II", iv2, iv1)
    keystream = b"".join(_salsa20_block(KEY, nonce, ctr) for ctr in range(5))
    plain = (
        int.from_bytes(data[:296], "little") ^ int.from_bytes(keystream[:296], "little")
    ).to_bytes(296, "little")
    if struct.unpack("<I", plain[0:4])[0] != MAGIC:
        return None
    return plain


def parse_packet(plain):
    """Parse decrypted 296-byte GT7 telemetry packet into a clean dict with slip/yaw/car_id."""
    x, y, z = struct.unpack("<3f", plain[0x04:0x10])
    vx, vy, vz = struct.unpack("<3f", plain[0x10:0x1C])
    pitch, yaw, roll = struct.unpack("<3f", plain[0x1C:0x28])
    ang_vx, ang_vy, ang_vz = struct.unpack("<3f", plain[0x2C:0x38])
    rpm = struct.unpack("<f", plain[0x3C:0x40])[0]
    fuel = struct.unpack("<f", plain[0x44:0x48])[0]
    fuel_cap = struct.unpack("<f", plain[0x48:0x4C])[0]
    speed_ms = struct.unpack("<f", plain[0x4C:0x50])[0]
    tire_temp = struct.unpack("<4f", plain[0x60:0x70])
    lap, total_laps = struct.unpack("<2h", plain[0x74:0x78])
    best_ms, last_ms = struct.unpack("<2i", plain[0x78:0x80])
    flags = struct.unpack("<H", plain[0x8E:0x90])[0]
    gear_byte = plain[0x90]
    gear = gear_byte & 0x0F
    throttle, brake = plain[0x91], plain[0x92]
    wheel_rps = struct.unpack("<4f", plain[0xA4:0xB4])
    wheel_rad = struct.unpack("<4f", plain[0xB4:0xC4])
    car_id = struct.unpack("<i", plain[0x124:0x128])[0]

    speed_kph = speed_ms * 3.6
    wheel_kph = tuple(abs(w) * r * 3.6 for w, r in zip(wheel_rps, wheel_rad))
    denom = max(speed_kph, 15.0)
    if wheel_rad[0] > 0.05 and wheel_rad[2] > 0.05:
        v_front = 0.5 * (wheel_kph[0] + wheel_kph[1])
        v_rear = 0.5 * (wheel_kph[2] + wheel_kph[3])
        front_slip = (v_front - speed_kph) / denom
        rear_slip = (v_rear - speed_kph) / denom
    else:
        front_slip = 0.0
        rear_slip = 0.0

    return {
        "x": x,
        "y": y,
        "z": z,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "yaw_rate": ang_vy,
        "ang_vel": (ang_vx, ang_vy, ang_vz),
        "rpm": rpm,
        "fuel": fuel,
        "fuel_cap": fuel_cap,
        "fuel_pct": (100.0 * fuel / fuel_cap) if fuel_cap > 0 else 0.0,
        "speed_kph": speed_kph,
        "tire_temp": tire_temp,
        "wheel_kph": wheel_kph,
        "front_slip": front_slip,
        "rear_slip": rear_slip,
        "max_slip": max(abs(front_slip), abs(rear_slip)),
        "gear": gear,
        "car_id": car_id,
        "lap": lap,
        "total_laps": total_laps,
        "best_ms": best_ms,
        "last_ms": last_ms,
        "on_track": bool(flags & 1),
        "paused": bool(flags & 2),
        "asm_active": bool(flags & 0x0400),
        "tcs_active": bool(flags & 0x0800),
        "throttle": throttle,
        "brake": brake,
    }


class GT7Telemetry:
    """Non-blocking UDP telemetry reader with automatic heartbeat."""

    def __init__(self, ps5_ip="192.168.123.8", timeout=0.05):
        self.ps5_ip = ps5_ip
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", RECV_PORT))
        self.sock.settimeout(timeout)
        self._last_hb = 0.0
        self.latest = None

    def heartbeat(self):
        now = time.monotonic()
        if now - self._last_hb >= 0.8:
            self.sock.sendto(b"A", (self.ps5_ip, SEND_PORT))
            self._last_hb = now

    def poll(self):
        """Drain queued UDP packets and decrypt only the freshest valid packet."""
        self.heartbeat()
        raw_pkts = []
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
                raw_pkts.append(data)
            except (socket.timeout, BlockingIOError):
                break
        for data in reversed(raw_pkts):
            plain = decrypt_packet(data)
            if plain is not None:
                self.latest = parse_packet(plain)
                break
        return self.latest

    def wait_fresh(self, timeout=0.025):
        """Event-driven wait for the next PS5 UDP packet (eliminates fixed-tick phase lag)."""
        self.heartbeat()
        ready, _, _ = select.select([self.sock], [], [], timeout)
        if not ready:
            return self.latest, False
        raw_pkts = []
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
                raw_pkts.append(data)
            except (socket.timeout, BlockingIOError):
                break
        for data in reversed(raw_pkts):
            plain = decrypt_packet(data)
            if plain is not None:
                self.latest = parse_packet(plain)
                return self.latest, True
        return self.latest, False

    def set_nonblocking(self):
        """Switch UDP socket to zero-wait non-blocking mode for true 60.0 Hz control loops."""
        self.sock.setblocking(False)

    def close(self):
        self.sock.close()


if __name__ == "__main__":
    tel = GT7Telemetry("192.168.123.8", timeout=0.5)
    try:
        for _ in range(6):
            pkt = tel.poll()
            if pkt is not None:
                print(
                    f"OK! pos=({pkt['x']:.2f}, {pkt['y']:.2f}, {pkt['z']:.2f}) "
                    f"v={pkt['speed_kph']:.1f}kph fuel={pkt['fuel_pct']:.1f}% "
                    f"lap={pkt['lap']} paused={pkt['paused']} on_track={pkt['on_track']}"
                )
                break
            time.sleep(0.2)
        else:
            print("NO_PACKET")
    finally:
        tel.close()
