import struct
import unittest

from gt7_telemetry import KEY, MAGIC, _salsa20_block, decrypt_packet, parse_packet


def _encrypt_packet(plain, iv1=0x12345678):
    iv2 = iv1 ^ 0xDEADBEAF
    nonce = struct.pack("<II", iv2, iv1)
    ks = b"".join(_salsa20_block(KEY, nonce, ctr) for ctr in range(5))
    raw = bytearray(a ^ b for a, b in zip(plain[:296], ks[:296]))
    raw[0x40:0x44] = struct.pack("<I", iv1)
    return bytes(raw)


class TestGT7Telemetry(unittest.TestCase):
    def test_decrypt_and_parse(self):
        plain = bytearray(296)
        struct.pack_into("<I", plain, 0x00, MAGIC)
        struct.pack_into("<3f", plain, 0x04, -1302.15, -6.75, -985.46)
        struct.pack_into("<f", plain, 0x44, 78.0)
        struct.pack_into("<f", plain, 0x48, 100.0)
        struct.pack_into("<f", plain, 0x4C, 50.0)  # 180 kph
        struct.pack_into("<2h", plain, 0x74, 3, 6)
        struct.pack_into("<H", plain, 0x8E, 0x0001)  # on_track=True, paused=False
        struct.pack_into("<3f", plain, 0x2C, 0.01, -0.35, 0.02)  # yaw_rate=-0.35
        struct.pack_into("<4f", plain, 0x60, 82.0, 84.0, 79.0, 80.0)
        # 50 m/s = 180 kph; radius 0.35m -> nominal rps = 142.857; rear wheelspin +15%
        struct.pack_into("<4f", plain, 0xA4, 142.857, 142.857, 164.286, 164.286)
        struct.pack_into("<4f", plain, 0xB4, 0.35, 0.35, 0.35, 0.35)
        struct.pack_into("<i", plain, 0x124, 1949)
        raw = _encrypt_packet(bytes(plain))
        dec = decrypt_packet(raw)
        self.assertIsNotNone(dec)
        pkt = parse_packet(dec)
        self.assertAlmostEqual(pkt["x"], -1302.15, places=2)
        self.assertAlmostEqual(pkt["z"], -985.46, places=2)
        self.assertAlmostEqual(pkt["speed_kph"], 180.0, places=2)
        self.assertAlmostEqual(pkt["fuel_pct"], 78.0, places=2)
        self.assertEqual(pkt["lap"], 3)
        self.assertTrue(pkt["on_track"])
        self.assertFalse(pkt["paused"])
        self.assertAlmostEqual(pkt["yaw_rate"], -0.35, places=2)
        self.assertEqual(pkt["car_id"], 1949)
        self.assertAlmostEqual(pkt["front_slip"], 0.0, places=2)
        self.assertAlmostEqual(pkt["rear_slip"], 0.15, places=2)

    def test_wait_fresh_returns_latest_queued_packet(self):
        import socket
        from gt7_telemetry import GT7Telemetry

        tel = GT7Telemetry.__new__(GT7Telemetry)
        tel.ps5_ip = "127.0.0.1"
        tel.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tel.sock.bind(("127.0.0.1", 0))
        tel.sock.setblocking(False)
        tel._last_hb = 1e18  # suppress heartbeat send
        tel.latest = None
        port = tel.sock.getsockname()[1]

        def _make_pkt(speed_ms):
            p = bytearray(296)
            struct.pack_into("<I", p, 0x00, MAGIC)
            struct.pack_into("<f", p, 0x4C, speed_ms)
            struct.pack_into("<H", p, 0x8E, 0x0001)
            return _encrypt_packet(bytes(p))

        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Queue two packets back-to-back; wait_fresh should return the newest one (60 m/s)
            tx.sendto(_make_pkt(30.0), ("127.0.0.1", port))
            tx.sendto(_make_pkt(60.0), ("127.0.0.1", port))
            pkt, fresh = tel.wait_fresh(timeout=0.2)
            self.assertTrue(fresh)
            self.assertIsNotNone(pkt)
            self.assertAlmostEqual(pkt["speed_kph"], 216.0, places=1)
        finally:
            tx.close()
            tel.close()


if __name__ == "__main__":
    unittest.main()
