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


if __name__ == "__main__":
    unittest.main()
