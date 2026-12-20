import unittest
import numpy as np
from dunlop import Dunlop, offset


class SprintTests(unittest.TestCase):
    def test_visual_anchor(self):
        im = np.zeros((540,960,3),np.uint8)
        im[280:310,340:530,2] = 180
        p = Dunlop()
        p.update(17,im)
        self.assertIsNone(p.marker)
        p.update(24,im)
        im.fill(0)
        self.assertEqual(p.update(24.4,im),(-2700,0,165))
        self.assertEqual(p.update(25.2,im),(-28600,110,0))
        self.assertEqual(p.update(29,im),(26800,165,0))
        self.assertEqual(p.update(36,im),(0,0,0))

    def test_direct_color(self):
        im = np.zeros((540,960,3),np.uint8)
        im[285:290,500:514] = (90,130,155)
        self.assertIsNone(offset(im))
        im[305:311,505:529] = (90,130,155)
        self.assertTrue(20 < offset(im) < 50)
