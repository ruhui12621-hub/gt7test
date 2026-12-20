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

class ExtendedTests(unittest.TestCase):
    def test_bridge_and_end(self):
        from dunlop import ThroughLeft
        p = ThroughLeft()
        frame = np.zeros((540,960,3),np.uint8)
        frame[276:332,290:670,2] = 200
        p.update(24,frame)
        frame.fill(0)
        self.assertEqual(p.update(32,frame),(4400,212,0))
        frame[226:248,340:620,0] = 180
        self.assertEqual(p.update(34,frame),(0,184,0))
        self.assertEqual(p.update(36,frame),(-8300,184,0))
        self.assertEqual(p.update(38,frame),(-4800,184,0))
        self.assertEqual(p.update(39.2,frame),(0,0,0))
        self.assertTrue(p.done)

    def test_missing_anchor(self):
        from dunlop import ThroughLeft
        p = ThroughLeft()
        self.assertEqual(p.update(35.5,np.zeros((540,960,3),np.uint8)),(0,0,0))
        self.assertTrue(p.done)
