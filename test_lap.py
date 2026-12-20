import unittest
import numpy as np
from analyze import read, metrics
from lemans import PATH, Pilot, project, zone
from replay import line, position
from splits import splits

class Tests(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(metrics(list(read('baseline.csv'))),(2740,496,527,186))

    def test_map(self):
        self.assertIsNone(project(835,80))
        self.assertEqual(zone(project(*PATH[-1])),'dunlop')
        f = np.zeros((540,960,3),np.uint8)
        f[37:41,803:806,2] = 150
        self.assertEqual(zone(position(f)),'dunlop')
        f[45:49,837:840,2] = 150
        self.assertIsNone(position(f))

    def test_markings(self):
        f = np.zeros((540,960,3),np.uint8)
        f[285:290,500:514] = [80,120,122]
        self.assertIsNone(line(f))
        f[305:311,505:529] = [80,120,122]
        self.assertTrue(20<line(f)<50)

    def test_loss(self):
        p = Pilot()
        for _ in range(10):
            s,g = p.update(200,'straight_1',.05)
            self.assertLessEqual(abs(s),6200)
        for _ in range(5):
            s,g = p.update(None,'straight_1',.05)
        self.assertEqual(g,0)

    def test_spike(self):
        p = Pilot()
        for x in (0,0,300):
            s,_ = p.update(x,'ford',.05)
        self.assertEqual(s,0)

    def test_split(self):
        zones = ['dunlop','straight_1','chicane_1','unknown','return']
        rows = [dict(zone=z,elapsed_s=i*3+j) for i,z in enumerate(zones) for j in range(3)]
        self.assertEqual(list(splits(rows)),[('straight_1',3,3)])
