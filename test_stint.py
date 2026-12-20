import unittest
import numpy as np
from stint import estimate, Car


class TestStint(unittest.TestCase):
    def test_straight(self):
        path = [[0,0],[50,0],[100,0]]
        t, v = estimate(path, Car(10, 2, 6, 80), 5)
        self.assertAlmostEqual(t, (425**.5-5)/2)
        with self.assertRaises(ValueError):
            estimate(path, Car(10, 2, 6, 80), 40, 10)

    def test_grip(self):
        a = np.linspace(0,1,51)
        path = 40*np.column_stack([np.sin(a),np.cos(a)])
        for grip in [10,15]:
            t, v = estimate(path, Car(grip, 8, 10, 80), 18)
            self.assertAlmostEqual(v[-1], (40*grip)**.5)

    def test_braking(self):
        _, v = estimate([[0,0],[100,0],[110,0]], Car(10, 6, 5, 80), 20, 10)
        self.assertAlmostEqual(v[1]**2, 200)
