import unittest
from forecast import forecast, right_warning

class BendTest(unittest.TestCase):
    def test_replay(self):
        samples=[(18.41,-37.5,-35),(18.61,-19.9,-15),(18.83,1.05,8),
                 (19.01,11.32,15),(19.2,28,39)]
        self.assertTrue(right_warning(samples))
        self.assertFalse(right_warning(samples[:-1]))
        self.assertFalse(right_warning(samples[:-1]+[(19.2,None,39)]))
        self.assertFalse(right_warning(samples[:-1]+[(19.2,28,-60)]))
        self.assertFalse(right_warning(samples[:-1]+[(20,28,39)]))
        self.assertFalse(right_warning([(i*.2,100,100) for i in range(5)]))
