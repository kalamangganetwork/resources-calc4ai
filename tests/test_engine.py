import unittest
from uarc.engine import Model, Hardware, weights, kv_cache, evaluate, capability

class TestUARC(unittest.TestCase):
    def setUp(self):
        self.m = Model('test 8B', 8, 4.5, 32, 8, 128, 8192)
        self.h = Hardware('host', 48, 4, 40, 100)
    def test_weights(self): self.assertAlmostEqual(weights(self.m), 4.191, places=2)
    def test_kv(self): self.assertAlmostEqual(kv_cache(self.m), 1.0, places=2)
    def test_cpu_fit(self): self.assertTrue(evaluate(self.m, self.h, 'cpu')['feasible'])
    def test_scan(self): self.assertEqual(capability([self.m], self.h)[0]['status'], 'feasible')

if __name__ == '__main__': unittest.main()
