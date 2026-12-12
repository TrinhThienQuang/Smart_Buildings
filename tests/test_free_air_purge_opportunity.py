import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_free_air_purge_opportunity import opportunities


class PurgeOpportunityTests(unittest.TestCase):
    def test_causal_and_never_requires_compressor_or_occupied_operation(self):
        n = 310
        temperature = np.full((n, 3), 308.)
        outside = np.full(n, 299.); outside[:10] = 310.
        count = np.zeros(n); comfortable = np.zeros(n, dtype=bool)
        running = np.zeros(n, dtype=bool)
        count[289] = 1.; comfortable[290] = True; running[291] = True; outside[292] = 306.
        before = opportunities(temperature, outside, count, comfortable, running, 292., 297.)
        self.assertTrue(before[0][287])
        self.assertFalse(before[0][:287].any())
        self.assertFalse(before[0][289:293].any())
        temperature[295:] += 100.; outside[295:] = 270.; count[295:] = 10.
        after = opportunities(temperature, outside, count, comfortable, running, 292., 297.)
        for first, second in zip(before, after):
            np.testing.assert_array_equal(first[:295], second[:295])


if __name__ == '__main__':
    unittest.main()
