import unittest
from datetime import time

from src.factory_data import _composition, _liquor_ratio


class FactoryDataParsingTests(unittest.TestCase):
    def test_liquor_ratio_from_excel_time(self):
        self.assertEqual(_liquor_ratio(time(1, 35)), 35.0)

    def test_liquor_ratio_from_ratio_text(self):
        self.assertEqual(_liquor_ratio("01:08:00"), 8.0)

    def test_cotton_spandex_composition(self):
        self.assertEqual(
            _composition("97 % COTTON 3 % SPANDEX"),
            ("Cotton-Spandex (97/3)", 0.97),
        )

    def test_pure_cotton_composition(self):
        self.assertEqual(_composition("100 % COTTON"), ("100% Cotton", 1.0))


if __name__ == "__main__":
    unittest.main()
