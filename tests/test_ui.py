"""Focused tests for freight-rate UI prediction inputs."""

import unittest

import pandas as pd

from ui.app import (
    build_location_lookup,
    load_assets,
    predict_rates,
    prepare_inputs,
)


class FreightRateUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.model = load_assets()
        cls.pickup_locations = build_location_lookup(
            cls.train, "pickup", "pickup_lat", "pickup_lon"
        )
        cls.delivery_locations = build_location_lookup(
            cls.train, "delivery", "delivery_lat", "delivery_lon"
        )
        cls.sample = {
            "pickup": cls.pickup_locations.index[0],
            "delivery": cls.delivery_locations.index[0],
            "equipment": cls.train["equipment"].mode().iloc[0],
            "distance": 800.0,
            "weight": 30_000.0,
            "date": "2025-12-01",
            "market_index": 1.0,
            "quote_signal": 2.0,
        }

    def test_batch_input_returns_ordered_positive_estimates(self) -> None:
        loads = pd.DataFrame(
            [
                self.sample,
                {**self.sample, "distance": 1_200.0},
            ]
        )

        results = predict_rates(
            loads,
            self.train,
            self.model,
            self.pickup_locations,
            self.delivery_locations,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results["load_id"].tolist(), ["UI-000001", "UI-000002"])
        self.assertTrue(results["predicted_rate"].gt(0).all())

    def test_unknown_city_is_rejected(self) -> None:
        invalid = pd.DataFrame([{**self.sample, "pickup": "Not A City"}])

        with self.assertRaisesRegex(ValueError, "Unknown pickup city"):
            prepare_inputs(invalid, self.pickup_locations, self.delivery_locations)


if __name__ == "__main__":
    unittest.main()
