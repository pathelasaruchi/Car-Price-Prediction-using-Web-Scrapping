"""Focused tests for schema validation, deterministic features, and split safety."""

import unittest

import pandas as pd

from src.data_cleaning import validate_and_clean_data
from src.data_splitting import create_cv_splits, create_holdout_split
from src.feature_engineering import engineer_features, get_model_feature_columns


def _source_rows() -> pd.DataFrame:
    """Create a small in-memory version of the observed Cars24 CSV schema."""
    rows = []
    prices = [100_000, 110_000, 120_000, 130_000, 140_000, 5_900_000]
    for index, price in enumerate(prices):
        rows.append(
            {
                "car_name": f"Brand Model {index // 2}",
                "year": 2020,
                "km_driven": 20_000 + index,
                "fuel_type": "Cng" if index == 0 else "Petrol",
                "transmission": "Manual",
                "city": "Gurgaon",
                "price": price,
                "url": f"https://example.test/car/{index}",
            }
        )
    rows.append(
        {
            "car_name": "Invalid year car",
            "year": 3000,
            "km_driven": -1,
            "fuel_type": "Petrol",
            "transmission": "Manual",
            "city": "Gurgaon",
            "price": 160_000,
            "url": "https://example.test/car/impossible-features",
        }
    )
    rows.append(
        {
            "car_name": "Invalid target car",
            "year": 2018,
            "km_driven": 50_000,
            "fuel_type": "Petrol",
            "transmission": "Manual",
            "city": "Gurgaon",
            "price": 0,
            "url": "https://example.test/car/invalid-target",
        }
    )
    return pd.DataFrame(rows)


class DataCleaningTests(unittest.TestCase):
    def test_removes_exact_duplicates_and_invalid_targets_but_keeps_price_outlier(self) -> None:
        source = _source_rows()
        source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
        original_row_count = len(source)

        cleaned, audit = validate_and_clean_data(source, reference_year=2026)

        self.assertEqual(len(source), original_row_count)
        self.assertEqual(audit["exact_duplicate_rows_removed"], 1)
        self.assertEqual(audit["impossible_values"]["year"], 1)
        self.assertEqual(audit["impossible_values"]["km_driven"], 1)
        self.assertEqual(audit["impossible_values"]["price"], 1)
        self.assertEqual(audit["outlier_summary"]["price"]["count"], 1)
        self.assertIn(5_900_000, cleaned["price"].to_numpy())
        self.assertEqual(cleaned.loc[cleaned["car_name"].eq("Brand Model 0"), "fuel_type"].iloc[0], "CNG")
        self.assertTrue(cleaned["price"].gt(0).all())
        self.assertTrue(cleaned["year"].isna().any())
        self.assertTrue(cleaned["km_driven"].isna().any())


class FeatureEngineeringTests(unittest.TestCase):
    def test_engineers_age_rate_and_title_proxies_without_target_leakage(self) -> None:
        cleaned, _ = validate_and_clean_data(_source_rows(), reference_year=2026)
        featured = engineer_features(cleaned, reference_year=2026)
        features, categorical, numerical = get_model_feature_columns(featured)

        self.assertEqual(featured.loc[0, "car_age"], 6)
        self.assertAlmostEqual(featured.loc[0, "km_per_year"], 20_000 / 6)
        self.assertTrue(featured.loc[featured["year"].eq(2020), "km_per_year"].notna().all())
        self.assertNotIn("price", features)
        self.assertIn("price", featured.columns)
        self.assertIn("car_name", categorical)
        self.assertIn("car_age", numerical)
        self.assertIn("car_name_group", featured.columns)

    def test_current_year_vehicle_has_missing_annual_mileage_not_division_by_zero(self) -> None:
        cleaned, _ = validate_and_clean_data(_source_rows(), reference_year=2026)
        featured = engineer_features(cleaned, reference_year=2026)
        current_year_rows = featured["year"].eq(2020)  # Reference year is overridden below.
        current_year_featured = engineer_features(cleaned, reference_year=2020)

        self.assertTrue(current_year_featured.loc[current_year_rows, "km_per_year"].isna().all())


class DataSplitTests(unittest.TestCase):
    def test_holdout_excludes_target_and_group_folds_do_not_overlap_titles(self) -> None:
        cleaned, _ = validate_and_clean_data(_source_rows(), reference_year=2026)
        featured = engineer_features(cleaned, reference_year=2026)
        feature_columns, _, _ = get_model_feature_columns(featured)
        split = create_holdout_split(
            featured,
            feature_columns,
            test_size=0.25,
            random_state=42,
        )

        self.assertNotIn("price", split.X_train.columns)
        self.assertEqual(len(split.X_test), 2)
        cv_splits = create_cv_splits(
            split.X_train,
            split.y_train,
            groups=split.groups_train,
            n_splits=2,
            n_repeats=2,
        )
        self.assertEqual(len(cv_splits["KFold"]), 2)
        self.assertEqual(len(cv_splits["RepeatedKFold"]), 4)
        for train_indices, validation_indices in cv_splits["GroupKFold"]:
            train_groups = set(split.groups_train.iloc[train_indices])
            validation_groups = set(split.groups_train.iloc[validation_indices])
            self.assertTrue(train_groups.isdisjoint(validation_groups))


if __name__ == "__main__":
    unittest.main()

