"""Chạy từ building-energy-rf bằng python -m unittest discover -s tests -v."""

import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from predict import EXAMPLE, predict_file, validate_inputs
from src.evaluate import evaluate_model
from src.experiments import geometry_splits
from src.preprocess import FEATURES, GEOMETRY, TARGETS, UCI_COLUMNS, load_data, preprocessing
from src.train import RESULTS_DIR
from src.tuning import tune_forest


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()

    def test_dataset(self):
        self.assertEqual(self.data.shape, (768, 10))
        self.assertTrue(np.isfinite(self.data).all().all())
        self.assertEqual(self.data[FEATURES].duplicated().sum(), 0)

    def test_cleanup_and_uci_names(self):
        raw = self.data.iloc[[0, 0, 1, 2]].copy()
        raw.columns = UCI_COLUMNS
        raw.iloc[2, 0] = np.inf
        raw.iloc[3, 1] = np.nan
        with patch("src.preprocess.pd.read_excel", return_value=raw):
            clean = load_data()
        pd.testing.assert_frame_equal(clean, self.data.head(1), check_dtype=False)

    def test_invalid_prediction_data(self):
        sample = self.data.head(1)
        for data in [sample.drop(columns="huong_nha"), sample.assign(huong_nha=8),
                     sample.assign(dien_tich_mai=np.inf), sample.assign(phan_bo_dien_tich_kinh=1.5)]:
            with self.assertRaises(ValueError):
                validate_inputs(data)

    def test_random_split(self):
        train, test, y_train, y_test = preprocessing()
        self.assertEqual((len(train), len(test)), (614, 154))
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertTrue(train.index.equals(y_train.index))
        self.assertTrue(test.index.equals(y_test.index))
        self.assertEqual(test.index[0], 668)

    def test_shapes_never_overlap(self):
        held_out = []
        for fit, test in geometry_splits(self.data):
            train_shapes = self.data.iloc[fit][GEOMETRY].drop_duplicates()
            test_shapes = self.data.iloc[test][GEOMETRY].drop_duplicates()
            self.assertEqual((len(train_shapes), len(test_shapes), len(test)), (11, 1, 64))
            self.assertTrue(train_shapes.merge(test_shapes).empty)
            held_out.extend(test)
        self.assertEqual(sorted(held_out), list(range(768)))

    def test_metrics_by_target(self):
        actual = pd.DataFrame([[1, 2], [3, 6]], columns=TARGETS)
        predicted = np.array([[1, 2], [3, 4]])
        result = evaluate_model(actual, predicted)
        self.assertEqual(result.MAE.tolist(), [0, 1])
        self.assertAlmostEqual(result.RMSE.iloc[1], np.sqrt(2))
        self.assertAlmostEqual(result.R2.iloc[1], 0.5)

    def test_small_search(self):
        subset = self.data.head(60)
        table, best = tune_forest(subset[FEATURES], subset[TARGETS], 42, [2, 4], [2, None])
        self.assertEqual(len(table), 4)
        self.assertTrue(table.mean_rmse.is_monotonic_increasing)
        self.assertEqual(best["n_estimators"], table.iloc[0].n_estimators)
        np.testing.assert_allclose(table.mean_rmse, (table.rmse_heating + table.rmse_cooling) / 2)


class ResultTests(unittest.TestCase):
    def test_reported_results(self):
        scores = pd.read_csv(RESULTS_DIR / "comparison.csv")
        predictions = pd.read_csv(RESULTS_DIR / "comparison_predictions.csv")
        self.assertEqual(len(scores), 20)
        self.assertEqual(len(predictions), 5 * 154)
        _, X_test, _, y_test = preprocessing()
        for name, rows in predictions.groupby("model"):
            self.assertEqual(rows.sample_index.tolist(), X_test.index.tolist())
            for target in TARGETS:
                estimated = rows[f"{target}_predicted"].to_numpy()
                rmse = np.sqrt(np.mean((estimated - y_test[target].to_numpy()) ** 2))
                selected = scores.query("model == @name and split == 'test' and target == @target")
                self.assertAlmostEqual(rmse, selected.RMSE.item(), places=6)

    def test_saved_forest(self):
        path = RESULTS_DIR / "random_forest_tuned.pkl"
        if not path.exists():
            self.skipTest("Chạy run.py để kiểm tra cả mô hình đã lưu.")
        ranking = pd.read_csv(RESULTS_DIR / "tuning.csv")
        self.assertEqual(len(ranking), 120)
        model = joblib.load(path)
        self.assertEqual(model.n_estimators, ranking.iloc[0].n_estimators)
        depth = ranking.iloc[0].max_depth
        self.assertEqual(model.max_depth, None if depth == "unlimited" else int(depth))
        predictions = pd.read_csv(RESULTS_DIR / "comparison_predictions.csv")
        for name in ["base", "tuned", "separate"]:
            output = predict_file(EXAMPLE, name)
            rows = predictions[predictions.model == f"rf_{name}"].head(3)
            for target in TARGETS:
                expected = rows[f"{target}_predicted"]
                np.testing.assert_allclose(output[f"{target}_du_doan"], expected)
