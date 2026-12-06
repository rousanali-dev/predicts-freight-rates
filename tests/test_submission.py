"""Contract checks for the generated validation submission."""

import unittest

import numpy as np
import pandas as pd
import score

from src.config import (
    DECEMBER_CHART_PATH,
    DECEMBER_INPUT_PATH,
    DECEMBER_PREDICTIONS_PATH,
    ID_COLUMN,
    SUBMISSION_PATH,
    VALIDATION_PATH,
    VALIDATION_TEMPLATE_PATH,
)


class SubmissionContractTests(unittest.TestCase):
    def test_validation_submission_matches_template(self) -> None:
        submission = pd.read_csv(SUBMISSION_PATH, dtype={ID_COLUMN: "string"})
        template = pd.read_csv(VALIDATION_TEMPLATE_PATH, dtype={ID_COLUMN: "string"})
        validation = pd.read_csv(VALIDATION_PATH, dtype={ID_COLUMN: "string"})

        self.assertEqual(list(submission.columns), [ID_COLUMN, "predicted_rate"])
        self.assertTrue(submission[ID_COLUMN].equals(template[ID_COLUMN]))
        self.assertSetEqual(set(submission[ID_COLUMN]), set(validation[ID_COLUMN]))
        predictions = pd.to_numeric(
            submission["predicted_rate"],
            errors="coerce",
        ).to_numpy(dtype=float)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(np.all(predictions > 0))

    def test_december_predictions_and_chart(self) -> None:
        source = pd.read_csv(DECEMBER_INPUT_PATH)
        predictions = pd.read_csv(DECEMBER_PREDICTIONS_PATH)

        self.assertTrue(source["predicted_rate"].isna().all())
        self.assertEqual(len(score.validate_december(predictions)), 31)
        self.assertTrue(DECEMBER_CHART_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
