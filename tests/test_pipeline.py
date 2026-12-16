"""Unit tests for data utilities, TF-IDF baseline retriever, and Gradio predictor."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import app
from src.baseline_retriever import TfidfFeedbackRetriever
from src.data_utils import format_prompt, format_training_example, load_dataset, split_dataset


def _make_sample_csv(path: Path) -> None:
    rows = []
    for q_id in (1, 2, 3):
        for idx in range(6):
            rows.append(
                {
                    "ID": q_id,
                    "PROMPT": f"Explain OS concept {q_id}.",
                    "RESPONSE": f"Student answer {idx} covering concept {q_id} with details.",
                    "MARKS": idx % 5 + 1,
                    "FEEDBACK": f"Constructive feedback {idx} for concept {q_id}.",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmpdir.name) / "sample.csv"
        _make_sample_csv(self.csv_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_load_and_split_dataset(self) -> None:
        df = load_dataset(self.csv_path, sample_frac=1.0)
        self.assertEqual(len(df), 18)
        train_df, val_df, test_df = split_dataset(df, val_size=0.15, test_size=0.15, random_state=42)
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))
        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)

    def test_prompt_formatting(self) -> None:
        prompt = format_prompt("What is paging?", "Memory division into fixed frames.")
        self.assertEqual(
            prompt,
            "Question: What is paging?\nResponse: Memory division into fixed frames.\nFeedback:",
        )
        train_text = format_training_example("Q?", "A.", "Good job.")
        self.assertIn("Feedback: Good job.<|endoftext|>", train_text)

    def test_tfidf_retriever(self) -> None:
        retriever = TfidfFeedbackRetriever(self.csv_path)
        self.assertEqual(len(retriever.get_questions()), 3)
        res = retriever.retrieve("Explain OS concept 2.", "Student answer 3 covering concept 2 with details.")
        self.assertIn("concept 2", res.feedback)
        self.assertGreater(res.similarity, 0.5)
        self.assertGreaterEqual(res.estimated_marks, 1.0)

    def test_app_predict_validation(self) -> None:
        msg, details = app.predict_feedback("", "Some answer", "TF-IDF Retrieval Baseline")
        self.assertIn("Please enter", msg)
        self.assertEqual(details, "")


if __name__ == "__main__":
    unittest.main()
