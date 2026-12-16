"""Lightweight TF-IDF retrieval baseline for Operating Systems answer feedback.

Provides fast CPU-only reference feedback retrieval and mark estimation from
OS-CUM.xlsx, serving both as a baseline benchmark and an instant local fallback
when a fine-tuned GPT-2 checkpoint is not present.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_utils import DEFAULT_DATA_PATH, load_dataset


@dataclass
class RetrievalResult:
    """Matched feedback and similarity metadata from the reference dataset."""

    feedback: str
    estimated_marks: float
    similarity: float
    matched_question: str
    matched_response: str


class TfidfFeedbackRetriever:
    """Retrieves feedback by matching question + student response with TF-IDF."""

    def __init__(self, data_path: str | Path = DEFAULT_DATA_PATH) -> None:
        self.df: pd.DataFrame = load_dataset(data_path=data_path, sample_frac=1.0)
        combined_text = (self.df["PROMPT"] + " " + self.df["RESPONSE"]).tolist()
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(combined_text)

    def get_questions(self) -> List[str]:
        """Return sorted unique Operating Systems questions from the dataset."""
        return self.df["PROMPT"].drop_duplicates().tolist()

    def get_examples(self, n: int = 5) -> List[Tuple[str, str]]:
        """Return n diverse sample (question, student_response) pairs."""
        sampled = self.df.groupby("ID", group_keys=False).head(1).head(n)
        return list(zip(sampled["PROMPT"], sampled["RESPONSE"]))

    def retrieve(self, question: str, response: str, top_k: int = 3) -> RetrievalResult:
        """Find the closest matching response and return feedback + weighted mark estimate."""
        query = f"{question.strip()} {response.strip()}"
        query_vec = self.vectorizer.transform([query])

        # Restrict to exact question matches when available for higher precision.
        q_mask = (self.df["PROMPT"].str.lower() == question.strip().lower()).to_numpy()
        candidate_indices = np.where(q_mask)[0] if q_mask.any() else np.arange(len(self.df))

        sims = cosine_similarity(query_vec, self.matrix[candidate_indices]).ravel()
        top_local = np.argsort(sims)[::-1][:top_k]
        top_indices = candidate_indices[top_local]
        top_sims = sims[top_local]

        best_idx = int(top_indices[0])
        best_row = self.df.iloc[best_idx]

        weights = np.maximum(top_sims, 1e-6)
        est_marks = float(np.average(self.df.iloc[top_indices]["MARKS"].to_numpy(), weights=weights))

        return RetrievalResult(
            feedback=str(best_row["FEEDBACK"]),
            estimated_marks=round(est_marks, 2),
            similarity=round(float(top_sims[0]), 4),
            matched_question=str(best_row["PROMPT"]),
            matched_response=str(best_row["RESPONSE"]),
        )
