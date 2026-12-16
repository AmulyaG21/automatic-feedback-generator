"""Dataset loading, formatting, and train/val/test splitting utilities."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "OS-CUM.xlsx"
PROMPT_TEMPLATE = "Question: {prompt}\nResponse: {response}\nFeedback:"


def load_dataset(
    data_path: str | Path = DEFAULT_DATA_PATH,
    sample_frac: float = 1.0,
    max_question_id: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load the Operating Systems student answer dataset and clean missing rows.

    Args:
        data_path: Path to `.xlsx` or `.csv` dataset containing
            `ID`, `PROMPT`, `RESPONSE`, `MARKS`, and `FEEDBACK` columns.
        sample_frac: Fraction of rows to sample per question ID (0 < frac <= 1.0).
        max_question_id: Optional upper bound (inclusive) on question `ID`.
        random_state: Random seed for reproducible sampling.

    Returns:
        Cleaned DataFrame with `ID`, `PROMPT`, `RESPONSE`, `MARKS`, and `FEEDBACK`.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix}")

    required_cols = {"ID", "PROMPT", "RESPONSE", "MARKS", "FEEDBACK"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["PROMPT", "RESPONSE", "FEEDBACK"]).copy()
    for col in ("PROMPT", "RESPONSE", "FEEDBACK"):
        df[col] = df[col].astype(str).str.strip()
    df = df[(df["PROMPT"] != "") & (df["RESPONSE"] != "") & (df["FEEDBACK"] != "")]

    if max_question_id is not None:
        df = df[df["ID"] <= max_question_id]

    if not 0 < sample_frac <= 1.0:
        raise ValueError("sample_frac must be in (0, 1.0].")

    if sample_frac < 1.0:
        df = (
            df.groupby("ID", group_keys=False)
            .apply(lambda grp: grp.sample(frac=sample_frac, random_state=random_state))
        )

    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train, validation, and test DataFrames.

    Stratifies by question `ID` when every question has enough samples.
    """
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must be less than 1.0.")

    holdout_size = val_size + test_size
    stratify_col = df["ID"] if df["ID"].value_counts().min() >= 3 else None

    train_df, temp_df = train_test_split(
        df, test_size=holdout_size, random_state=random_state, stratify=stratify_col
    )

    if val_size == 0 or test_size == 0:
        empty = df.iloc[0:0].copy()
        return (
            train_df.reset_index(drop=True),
            temp_df.reset_index(drop=True) if val_size > 0 else empty,
            temp_df.reset_index(drop=True) if test_size > 0 else empty,
        )

    rel_test_size = test_size / holdout_size
    temp_strat = temp_df["ID"] if temp_df["ID"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(
        temp_df, test_size=rel_test_size, random_state=random_state, stratify=temp_strat
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def format_prompt(question: str, response: str) -> str:
    """Format the inference prompt prefix."""
    return PROMPT_TEMPLATE.format(prompt=question.strip(), response=response.strip())


def format_training_example(question: str, response: str, feedback: str, eos_token: str = "<|endoftext|>") -> str:
    """Format a full causal-LM training example including ground-truth feedback."""
    return f"{format_prompt(question, response)} {feedback.strip()}{eos_token}"
