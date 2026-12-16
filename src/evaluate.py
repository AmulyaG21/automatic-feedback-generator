"""Evaluate a fine-tuned GPT-2 feedback model on the held-out test split."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer
from tqdm import tqdm
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from src.data_utils import DEFAULT_DATA_PATH, format_prompt, load_dataset, split_dataset


def extract_generated_feedback(decoded_text: str) -> str:
    """Extract only the generated feedback text after the `Feedback:` marker."""
    marker = "Feedback:"
    if marker in decoded_text:
        return decoded_text.split(marker, maxsplit=1)[1].strip()
    return decoded_text.strip()


@torch.no_grad()
def generate_feedback(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    question: str,
    response: str,
    device: torch.device,
    max_new_tokens: int = 120,
) -> str:
    """Generate constructive feedback for a single question-response pair."""
    prompt = format_prompt(question, response)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return extract_generated_feedback(decoded)


def compute_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute average BLEU and ROUGE-1/2/L F1 scores against ground-truth feedback."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    smooth = SmoothingFunction().method1

    bleu_scores, r1_scores, r2_scores, rl_scores = [], [], [], []
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth) if pred_tokens else 0.0
        rouge = scorer.score(ref, pred)

        bleu_scores.append(bleu)
        r1_scores.append(rouge["rouge1"].fmeasure)
        r2_scores.append(rouge["rouge2"].fmeasure)
        rl_scores.append(rouge["rougeL"].fmeasure)

    n = max(len(predictions), 1)
    return {
        "bleu": sum(bleu_scores) / n,
        "rouge1_f1": sum(r1_scores) / n,
        "rouge2_f1": sum(r2_scores) / n,
        "rougeL_f1": sum(rl_scores) / n,
        "num_samples": len(predictions),
    }


def save_metrics_chart(metrics: Dict[str, float], out_path: Path) -> None:
    """Save a bar chart summarizing test BLEU and ROUGE F1 scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["BLEU", "ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1"]
    values = [metrics["bleu"], metrics["rouge1_f1"], metrics["rouge2_f1"], metrics["rougeL_f1"]]

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(labels, values)
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title(f"Test Evaluation Metrics (n={metrics['num_samples']})")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned GPT-2 feedback model.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=Path("models/gpt2-feedback"))
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--sample-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.data_path, sample_frac=args.sample_frac, random_state=args.seed)
    _, _, test_df = split_dataset(df, val_size=0.1, test_size=0.1, random_state=args.seed)

    if args.max_samples and len(test_df) > args.max_samples:
        test_df = test_df.sample(n=args.max_samples, random_state=args.seed).reset_index(drop=True)

    tokenizer = GPT2Tokenizer.from_pretrained(args.model_dir)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(args.model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    predictions = [
        generate_feedback(model, tokenizer, row["PROMPT"], row["RESPONSE"], device)
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Evaluating")
    ]
    references = test_df["FEEDBACK"].tolist()

    metrics = compute_metrics(predictions, references)
    print(json.dumps(metrics, indent=2))

    metrics_path = args.model_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_metrics_chart(metrics, args.model_dir / "eval_metrics.png")
    print(f"Saved evaluation results to {args.model_dir}")


if __name__ == "__main__":
    main()
