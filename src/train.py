"""Fine-tune GPT-2 for automatic student answer feedback generation.

Fixes the original notebook's training formulation by:
1. Including the target `FEEDBACK` text in training sequences.
2. Masking prompt tokens and padding tokens (`label = -100`) so cross-entropy loss
   is computed strictly on the feedback tokens.
3. Tracking both training and validation loss across epochs.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from src.data_utils import DEFAULT_DATA_PATH, format_prompt, load_dataset, split_dataset


class FeedbackDataset(Dataset):
    """Tokenized causal-LM dataset with prompt and padding loss masking."""

    def __init__(
        self,
        prompts: List[str],
        responses: List[str],
        feedbacks: List[str],
        tokenizer: GPT2Tokenizer,
        max_length: int = 384,
    ) -> None:
        self.samples: List[Dict[str, torch.Tensor]] = []
        eos_id = tokenizer.eos_token_id

        for question, response, feedback in zip(prompts, responses, feedbacks):
            prefix = format_prompt(question, response) + " "
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            feedback_ids = tokenizer.encode(feedback.strip(), add_special_tokens=False) + [eos_id]

            input_ids = (prefix_ids + feedback_ids)[:max_length]
            prompt_len = min(len(prefix_ids), len(input_ids))

            labels = [-100] * prompt_len + input_ids[prompt_len:]
            attention_mask = [1] * len(input_ids)

            pad_len = max_length - len(input_ids)
            if pad_len > 0:
                input_ids = input_ids + [eos_id] * pad_len
                attention_mask = attention_mask + [0] * pad_len
                labels = labels + [-100] * pad_len

            self.samples.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


@torch.no_grad()
def evaluate_loss(model: GPT2LMHeadModel, dataloader: DataLoader, device: torch.device) -> float:
    """Compute average validation loss over a DataLoader."""
    model.eval()
    total_loss = 0.0
    for batch in dataloader:
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )
        total_loss += outputs.loss.item()
    return total_loss / max(len(dataloader), 1)


def save_loss_curve(train_losses: List[float], val_losses: List[float], out_path: Path) -> None:
    """Plot and save per-epoch training vs validation loss."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, val_losses, marker="s", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("GPT-2 Feedback Generator Training Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 for student answer feedback.")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("models/gpt2-feedback"))
    parser.add_argument("--model-name", type=str, default="gpt2")
    parser.add_argument("--sample-frac", type=float, default=0.8)
    parser.add_argument("--max-question-id", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    df = load_dataset(
        data_path=args.data_path,
        sample_frac=args.sample_frac,
        max_question_id=args.max_question_id,
        random_state=args.seed,
    )
    train_df, val_df, test_df = split_dataset(df, val_size=0.1, test_size=0.1, random_state=args.seed)
    print(f"Loaded {len(df)} rows -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    tokenizer = GPT2Tokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(args.model_name)

    train_ds = FeedbackDataset(
        train_df["PROMPT"].tolist(),
        train_df["RESPONSE"].tolist(),
        train_df["FEEDBACK"].tolist(),
        tokenizer,
        max_length=args.max_length,
    )
    val_ds = FeedbackDataset(
        val_df["PROMPT"].tolist(),
        val_df["RESPONSE"].tolist(),
        val_df["FEEDBACK"].tolist(),
        tokenizer,
        max_length=args.max_length,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {args.model_name} on {device} for {args.epochs} epochs...")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_losses, val_losses = [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()

        avg_train = running_loss / max(len(train_loader), 1)
        avg_val = evaluate_loss(model, val_loader, device)
        train_losses.append(avg_train)
        val_losses.append(avg_val)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    save_loss_curve(train_losses, val_losses, args.output_dir / "training_loss.png")
    print(f"Saved fine-tuned model and training curve to {args.output_dir}")


if __name__ == "__main__":
    main()
