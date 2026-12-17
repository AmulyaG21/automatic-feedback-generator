"""Interactive Gradio web app for Automatic Feedback Generator for Student Answers."""

from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import pandas as pd

from src.data_utils import DEFAULT_DATA_PATH, format_prompt, load_dataset

MODEL_DIR = Path(__file__).resolve().parent / "models" / "gpt2-feedback"

_GPT2_BUNDLE = None


def load_question_catalog(
    data_path: str | Path = DEFAULT_DATA_PATH, n_examples: int = 4
) -> Tuple[List[str], List[List[str]]]:
    """Load unique Operating Systems questions and sample pairs from OS-CUM.xlsx."""
    df: pd.DataFrame = load_dataset(data_path=data_path, sample_frac=1.0)
    questions = df["PROMPT"].drop_duplicates().tolist()
    sampled = df.groupby("ID", group_keys=False).head(1).head(n_examples)
    examples = [[str(q), str(r)] for q, r in zip(sampled["PROMPT"], sampled["RESPONSE"])]
    return questions, examples


def load_gpt2_bundle():
    """Load the fine-tuned GPT-2 checkpoint if PyTorch/Transformers and weights exist."""
    global _GPT2_BUNDLE
    if _GPT2_BUNDLE is not None:
        return _GPT2_BUNDLE

    if not MODEL_DIR.exists():
        return None

    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
    except ImportError:
        return None

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    _GPT2_BUNDLE = (model, tokenizer, device)
    return _GPT2_BUNDLE


def generate_with_gpt2(question: str, response: str) -> Optional[str]:
    """Generate feedback using the fine-tuned GPT-2 checkpoint."""
    bundle = load_gpt2_bundle()
    if bundle is None:
        return None

    import torch

    model, tokenizer, device = bundle
    prompt = format_prompt(question, response)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if "Feedback:" in decoded:
        return decoded.split("Feedback:", maxsplit=1)[1].strip()
    return decoded.strip()


def predict_feedback(question: str, student_response: str) -> Tuple[str, str]:
    """Generate feedback with fine-tuned GPT-2 and return model status details."""
    if not question.strip() or not student_response.strip():
        return "Please enter both an Operating Systems question and a student answer.", ""

    gpt2_feedback = generate_with_gpt2(question, student_response)
    if gpt2_feedback:
        details = f"### Model Details\n\n**Model:** Fine-Tuned GPT-2 (`{MODEL_DIR.name}`)"
        return f"### Generated Feedback\n\n{gpt2_feedback}", details

    missing_msg = (
        "### Model Not Found\n\n"
        "Fine-tuned GPT-2 weights (`models/gpt2-feedback`) or `torch`/`transformers` were not found locally.\n\n"
        "Run `python -m src.train` (or `notebooks/train_on_colab.ipynb` on Colab GPU) and place the saved "
        "checkpoint in `models/gpt2-feedback/`."
    )
    return missing_msg, ""


def build_demo() -> gr.Blocks:
    """Construct the Gradio interface."""
    questions, examples = load_question_catalog()

    with gr.Blocks(title="Automatic Feedback Generator for Student Answers") as demo:
        gr.Markdown(
            "# Automatic Feedback Generator for Student Answers\n"
            "Evaluate Operating Systems student answers and generate constructive feedback using "
            "a fine-tuned **GPT-2** causal language model."
        )

        with gr.Row():
            with gr.Column(scale=1):
                question_dropdown = gr.Dropdown(
                    choices=questions,
                    value=questions[0] if questions else "",
                    label="Select Operating Systems Question (or edit below)",
                    allow_custom_value=True,
                )
                question_box = gr.Textbox(
                    value=questions[0] if questions else "",
                    label="Question Prompt",
                    lines=2,
                )
                response_box = gr.Textbox(
                    label="Student Answer",
                    placeholder="Enter the student's response here...",
                    lines=6,
                )
                submit_btn = gr.Button("Generate Feedback", variant="primary")

            with gr.Column(scale=1):
                feedback_out = gr.Markdown(label="Generated Feedback")
                details_out = gr.Markdown(label="Model Details")

        question_dropdown.change(fn=lambda q: q, inputs=question_dropdown, outputs=question_box)
        submit_btn.click(
            fn=predict_feedback,
            inputs=[question_box, response_box],
            outputs=[feedback_out, details_out],
        )

        gr.Examples(
            examples=examples,
            inputs=[question_box, response_box],
            label="Sample Operating Systems Answers from OS-CUM.xlsx",
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
