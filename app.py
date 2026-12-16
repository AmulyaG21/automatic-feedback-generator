"""Interactive Gradio web app for Automatic Feedback Generator for Student Answers."""

from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

from src.baseline_retriever import TfidfFeedbackRetriever
from src.data_utils import DEFAULT_DATA_PATH, format_prompt

MODEL_DIR = Path(__file__).resolve().parent / "models" / "gpt2-feedback"

_RETRIEVER: Optional[TfidfFeedbackRetriever] = None
_GPT2_BUNDLE = None


def get_retriever() -> TfidfFeedbackRetriever:
    """Lazy-load and cache the TF-IDF retrieval baseline."""
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = TfidfFeedbackRetriever(DEFAULT_DATA_PATH)
    return _RETRIEVER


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
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if "Feedback:" in decoded:
        return decoded.split("Feedback:", maxsplit=1)[1].strip()
    return decoded.strip()


def predict_feedback(question: str, student_response: str, mode: str) -> Tuple[str, str]:
    """Generate or retrieve feedback and return diagnostic details."""
    if not question.strip() or not student_response.strip():
        return "Please enter both an Operating Systems question and a student answer.", ""

    retriever = get_retriever()
    retrieval = retriever.retrieve(question, student_response)

    if mode == "Fine-Tuned GPT-2":
        gpt2_feedback = generate_with_gpt2(question, student_response)
        if gpt2_feedback:
            details = (
                f"### Scoring & Reference Details\n\n"
                f"**Mode:** Fine-Tuned GPT-2 (`{MODEL_DIR.name}`)\n\n"
                f"**Estimated Marks (via dataset reference):** {retrieval.estimated_marks} / 5"
            )
            return f"### Generated Feedback\n\n{gpt2_feedback}", details

        fallback_note = (
            "> **Note:** Fine-tuned GPT-2 checkpoint (`models/gpt2-feedback`) or `torch`/`transformers` "
            "is not available locally. Showing TF-IDF baseline retrieval instead. "
            "Run `python -m src.train` in a PyTorch environment to enable GPT-2 generation.\n\n"
        )
        details = (
            f"### Scoring & Reference Details\n\n"
            f"**Mode:** TF-IDF Retrieval Baseline (fallback)\n\n"
            f"**Cosine Similarity:** {retrieval.similarity} | **Estimated Marks:** {retrieval.estimated_marks} / 5\n\n"
            f"**Closest Reference Answer:** {retrieval.matched_response}"
        )
        return f"### Generated Feedback\n\n{fallback_note}{retrieval.feedback}", details

    details = (
        f"### Scoring & Reference Details\n\n"
        f"**Mode:** TF-IDF Retrieval Baseline\n\n"
        f"**Cosine Similarity:** {retrieval.similarity} | **Estimated Marks:** {retrieval.estimated_marks} / 5\n\n"
        f"**Closest Reference Answer:** {retrieval.matched_response}"
    )
    return f"### Generated Feedback\n\n{retrieval.feedback}", details


def build_demo() -> gr.Blocks:
    """Construct the Gradio interface."""
    retriever = get_retriever()
    questions = retriever.get_questions()
    examples = [[q, r, "TF-IDF Retrieval Baseline"] for q, r in retriever.get_examples(n=4)]
    gpt2_ready = load_gpt2_bundle() is not None
    default_mode = "Fine-Tuned GPT-2" if gpt2_ready else "TF-IDF Retrieval Baseline"

    with gr.Blocks(title="Automatic Feedback Generator for Student Answers") as demo:
        gr.Markdown(
            "# Automatic Feedback Generator for Student Answers\n"
            "Evaluate Operating Systems student answers and generate constructive feedback using "
            "a fine-tuned **GPT-2** model or the **TF-IDF Retrieval Baseline**."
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
                mode_radio = gr.Radio(
                    choices=["Fine-Tuned GPT-2", "TF-IDF Retrieval Baseline"],
                    value=default_mode,
                    label="Inference Engine",
                )
                submit_btn = gr.Button("Generate Feedback", variant="primary")

            with gr.Column(scale=1):
                feedback_out = gr.Markdown(label="Generated Feedback")
                details_out = gr.Markdown(label="Scoring & Reference Details")

        question_dropdown.change(fn=lambda q: q, inputs=question_dropdown, outputs=question_box)
        submit_btn.click(
            fn=predict_feedback,
            inputs=[question_box, response_box, mode_radio],
            outputs=[feedback_out, details_out],
        )

        gr.Examples(
            examples=examples,
            inputs=[question_box, response_box, mode_radio],
            label="Sample Operating Systems Answers from OS-CUM.xlsx",
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
