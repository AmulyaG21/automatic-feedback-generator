# Automatic Feedback Generator for Student Answers

An NLP and Generative AI system that evaluates open-ended student answers in **Operating Systems** and generates constructive, personalized feedback using a fine-tuned **GPT-2** causal language model alongside a **TF-IDF cosine-similarity retrieval baseline** and an interactive **Gradio** web interface.

---

## Project Highlights

- **Dataset (`OS-CUM.xlsx`):** 94,240 student question–response–feedback records across 187 unique Operating Systems prompts, annotated with rubric marks (`0`–`5`) and reference feedback.
- **Refactored GPT-2 Training Pipeline (`src/train.py`):**
  - Formats examples as `Question: ... \nResponse: ... \nFeedback: ...`.
  - Applies **loss masking (`label = -100`)** on both prompt tokens and padding tokens so cross-entropy loss is optimized strictly on generating the feedback tokens.
  - Performs stratified train / validation / test splits (`src/data_utils.py`) and logs per-epoch training & validation loss curves.
- **Held-Out Evaluation (`src/evaluate.py`):** Extracts generated text after `Feedback:` and scores against held-out ground-truth `FEEDBACK` using **BLEU** and **ROUGE-1 / ROUGE-2 / ROUGE-L** F1 metrics.
- **CPU-Friendly Retrieval Baseline & Demo (`src/baseline_retriever.py`, `app.py`):** Provides instant TF-IDF reference feedback retrieval and weighted mark estimation locally, while automatically switching to the fine-tuned GPT-2 checkpoint when available.

---

## Repository Structure

```text
.
├── app.py                               # Gradio interactive web demo
├── src/
│   ├── __init__.py
│   ├── data_utils.py                    # Dataset loading, cleaning, prompt formatting, stratified splits
│   ├── train.py                         # GPT-2 fine-tuning with prompt/padding loss masking
│   ├── evaluate.py                      # Held-out BLEU & ROUGE evaluation against ground-truth feedback
│   └── baseline_retriever.py            # TF-IDF cosine-similarity retrieval & mark estimation baseline
├── tests/
│   └── test_pipeline.py                 # Unit tests for data utilities, retriever, and demo prediction
├── notebooks/
│   └── train_on_colab.ipynb             # Ready-to-run Google Colab GPU training & evaluation notebook
├── assets/
│   ├── training_loss.png                # Training & validation loss curve
│   └── eval_metrics.png                 # Held-out BLEU & ROUGE bar chart
├── OS-CUM.xlsx                          # Operating Systems Q&A + feedback dataset (94,240 rows)
├── requirements.txt
└── .gitignore
```

---

## Setup & Installation

```bash
git clone https://github.com/AmulyaG21/automatic-feedback-generator.git
cd automatic-feedback-generator
python -m venv .venv
```

Activate your environment and install dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Launch the Interactive Demo (Works Immediately on CPU)

```bash
python app.py
```

Open the local URL printed by Gradio (typically `http://127.0.0.1:7860`).
- **TF-IDF Retrieval Baseline** works immediately using `OS-CUM.xlsx`.
- **Fine-Tuned GPT-2** activates automatically once `models/gpt2-feedback/` is trained.

### 2. Fine-Tune GPT-2

```bash
python -m src.train --data-path OS-CUM.xlsx --output-dir models/gpt2-feedback --sample-frac 0.8 --epochs 5 --batch-size 4
```

This saves the fine-tuned model weights, tokenizer, and `training_loss.png` inside `models/gpt2-feedback/`.

### 3. Evaluate on the Held-Out Test Split

```bash
python -m src.evaluate --data-path OS-CUM.xlsx --model-dir models/gpt2-feedback --max-samples 200
```

Outputs `eval_metrics.json` and `eval_metrics.png` with BLEU and ROUGE-1/2/L F1 scores.

### 4. Run Tests

```bash
python -m unittest discover -s tests -v
```

---

## Experimental Results (Colab T4 GPU)

Trained `gpt2` on a 50% stratified sample (`47,121` rows → `37,696` train / `4,712` val / `4,713` test) for 3 epochs (`batch_size=8`, `lr=5e-5`, `max_length=384`) using `notebooks/train_on_colab.ipynb`:

### Training & Validation Loss

| Epoch | Train Loss | Validation Loss |
| :---: | :---: | :---: |
| 1 | 1.5193 | 1.2237 |
| 2 | 1.1466 | 1.0726 |
| 3 | 0.9820 | 0.9916 |

![Training and Validation Loss](assets/training_loss.png)

### Held-Out Test Evaluation (`n = 200`, scored against ground-truth `FEEDBACK`)

| Metric | Score |
| :--- | :---: |
| **ROUGE-1 F1** | **0.4364** |
| **ROUGE-2 F1** | **0.2170** |
| **ROUGE-L F1** | **0.3386** |
| **BLEU** | **0.1388** |

![Held-Out Test Metrics](assets/eval_metrics.png)

---

## Engineering Design Highlights

1. **Reproducible Local & Colab Pipelines:** Clean CLI scripts (`src/train.py`, `src/evaluate.py`) and a ready-to-run Colab GPU notebook (`notebooks/train_on_colab.ipynb`).
2. **Prompt-Masked Causal LM Loss:** Sets `label = -100` on prompt and padding tokens so GPT-2 optimizes strictly on generating instructor-style feedback.
3. **Rigorous Held-Out Evaluation:** Extracts text after `Feedback:` and scores against a stratified held-out `FEEDBACK` test split using BLEU and ROUGE-1/2/L F1.
4. **Dual Inference Modes:** Includes a fast CPU-ready TF-IDF cosine-similarity baseline alongside fine-tuned GPT-2 inside an interactive Gradio UI (`app.py`).

---

## Background & Credits

Based on an academic Operating Systems feedback-generation study (*Automatic Feedback Generator for Student Answers*, Batch 91), refactored into a modular, tested software pipeline and interactive web application.
