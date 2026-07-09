"""
Customer Support Text Classifier — Gradio frontend for Hugging Face Spaces.

Serves a fine-tuned DistilBERT sequence-classification model behind a
polished Gradio Blocks UI with:
  - Real-time (as-you-type) single-message classification
  - Batch classification via CSV upload with downloadable results
  - Session classification history
  - Graceful degradation if the model fails to load (UI still renders)

Note on "streaming": this is a classifier, not a generative model, so there
is no token-by-token output to stream. What IS implemented is *live*
inference-as-you-type (debounced), which gives the same real-time feel a
user expects from "streaming" UX without misrepresenting what the model
does.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import gradio as gr
import pandas as pd
from loguru import logger

try:
    from transformers import pipeline, TextClassificationPipeline
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "transformers is required. Install with: pip install transformers torch"
    ) from exc


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MODEL_DIR = Path(__file__).parent / "model"
MAX_INPUT_CHARS = 2000
MIN_INPUT_CHARS = 2
MAX_BATCH_ROWS = 500

DEFAULT_CATEGORIES = [
    "billing",
    "technical_support",
    "product_inquiry",
    "complaint",
    "compliment",
]

CATEGORY_STYLE = {
    "billing": ("💳", "#f59e0b"),
    "technical_support": ("🔧", "#3b82f6"),
    "product_inquiry": ("❓", "#8b5cf6"),
    "complaint": ("⚠️", "#ef4444"),
    "compliment": ("⭐", "#22c55e"),
}

EXAMPLES = [
    "I was charged twice for my subscription this month, can someone fix this?",
    "The app crashes every single time I try to upload a file.",
    "Your support team resolved my issue in five minutes, thank you so much!",
    "What's the difference between the Pro and Enterprise plans?",
    "I've been waiting four days for a reply and I'm about to cancel.",
]


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

@dataclass
class ModelState:
    """Holds the loaded pipeline and metadata, with graceful-degradation support."""

    classifier: Optional[TextClassificationPipeline] = None
    categories: list[str] = field(default_factory=lambda: DEFAULT_CATEGORIES)
    model_path: Optional[str] = None
    load_error: Optional[str] = None
    loaded: bool = False


def load_model() -> ModelState:
    """Load the classifier pipeline and label mapping from disk.

    Looks for the model under ./model first (the convention for this Space),
    falling back to a Hub repo id if a MODEL_REPO_ID env var style path is
    provided. Failures are captured, not raised, so the UI can still render
    a clear error state instead of crashing the whole Space on startup.

    Returns:
        ModelState: populated state, with load_error set on failure.
    """
    candidate_paths = [str(MODEL_DIR), "."]

    for path in candidate_paths:
        if path != "." and not Path(path).exists():
            continue
        try:
            logger.info("Loading model from '{}'", path)
            classifier = pipeline(
                "text-classification",
                model=path,
                tokenizer=path,
                top_k=None,  # return scores for all classes, not just the top one
            )

            categories = DEFAULT_CATEGORIES
            label_file = Path(path) / "label_mapping.json"
            if label_file.exists():
                with open(label_file, "r") as f:
                    mapping_data = json.load(f)
                categories = mapping_data.get(
                    "categories", list(mapping_data.get("label_mapping", {}).keys())
                ) or DEFAULT_CATEGORIES

            logger.success("Model loaded from '{}' with categories: {}", path, categories)
            return ModelState(
                classifier=classifier,
                categories=categories,
                model_path=path,
                loaded=True,
            )
        except Exception as exc:  # noqa: BLE001 - intentionally broad at boundary
            logger.warning("Failed to load model from '{}': {}", path, exc)
            continue

    error_msg = (
        "No model found. Expected model files under ./model "
        "(config.json, model.safetensors, tokenizer files, label_mapping.json)."
    )
    logger.error(error_msg)
    return ModelState(load_error=error_msg)


STATE = load_model()


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #

def _validate_text(text: str) -> Optional[str]:
    """Return an error message if input is invalid, else None."""
    if text is None or not text.strip():
        return None  # empty is not an error, just nothing to show yet
    if len(text) > MAX_INPUT_CHARS:
        return f"Input too long ({len(text)} chars). Limit is {MAX_INPUT_CHARS}."
    return None


def _run_inference(text: str) -> list[dict]:
    """Run the classifier and normalize output to a list of {label, score} dicts."""
    raw = STATE.classifier(text)
    # top_k=None returns [[{label, score}, ...]] (nested) on some pipeline versions
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]
    return raw


def classify_live(text: str, history: list) -> tuple[dict, str, list]:
    """Classify a single message for the live/real-time tab.

    Args:
        text: user input to classify.
        history: accumulated session history (list of dict rows).

    Returns:
        (label_scores, status_html, updated_history)
    """
    if not STATE.loaded:
        return {}, _error_banner(STATE.load_error), history

    if text is None or not text.strip():
        return {}, "", history

    err = _validate_text(text)
    if err:
        return {}, _error_banner(err), history

    try:
        start = time.perf_counter()
        results = _run_inference(text.strip())
        latency_ms = (time.perf_counter() - start) * 1000

        scores = {r["label"]: float(r["score"]) for r in results}
        top_label = max(scores, key=scores.get)
        top_score = scores[top_label]
        emoji, _ = CATEGORY_STYLE.get(top_label, ("🏷️", "#666"))

        status = (
            f"<div class='status-ok'>{emoji} <b>{top_label.replace('_', ' ').title()}</b> "
            f"&middot; {top_score:.1%} confidence &middot; {latency_ms:.0f} ms</div>"
        )

        history = history + [{
            "text": text.strip()[:80] + ("…" if len(text.strip()) > 80 else ""),
            "predicted": top_label,
            "confidence": f"{top_score:.1%}",
        }]
        return scores, status, history

    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed")
        return {}, _error_banner(f"Classification failed: {exc}"), history


def _error_banner(message: str) -> str:
    return f"<div class='status-error'>⚠️ {message}</div>"


def clear_live() -> tuple[dict, str]:
    return {}, ""


def clear_history() -> tuple[list, pd.DataFrame]:
    return [], pd.DataFrame(columns=["text", "predicted", "confidence"])


# --------------------------------------------------------------------------- #
# Batch classification
# --------------------------------------------------------------------------- #

def classify_batch(file_obj) -> tuple[Optional[pd.DataFrame], str, Optional[str]]:
    """Classify every row of an uploaded CSV's text column.

    Expects a CSV with a 'text' column. Returns a results dataframe, a status
    message, and a path to a downloadable CSV of results.
    """
    if not STATE.loaded:
        return None, _error_banner(STATE.load_error), None

    if file_obj is None:
        return None, "", None

    try:
        df = pd.read_csv(file_obj.name)
    except Exception as exc:  # noqa: BLE001
        return None, _error_banner(f"Could not read CSV: {exc}"), None

    text_col = next((c for c in df.columns if c.strip().lower() == "text"), None)
    if text_col is None:
        return None, _error_banner("CSV must contain a 'text' column."), None

    if len(df) > MAX_BATCH_ROWS:
        return None, _error_banner(
            f"Too many rows ({len(df)}). Limit is {MAX_BATCH_ROWS} per batch."
        ), None

    predictions, confidences, errors = [], [], 0
    for raw_text in df[text_col].astype(str):
        text = raw_text.strip()
        if not text or len(text) > MAX_INPUT_CHARS:
            predictions.append("skipped")
            confidences.append(0.0)
            errors += 1
            continue
        try:
            results = _run_inference(text)
            scores = {r["label"]: float(r["score"]) for r in results}
            top_label = max(scores, key=scores.get)
            predictions.append(top_label)
            confidences.append(round(scores[top_label], 4))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Row inference failed: {}", exc)
            predictions.append("error")
            confidences.append(0.0)
            errors += 1

    df["predicted_category"] = predictions
    df["confidence"] = confidences

    out_path = "/tmp/batch_classification_results.csv"
    df.to_csv(out_path, index=False)

    status = (
        f"<div class='status-ok'>✅ Classified {len(df)} rows "
        f"({errors} skipped/error) &middot; download below</div>"
    )
    return df, status, out_path


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

CUSTOM_CSS = """
.gradio-container {
    max-width: 980px !important;
    margin: auto !important;
}
#title-block {
    text-align: center;
    padding: 8px 0 4px 0;
}
#title-block h1 {
    font-size: 1.9em;
    margin-bottom: 2px;
    background: linear-gradient(45deg, #6366f1, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
#title-block p {
    color: var(--body-text-color-subdued);
    margin-top: 0;
}
.status-ok {
    padding: 10px 14px;
    border-radius: 8px;
    background: rgba(34, 197, 94, 0.12);
    border-left: 3px solid #22c55e;
    font-size: 0.95em;
}
.status-error {
    padding: 10px 14px;
    border-radius: 8px;
    background: rgba(239, 68, 68, 0.12);
    border-left: 3px solid #ef4444;
    font-size: 0.95em;
}
.model-info {
    font-size: 0.85em;
    color: var(--body-text-color-subdued);
    text-align: center;
    padding-top: 6px;
}
"""

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
)


def build_app() -> gr.Blocks:
    with gr.Blocks(css=CUSTOM_CSS, theme=THEME, title="Support Ticket Classifier") as demo:
        history_state = gr.State([])

        with gr.Column(elem_id="title-block"):
            gr.Markdown("# 🤖 Customer Support Classifier")
            gr.Markdown(
                "Real-time message classification with a fine-tuned DistilBERT model. "
                "Type a message and see the prediction update live — no button needed."
            )

        if not STATE.loaded:
            gr.HTML(_error_banner(STATE.load_error or "Model failed to load."))

        with gr.Tabs():
            # ---------------------------------------------------------- #
            # Tab 1: Live classification
            # ---------------------------------------------------------- #
            with gr.Tab("Live Classify"):
                with gr.Row():
                    with gr.Column(scale=3):
                        text_input = gr.Textbox(
                            label="Customer message",
                            placeholder="Start typing a customer support message…",
                            lines=4,
                            max_lines=8,
                        )
                        with gr.Row():
                            clear_btn = gr.Button("Clear", size="sm")
                            gr.Examples(
                                examples=EXAMPLES,
                                inputs=text_input,
                                label="Try an example",
                            )
                        status_html = gr.HTML()

                    with gr.Column(scale=2):
                        label_output = gr.Label(
                            label="Predicted category",
                            num_top_classes=len(STATE.categories) or 5,
                        )

                gr.Markdown("### Session history")
                history_table = gr.Dataframe(
                    headers=["text", "predicted", "confidence"],
                    datatype=["str", "str", "str"],
                    row_count=(0, "dynamic"),
                    col_count=(3, "fixed"),
                    interactive=False,
                )
                clear_history_btn = gr.Button("Clear history", size="sm", variant="secondary")

                # Live, debounced classification as the user types.
                text_input.input(
                    fn=classify_live,
                    inputs=[text_input, history_state],
                    outputs=[label_output, status_html, history_state],
                    show_progress="hidden",
                ).then(
                    fn=lambda h: pd.DataFrame(h, columns=["text", "predicted", "confidence"]),
                    inputs=history_state,
                    outputs=history_table,
                )

                clear_btn.click(
                    fn=clear_live,
                    outputs=[label_output, status_html],
                )
                clear_history_btn.click(
                    fn=clear_history,
                    outputs=[history_state, history_table],
                )

            # ---------------------------------------------------------- #
            # Tab 2: Batch classification
            # ---------------------------------------------------------- #
            with gr.Tab("Batch Classify (CSV)"):
                gr.Markdown(
                    f"Upload a CSV with a **`text`** column. Max {MAX_BATCH_ROWS} rows, "
                    f"{MAX_INPUT_CHARS} chars per row."
                )
                file_input = gr.File(label="Upload CSV", file_types=[".csv"])
                batch_status = gr.HTML()
                batch_output = gr.Dataframe(label="Results", interactive=False)
                download_output = gr.File(label="Download results CSV")

                file_input.change(
                    fn=classify_batch,
                    inputs=file_input,
                    outputs=[batch_output, batch_status, download_output],
                )

            # ---------------------------------------------------------- #
            # Tab 3: About / model info
            # ---------------------------------------------------------- #
            with gr.Tab("Model Info"):
                categories_md = "\n".join(
                    f"- {CATEGORY_STYLE.get(c, ('🏷️', ''))[0]} **{c.replace('_', ' ').title()}**"
                    for c in STATE.categories
                )
                gr.Markdown(
                    f"""
### Model
- **Architecture:** DistilBERT (`distilbert-base-uncased`) fine-tuned for sequence classification
- **Status:** {"✅ Loaded" if STATE.loaded else "❌ Not loaded"}
- **Path:** `{STATE.model_path or "n/a"}`

### Categories
{categories_md}

### Notes
This is a classifier, not a generative model — there is no token-by-token
output to stream. The "Live Classify" tab instead runs inference on every
keystroke (debounced client-side by Gradio) so predictions update in
real time as you type, which gives an equivalent streaming-like experience.

Batch results and single predictions are not stored server-side beyond the
current session; session history lives only in your browser tab's state.
                    """
                )

        gr.HTML(
            f"<div class='model-info'>Model: DistilBERT fine-tuned classifier &middot; "
            f"{'Loaded' if STATE.loaded else 'Not loaded'}</div>"
        )

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.queue(max_size=32).launch()