"""Gradio app for the Hate Speech Detector. Run train.py first."""
from pathlib import Path

import joblib
import gradio as gr

from preprocess import clean

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"
bundle = joblib.load(MODEL_PATH)
vec, model = bundle["vectorizer"], bundle["model"]

CONFIDENCE_CUTOFF = 0.55   # below this, ask a human to review


def classify(text):
    if not text or not clean(text):
        return {}, "Please type a sentence."
    probs = model.predict_proba(vec.transform([clean(text)]))[0]
    scores = {label: float(p) for label, p in zip(model.classes_, probs)}
    top = max(scores, key=scores.get)

    if scores[top] < CONFIDENCE_CUTOFF:
        verdict = "Not sure - send this to a human moderator for review."
    elif top == "hateful":
        verdict = "Flagged: possible hate speech. A moderator should review this."
    elif top == "offensive":
        verdict = "Warning: this may be hurtful or insulting."
    else:
        verdict = "No issue found."
    return scores, verdict


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Type a message"),
    outputs=[gr.Label(label="Prediction (confidence)"),
             gr.Textbox(label="Suggested action")],
    title="Hate Speech Detector",
    description="Classifies text as hateful, offensive or neutral. "
                "This is a student prototype: it flags text for HUMAN review "
                "and can make mistakes.",
    examples=[["Great presentation today, well done."],
              ["You are such an idiot."]],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
