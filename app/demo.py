"""Gradio demo: python app/demo.py  (run from the repo root)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gradio as gr
from src.predict import predict


def classify(text):
    """Return label probabilities for the Gradio Label component."""
    label, conf, probs = predict(text)
    return probs


demo = gr.Interface(fn=classify, inputs=gr.Textbox(lines=3, label="Egyptian Arabic comment"),
                    outputs=gr.Label(num_top_classes=5),
                    title="Egyptian Arabic Hate Speech Classifier",
                    description="Course project demo - not a moderation tool. May be wrong on sarcasm and dialect.")
if __name__ == "__main__":
    demo.launch()
