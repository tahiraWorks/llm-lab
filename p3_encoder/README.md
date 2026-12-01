# DistilBERT Emotion Classifier & Attention Inspector (`p3_encoder`)

A Streamlit application for classifying emotions in short student-counselling messages and visualizing multi-head self-attention weights across Transformer layers using a fine-tuned `distilbert-base-uncased` model.

## Hugging Face Hub Model
- **Hub Link:** [https://huggingface.co/TahiraAbbas/distilbert-emotion](https://huggingface.co/TahiraAbbas/distilbert-emotion)

## Features
- **Tab 1 (Classifier):** Predicts one of six emotions (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`), shows the confidence score, and plots a probability bar chart across all classes.
- **Tab 2 (Attention):** Provides a layer slider (`0–5`) and renders a grid of attention heatmaps for all 12 heads in the selected layer with tokens on both axes.

## Setup & Local Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
