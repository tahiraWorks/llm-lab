# Semantic Similarity & Search App (`p2_embeddings`)

A Streamlit application demonstrating semantic textual similarity and top-3 dense retrieval using a fine-tuned `all-MiniLM-L6-v2` embedding model trained on `sentence-transformers/stsb`.

## Hugging Face Hub Model
- **Hub Link:** [https://huggingface.co/TahiraAbbas/minilm-stsb](https://huggingface.co/TahiraAbbas/minilm-stsb)

## Features
- **Tab 1 (Similarity):** Computes cosine similarity between two input sentences.
- **Tab 2 (Search):** Encodes a custom list of sentences and retrieves the top 3 closest semantic matches for a user query.

## Setup & Local Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
