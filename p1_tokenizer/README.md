# llm-lab
# AG News Domain Tokenizer & Streamlit Evaluator (`p1_tokenizer`)

This repository contains a Streamlit web application for evaluating a custom Byte-Level BPE tokenizer (`vocab_size=8000`) trained on the first 5,000 training articles of the `ag_news` dataset, compared against `bert-base-uncased`, `gpt2`, and `xlnet-base-cased`.

## Hugging Face Hub Model
The trained tokenizer and model card are hosted on the Hugging Face Hub:
- **Hub Link:** [https://huggingface.co/TahiraAbbas/tokenizer-agnews](https://huggingface.co/TahiraAbbas/tokenizer-agnews)

## Setup & Local Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
