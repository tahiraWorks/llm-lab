import pandas as pd
import plotly.express as px
import streamlit as st
from transformers import AutoTokenizer

st.set_page_config(page_title="LLM Tokenizer Evaluator", layout="wide")

# Update this with your actual Hugging Face repo ID (or local path "./tokenizer-agnews")
CUSTOM_TOKENIZER_ID = "your-username/tokenizer-agnews"


@st.cache_resource
def load_all_tokenizers():
    try:
        custom_tok = AutoTokenizer.from_pretrained(CUSTOM_TOKENIZER_ID)
    except Exception:
        # Fallback to local directory if not yet pushed to Hub
        custom_tok = AutoTokenizer.from_pretrained("./tokenizer-agnews")

    return {
        "Custom GPT-2 (8k)": custom_tok,
        "BERT-base (WordPiece)": AutoTokenizer.from_pretrained(
            "bert-base-uncased"
        ),
        "GPT-2 (Original BPE)": AutoTokenizer.from_pretrained("gpt2"),
        "XLNet-base (SentencePiece)": AutoTokenizer.from_pretrained(
            "xlnet-base-cased"
        ),
    }


st.title("News Headline Tokenizer Comparison")
st.markdown(
    "Compare subword segmentation, token IDs, and **fertility** (tokens per word) "
    "across a custom domain-trained BPE tokenizer and standard pretrained tokenizers."
)

tokenizers = load_all_tokenizers()

default_text = (
    "Wall St. Bears Claw Back Into the Black (Reuters) Reuters - "
    "Short-sellers, Wall Street's dwindling band of ultra-cynics, "
    "are seeing green again."
)

sentence = st.text_area(
    "Enter a news headline or sentence to tokenize:",
    value=default_text,
    height=100,
)

if sentence.strip():
    words = sentence.strip().split()
    word_count = len(words)

    st.subheader("1. Tokenization Breakdown")
    cols = st.columns(2)

    chart_data = [
        {
            "Tokenizer": "Word-Level Baseline",
            "Count": word_count,
            "Fertility": 1.00,
            "Type": "Baseline",
        }
    ]

    for idx, (name, tok) in enumerate(tokenizers.items()):
        encoded = tok(sentence, add_special_tokens=False)
        token_ids = encoded["input_ids"]
        tokens = tok.convert_ids_to_tokens(token_ids)
        token_count = len(token_ids)
        fertility = round(token_count / word_count, 3) if word_count > 0 else 0

        chart_data.append({
            "Tokenizer": name,
            "Count": token_count,
            "Fertility": fertility,
            "Type": "Subword Tokenizer",
        })

        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"### {name}")
                m1, m2 = st.columns(2)
                m1.metric("Token Count", token_count)
                m2.metric("Fertility (Tokens/Word)", f"{fertility:.2f}")

                st.markdown("**Tokens:**")
                st.code(str(tokens), language="python")

                st.markdown("**Token IDs:**")
                st.code(str(token_ids), language="python")

    st.divider()
    st.subheader("2. Token Count & Fertility Comparison")

    df_chart = pd.DataFrame(chart_data)
    df_chart["Bar Label"] = df_chart.apply(
        lambda r: f"{r['Count']} (Fertility: {r['Fertility']:.2f})", axis=1
    )

    fig = px.bar(
        df_chart,
        x="Tokenizer",
        y="Count",
        color="Type",
        text="Bar Label",
        title=f"Token Count vs. Word-Level Baseline ({word_count} words)",
        color_discrete_map={
            "Baseline": "#636EFA",
            "Subword Tokenizer": "#00CC96",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        yaxis_title="Count (Words / Tokens)",
        xaxis_title="",
        uniformtext_minsize=10,
        uniformtext_mode="show",
        yaxis_range=[0, max(df_chart["Count"]) * 1.2],
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Please enter a sentence above to analyze.")
