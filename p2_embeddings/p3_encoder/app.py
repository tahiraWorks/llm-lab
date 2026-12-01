import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(
    page_title="Emotion Classifier & Attention Inspector", layout="wide"
)

MODEL_ID = "TahiraAbbas/distilbert-emotion"


@st.cache_resource
def load_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # Load with output_attentions=True and eager attention so full attention matrices are returned
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        output_attentions=True,
        attn_implementation="eager",
    )
    model.eval()
    return tokenizer, model


st.title("Student Counselling Emotion Classifier & Attention Inspector")
st.markdown(
    f"Inspect emotion predictions and multi-head self-attention weights from **`{MODEL_ID}`**."
)

tokenizer, model = load_model_and_tokenizer()

default_msg = (
    "I have three finals tomorrow and I feel completely overwhelmed and anxious "
    "about failing my semester."
)

user_text = st.text_area(
    "Enter a student message to analyze:",
    value=default_msg,
    height=100,
)

if user_text.strip():
    inputs = tokenizer(
        user_text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).tolist()
    id2label = model.config.id2label
    labels = [id2label[i] for i in range(len(probs))]

    pred_idx = int(torch.argmax(outputs.logits, dim=-1).item())
    pred_label = id2label[pred_idx]
    pred_conf = probs[pred_idx]

    tab1, tab2 = st.tabs(["Tab 1: Classifier", "Tab 2: Attention"])

    # --- TAB 1: Emotion Classifier & Class Probabilities ---
    with tab1:
        st.subheader("Prediction Summary")
        m1, m2 = st.columns(2)
        m1.metric("Predicted Emotion", pred_label.upper())
        m2.metric("Confidence Score", f"{pred_conf:.2%}")

        df_probs = pd.DataFrame({
            "Emotion": labels,
            "Probability": probs,
        }).sort_values(by="Probability", ascending=False)

        fig = px.bar(
            df_probs,
            x="Emotion",
            y="Probability",
            text=df_probs["Probability"].apply(lambda p: f"{p:.1%}"),
            color="Emotion",
            title="Predicted Probability Distribution Across All 6 Emotion Classes",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            yaxis_range=[0, 1.15],
            yaxis_title="Probability",
            xaxis_title="Emotion Class",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- TAB 2: Layer Slider & Multi-Head Attention Heatmaps ---
    with tab2:
        st.subheader("Multi-Head Self-Attention Heatmaps")
        attentions = outputs.attentions  # Tuple of (1, num_heads, seq_len, seq_len)
        num_layers = len(attentions)
        num_heads = attentions[0].shape[1]

        layer_idx = st.slider(
            "Select Transformer Layer (0 = bottom layer, 5 = top layer):",
            min_value=0,
            max_value=num_layers - 1,
            value=num_layers - 1,
        )

        raw_tokens = tokenizer.convert_ids_to_tokens(
            inputs["input_ids"].squeeze(0).tolist()
        )
        # Disambiguate duplicate tokens (e.g., repeated words) so Plotly axes don't merge identical labels
        unique_tokens = [f"{tok} ({i})" for i, tok in enumerate(raw_tokens)]

        layer_attn = attentions[layer_idx].squeeze(0).numpy()  # (num_heads, seq_len, seq_len)

        st.markdown(
            f"Showing all **{num_heads} attention heads** for **Layer {layer_idx}** "
            f"(Rows = Query tokens, Columns = Key tokens):"
        )

        # Render heads in a 3-column grid (4 rows x 3 cols = 12 heads for DistilBERT)
        cols_per_row = 3
        for row_start in range(0, num_heads, cols_per_row):
            cols = st.columns(cols_per_row)
            for col_offset in range(cols_per_row):
                head_idx = row_start + col_offset
                if head_idx < num_heads:
                    with cols[col_offset]:
                        head_matrix = layer_attn[head_idx]
                        fig_hm = px.imshow(
                            head_matrix,
                            x=unique_tokens,
                            y=unique_tokens,
                            color_continuous_scale="Viridis",
                            zmin=0.0,
                            zmax=1.0,
                            aspect="equal",
                            title=f"Layer {layer_idx} — Head {head_idx}",
                        )
                        fig_hm.update_layout(
                            height=360,
                            margin=dict(l=10, r=10, t=40, b=10),
                            xaxis_title="Key Token",
                            yaxis_title="Query Token",
                            coloraxis_showscale=False,
                        )
                        fig_hm.update_xaxes(tickangle=45)
                        st.plotly_chart(fig_hm, use_container_width=True)
else:
    st.warning("Please enter a message above to inspect predictions and attention.")
