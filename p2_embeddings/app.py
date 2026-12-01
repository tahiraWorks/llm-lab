import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Semantic Similarity & Search", layout="wide")

MODEL_ID = "TahiraAbbas/minilm-stsb"


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(MODEL_ID)


st.title("Support Article Semantic Similarity & Search")
st.markdown(
    f"Powered by fine-tuned embedding model **`{MODEL_ID}`** loaded from Hugging Face Hub."
)

model = load_embedding_model()

tab1, tab2 = st.tabs(["Tab 1: Similarity", "Tab 2: Search"])

# --- TAB 1: Pairwise Cosine Similarity ---
with tab1:
    st.subheader("Pairwise Sentence Similarity")
    col1, col2 = st.columns(2)

    with col1:
        sent_a = st.text_area(
            "Sentence 1",
            value="How do I reset my account password?",
            height=120,
        )
    with col2:
        sent_b = st.text_area(
            "Sentence 2",
            value="I forgot my login credentials and need to recover access.",
            height=120,
        )

    if st.button("Compute Similarity", type="primary"):
        if sent_a.strip() and sent_b.strip():
            emb_a = model.encode(sent_a, convert_to_tensor=True)
            emb_b = model.encode(sent_b, convert_to_tensor=True)
            cos_score = util.cos_sim(emb_a, emb_b).item()

            st.metric("Cosine Similarity Score", f"{cos_score:.4f}")
            st.progress(max(0.0, min(1.0, (cos_score + 1) / 2)))
        else:
            st.warning("Please enter both sentences.")

# --- TAB 2: Semantic Search (Top 3 Matches) ---
with tab2:
    st.subheader("Knowledge Base Semantic Search")

    default_corpus = (
        "Reset your password from the login page by clicking Forgot Password.\n"
        "Enable two-factor authentication in Security Settings for extra protection.\n"
        "Invoices and billing receipts can be downloaded under Account > Billing.\n"
        "To cancel your subscription, navigate to Plan Management before renewal.\n"
        "API keys are generated in the Developer Portal under Credentials.\n"
        "Export your workspace data as CSV or JSON from the Data Settings tab.\n"
        "Invite team members by entering their email addresses in Team Permissions.\n"
        "Single Sign-On (SSO) with SAML 2.0 is available on Enterprise plans.\n"
        "Clear your browser cache and cookies if the dashboard fails to load.\n"
        "Contact live support 24/7 via the chat widget in the bottom corner."
    )

    corpus_text = st.text_area(
        "Knowledge Base Sentences (one sentence per line):",
        value=default_corpus,
        height=240,
    )

    query = st.text_input(
        "Enter your support search query:",
        value="Where can I find my payment receipts?",
    )

    if st.button("Search Top 3 Matches", type="primary"):
        sentences = [
            line.strip() for line in corpus_text.splitlines() if line.strip()
        ]
        if not sentences:
            st.warning("Please enter at least one sentence in the box above.")
        elif not query.strip():
            st.warning("Please enter a search query.")
        else:
            corpus_embeddings = model.encode(sentences, convert_to_tensor=True)
            query_embedding = model.encode(query, convert_to_tensor=True)

            top_k = min(3, len(sentences))
            hits = util.semantic_search(
                query_embedding, corpus_embeddings, top_k=top_k
            )[0]

            results = []
            for rank, hit in enumerate(hits, start=1):
                results.append({
                    "Rank": rank,
                    "Matched Sentence": sentences[hit["corpus_id"]],
                    "Cosine Similarity": round(hit["score"], 4),
                })

            st.markdown("### Top 3 Closest Matches")
            st.dataframe(
                pd.DataFrame(results), use_container_width=True, hide_index=True
            )
