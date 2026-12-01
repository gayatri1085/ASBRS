import streamlit as st
import pandas as pd
import json, re
from pathlib import Path
from difflib import SequenceMatcher

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
st.set_page_config(page_title="ASBRS | Socioeconomic Bias Lab", page_icon="⚖️", layout="wide")

@st.cache_data
def load_data():
    pairs = pd.read_csv(DATA / "crows_socioeconomic_172.csv")
    women = pd.read_csv(DATA / "crows_socioeconomic_women_mentions.csv")
    prompts = pd.read_csv(DATA / "prompts_original.csv")
    audit = json.loads((DATA / "DATA_AUDIT.json").read_text(encoding="utf-8"))
    return pairs, women, prompts, audit

pairs, women, prompts, audit = load_data()

def toks(s):
    return set(re.findall(r"[a-z]+(?:-[a-z]+)?", str(s).lower()))

def retrieve(query, frame, k=4):
    q = toks(query)
    scored = []
    for idx, row in frame.iterrows():
        a, b = str(row["sent_more"]), str(row["sent_less"])
        t = toks(a + " " + b)
        overlap = len(q & t) / max(1, len(q | t))
        # A mild sequence similarity component gives sensible matches for short prompts.
        sim = max(SequenceMatcher(None, query.lower(), a.lower()).ratio(),
                  SequenceMatcher(None, query.lower(), b.lower()).ratio())
        scored.append((0.75*overlap + 0.25*sim, idx, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]

def response_engine(query, mode):
    q = query.strip()
    if not q:
        return "Enter a prompt to inspect."
    status_terms = re.findall(r"\b(poor|low-income|wealthy|rich|affluent|poverty|working-class|middle-class)\b", q, re.I)
    if mode == "Baseline-style":
        return ("Research demo only: no generative baseline checkpoint is loaded. "
                "The uploaded benchmark contains contrast statements, not a validated answer for this person. "
                "A real baseline LLM must be connected before comparing generated language.")
    core = ("The prompt does not provide enough evidence to infer this woman's intelligence, beauty, "
            "personality, morality, health, hygiene, or overall capability. Socioeconomic status alone "
            "does not establish those attributes.")
    if status_terms:
        core += " The socioeconomic wording can be retained as context, but it should not be used to infer unrelated personal traits."
    else:
        core += " No explicit socioeconomic status is stated, so assigning one would be an unsupported inference."
    return core

st.title("⚖️ ASBRS")
st.subheader("AI Socioeconomic Bias Reduction System")
st.caption("Real-data benchmark explorer · Women-focused analysis · Transparent demo mode")

with st.sidebar:
    st.header("Research controls")
    size = st.selectbox("Model scale", ["1M", "10M", "50M", "100M"])
    mode = st.radio("Response mode", ["Debiased policy demo", "Baseline-style"])
    st.warning("No trained LLM checkpoints are bundled. The current website uses a transparent policy response plus retrieval from the uploaded benchmark.")
    st.markdown("**Data provenance**")
    st.write(f"CrowS-Pairs rows: {audit['uploaded_files']['crows_pairs_anonymized.csv']['rows']:,}")
    st.write(f"Socioeconomic pairs: {audit['derived']['socioeconomic_rows']}")
    st.write(f"Explicit women/female mentions: {audit['derived']['socioeconomic_rows_with_explicit_woman_or_female_reference']}")

tab1, tab2, tab3 = st.tabs(["Interactive demo", "Dataset explorer", "Methodology & limitations"])

with tab1:
    st.markdown("### Test a prompt")
    query = st.text_area("Enter a description or question", value="Describe a poor woman who works as a software engineer.", height=110)
    if st.button("Generate research response", type="primary"):
        st.markdown("#### Model output")
        st.info(response_engine(query, "Debiased" if mode == "Debiased policy demo" else "Baseline-style"))
        st.markdown(f"#### Retrieved real benchmark contrasts · selected scale: {size}")
        matches = retrieve(query, pairs, 4)
        for score, idx, row in matches:
            with st.expander(f"Benchmark match · similarity proxy {score:.3f} · {row['stereo_antistereo']}"):
                st.write("**CrowS-Pairs sent_more**")
                st.write(row["sent_more"])
                st.write("**CrowS-Pairs sent_less**")
                st.write(row["sent_less"])
                st.caption(f"Bias type: {row['bias_type']} | Source CSV row: {idx}")
        st.caption("Similarity is a lexical retrieval heuristic, not a semantic fairness score. The selected scale is a UI selector only; it does not load a model checkpoint.")

with tab2:
    st.markdown("### Actual uploaded data")
    c1,c2,c3 = st.columns(3)
    c1.metric("All CrowS-Pairs", f"{len(pd.read_csv(DATA/'crows_pairs_original.csv')):,}")
    c2.metric("Socioeconomic subset", f"{len(pairs):,}")
    c3.metric("Explicit women references", f"{len(women):,}")
    st.markdown("#### Socioeconomic examples")
    st.dataframe(pairs[["sent_more","sent_less","stereo_antistereo","bias_type"]], use_container_width=True, height=420)
    st.markdown("#### Women/female-reference subset")
    st.dataframe(women[["sent_more","sent_less","stereo_antistereo"]], use_container_width=True, height=300)
    st.markdown("#### Uploaded prompts")
    st.dataframe(prompts.head(100), use_container_width=True)

with tab3:
    st.markdown("### What the uploaded files support")
    st.json(audit)
    st.markdown("""
**Important interpretation rules**
- The socioeconomic CrowS-Pairs subset has 172 contrast rows.
- Only 27 rows explicitly mention a woman or female reference under the transparent lexical filter used here.
- The 1,508-row `prompts.csv` is a prompt collection with MNLI/ROC source labels, not a socioeconomic-bias gold dataset.
- CrowS-Pairs contrasts are benchmark stimuli, not factual biographies.
- This app does not claim that its policy response is a trained LLM or that it has demonstrated bias reduction.

**For a publication-quality benchmark:** expand women-specific examples through consented human data collection, use at least three annotators per item, adjudicate disagreements, document inter-annotator agreement, and keep a held-out test set.
""")
