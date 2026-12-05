"""Streamlit UI for Multilingual & Code-Mixed Customer Support Intelligence."""

from __future__ import annotations

import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable config directory before importing pyplot.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nlp_support_mpl"))

# Import torch-backed pipeline before pandas/matplotlib/streamlit to avoid Windows c10.dll conflicts.
from pipeline import SupportIntelligencePipeline, format_ticket_json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
ASSETS_DIR = PROJECT_DIR / "assets"
DATA_DIR = PROJECT_DIR / "data"

PRESET_TICKETS = {
    "Hinglish — Order Tracking (😡)": "Mera order ORD-9981 abhi tak deliver nhi hua! 😡",
    "Hinglish — Billing + Entities": "Bhai Rahul ke card se double charge hua hai SHP-4410 ke liye Mumbai se",
    "Hinglish — Tech Support": "App bar bar crash ho rha h checkout page pe pls fix ASAP",
    "English — Delivery + Punctuation": "Courier guy never showed up for PKG-33018, Deepak waiting at Chandigarh!",
    "Spanish — Refund & Return": "Quiero devolver mi producto SHP-7712 y recibir reembolso",
    "French — Billing Dispute": "Mon paiement a ete debite deux fois pour INV-1042",
    "Gibberish — Bouncer Test": "asdfghjkl zxcvbnm qwert",
}

ENTITY_BADGE_STYLES = {
    "ORDER_ID": ("#0369a1", "#e0f2fe", "OrderID"),
    "LOC": ("#15803d", "#dcfce7", "Location"),
    "PER": ("#7e22ce", "#f3e8ff", "Person"),
}


st.set_page_config(
    page_title="Multilingual Support Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading NLP models and artifacts...")
def get_pipeline() -> SupportIntelligencePipeline:
    art_dir = Path(os.environ.get("NLP_ARTIFACT_DIR") or (PROJECT_DIR / "artifacts"))
    hf_intent = os.environ.get("HF_INTENT_REPO")
    hf_ner = os.environ.get("HF_NER_REPO")
    if (PROJECT_DIR / ".streamlit" / "secrets.toml").is_file() or (
        Path.home() / ".streamlit" / "secrets.toml"
    ).is_file():
        hf_intent = hf_intent or st.secrets.get("HF_INTENT_REPO")
        hf_ner = hf_ner or st.secrets.get("HF_NER_REPO")
    return SupportIntelligencePipeline(
        artifact_dir=art_dir,
        hf_intent_repo=hf_intent,
        hf_ner_repo=hf_ner,
    )


@st.cache_data
def load_benchmark_artifacts() -> dict[str, Any]:
    metrics_path = OUTPUT_DIR / "model_comparison_metrics.csv"
    sig_path = OUTPUT_DIR / "statistical_significance.json"
    gold_path = DATA_DIR / "gold_test.csv"

    metrics_df = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    sig_data = json.loads(sig_path.read_text(encoding="utf-8")) if sig_path.exists() else {}

    gold_audit: dict[str, Any] = {}
    if gold_path.exists():
        gold_df = pd.read_csv(gold_path)
        leaks = int(gold_df["text"].astype(str).str.contains(r"__(?:OID|LOC|PER)__", regex=True).sum())
        gold_audit = {
            "rows": int(len(gold_df)),
            "unique_texts": int(gold_df["text"].nunique()),
            "duplicates": int(gold_df["text"].duplicated().sum()),
            "placeholder_leaks": leaks,
        }

    return {
        "metrics_df": metrics_df,
        "sig_data": sig_data,
        "gold_audit": gold_audit,
    }


def render_bio_highlight_html(bio_pairs: list[tuple[str, str]]) -> str:
    """Render inline HTML token ribbon highlighting extracted BIO entities."""
    spans: list[str] = []
    for word, tag in bio_pairs:
        safe_word = html.escape(word)
        if tag == "O":
            spans.append(
                f"<span style='display:inline-block;padding:2px 5px;margin:2px;border-radius:4px;"
                f"border:1px solid rgba(128,128,128,0.25);'>{safe_word}</span>"
            )
            continue
        ent_type = tag.split("-", 1)[-1]
        fg, bg, short_lbl = ENTITY_BADGE_STYLES.get(ent_type, ("#1f2937", "#e5e7eb", ent_type))
        spans.append(
            f"<span style='display:inline-block;padding:2px 7px;margin:2px;border-radius:6px;"
            f"background:{bg};color:{fg};font-weight:600;border:1px solid {fg};'>"
            f"{safe_word} <sub style='font-size:0.7em;opacity:0.85;'>{html.escape(short_lbl)}</sub></span>"
        )
    return "<div style='line-height:2.1;'>" + " ".join(spans) + "</div>"


def plot_intent_probabilities(prob_map: dict[str, float]) -> plt.Figure:
    """Create horizontal probability bar chart sorted by likelihood."""
    items = sorted(prob_map.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    colors = ["#0284c7" if v == max(vals) else "#94a3b8" for v in vals]
    bars = ax.barh(labels, vals, color=colors)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Confidence Probability")
    ax.set_title("Intent Classification Distribution")
    for bar, val in zip(bars, vals):
        ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2%}", va="center", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_lime_chart(lime_result: dict[str, Any]) -> plt.Figure:
    """Plot positive/negative LIME feature weights."""
    contribs = list(reversed(lime_result["contributions"]))
    feats = [c["feature"] for c in contribs]
    weights = [c["weight"] for c in contribs]
    colors = ["#16a34a" if w >= 0 else "#dc2626" for w in weights]

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(feats, weights, color=colors)
    ax.axvline(0.0, color="#475569", linewidth=0.9)
    ax.set_xlabel("Contribution Weight")
    ax.set_title(
        f"{lime_result['method']} Attributions -> {lime_result['predicted_intent']}"
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_attention_heatmap(attn_data: dict[str, Any], layer_label: str, exclude_special: bool) -> plt.Figure:
    """Plot self-attention matrix across tokens."""
    tokens = attn_data["tokens"]
    mat = attn_data["matrix"]
    fig_w = max(6.2, min(11.0, len(tokens) * 0.48))
    fig_h = max(4.8, min(9.0, len(tokens) * 0.40))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        mat,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="YlGnBu",
        ax=ax,
        cbar_kws={"label": "Attention Weight"},
    )
    mode_note = "Content Tokens (CLS Sink Masked)" if exclude_special else "Raw Tokens (Including <s>)"
    ax.set_title(f"XLM-RoBERTa {layer_label} Mean Attention — {mode_note}")
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    return fig


def _apply_preset_callback() -> None:
    selected = st.session_state.get("preset_choice")
    if selected in PRESET_TICKETS:
        st.session_state["ticket_input"] = PRESET_TICKETS[selected]


def main() -> None:
    st.title("🛰️ Multilingual & Code-Mixed Customer Support Intelligence")
    st.caption(
        "6-Stage Local Inference & Explainability Dashboard: BPE Normalization -> Char N-Gram Bouncer -> "
        "XLM-RoBERTa NER & Intent Routing -> LIME & Self-Attention Inspection."
    )

    pipeline = get_pipeline()
    bench = load_benchmark_artifacts()

    if not pipeline.has_transformer_intent or not pipeline.has_transformer_ner:
        st.info(
            "**Cloud Lite Mode Active** — Using `BPE` + `Char 3-Gram Bouncer` + "
            f"`{pipeline.active_intent_model}` + `{pipeline.active_ner_model}` (fine-tuned `model.safetensors` >100 MB are "
            "excluded from GitHub and run locally with the full Kaggle bundle, or via optional `HF_INTENT_REPO` / `HF_NER_REPO`)."
        )

    with st.sidebar:
        st.header("Ticket Controls")
        st.selectbox(
            "Load Sample Ticket",
            options=list(PRESET_TICKETS.keys()),
            index=0,
            key="preset_choice",
            on_change=_apply_preset_callback,
        )
        st.button(
            "Apply Preset to Input",
            on_click=_apply_preset_callback,
            width="stretch",
        )

        st.divider()
        st.subheader("Explainability & Comparison")
        run_comparisons = st.checkbox("Compare available Intent & NER models", value=True)
        run_lime = st.checkbox("Compute LIME Explanation", value=True)
        lime_samples = st.slider("LIME Perturbation Samples", min_value=40, max_value=200, value=80, step=20)
        exclude_special = st.checkbox("Mask <s> / </s> CLS Sink in Attention", value=True)
        layer_num = st.slider(
            "Transformer Attention Layer",
            min_value=1,
            max_value=12,
            value=12,
            disabled=not pipeline.has_transformer_intent,
        )

        st.divider()
        st.markdown("**Runtime Info**")
        st.write(f"Device: `{pipeline.device}`")
        st.write(f"Intent Engine: `{pipeline.active_intent_model}`")
        st.write(f"NER Engine: `{pipeline.active_ner_model}`")
        st.write(f"Bouncer Threshold: `{pipeline.bouncer.threshold:.2f}` PPL")

    if "ticket_input" not in st.session_state:
        st.session_state["ticket_input"] = PRESET_TICKETS["Hinglish — Order Tracking (😡)"]

    tab_triage, tab_xai, tab_eval = st.tabs([
        "1. Live Ticket Triage",
        "2. Explainability & Model Comparison",
        "3. Stage 6 Benchmarks & Saved Plots",
    ])

    with tab_triage:
        raw_text = st.text_area(
            "Customer Support Message (Hinglish, English, Spanish, French, or Gibberish Test)",
            key="ticket_input",
            height=100,
        )
        analyze_clicked = st.button("Analyze Ticket", type="primary")
        if analyze_clicked or raw_text.strip():
            result = pipeline.analyze(raw_text, include_details=True)
        else:
            result = pipeline.analyze("", include_details=True)

        if result["status"] != "VALID":
            st.error(
                f"**{result['status']}** — Perplexity `{result['perplexity']}` exceeds threshold "
                f"`{result.get('bouncer_threshold', pipeline.bouncer.threshold):.2f}`. "
                f"{result['reason']}"
            )
            st.subheader("Ticket JSON Output")
            st.json(format_ticket_json(result))
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Detected Language", result["language"])
            c2.metric("Predicted Intent", result["intent"], f"{result['confidence']:.2%} conf.")
            c3.metric("Department Route", result["route_to"])
            c4.metric(
                "Bouncer Perplexity",
                f"{result['perplexity']:.2f}",
                f"<= {result['bouncer_threshold']:.2f} ({result['latency_ms']} ms)",
            )

            col_left, col_right = st.columns([1.15, 1.0])
            with col_left:
                st.subheader("Stage 1: Normalized Text & Custom BPE Subwords")
                st.code(result["cleaned_text"], language="text")
                with st.expander(f"BPE Subword Tokens ({len(result['bpe_tokens'])} tokens)", expanded=False):
                    st.write(" ".join(f"`{tok}`" for tok in result["bpe_tokens"]))

                st.subheader(f"Stage 4: Extracted Entities ({pipeline.active_ner_model})")
                st.markdown(render_bio_highlight_html(result["ner_bio"]), unsafe_allow_html=True)
                if result["entities"]:
                    st.json(result["entities"])
                else:
                    st.info("No OrderID, Location, or Person entities detected in this message.")

            with col_right:
                st.subheader("Stage 5: Intent Confidence Breakdown")
                fig_prob = plot_intent_probabilities(result["probabilities"])
                st.pyplot(fig_prob, clear_figure=True)
                plt.close(fig_prob)

                st.subheader("Production JSON Ticket")
                ticket_payload = format_ticket_json(result)
                st.json(ticket_payload)
                st.download_button(
                    "Download Ticket JSON",
                    data=json.dumps(ticket_payload, indent=2, ensure_ascii=False),
                    file_name="ticket_prediction.json",
                    mime="application/json",
                )

    with tab_xai:
        if result["status"] != "VALID":
            st.warning("Ticket was rejected by Stage 2 Bouncer. Enter a valid message in Tab 1 to inspect LIME, Attention, and Model Comparisons.")
        else:
            xcol1, xcol2 = st.columns(2)
            with xcol1:
                st.subheader("LIME Word Contributions")
                if run_lime:
                    with st.spinner(f"Running LIME ({lime_samples} perturbations)..."):
                        lime_res = pipeline.explain_lime(raw_text, num_features=8, num_samples=lime_samples)
                    fig_lime = plot_lime_chart(lime_res)
                    st.pyplot(fig_lime, clear_figure=True)
                    plt.close(fig_lime)
                else:
                    st.info("Enable 'Compute LIME Explanation' in the sidebar to inspect word attributions.")

            with xcol2:
                st.subheader("XLM-RoBERTa Self-Attention Map")
                attn_data = pipeline.compute_attention_map(
                    raw_text,
                    layer_idx=layer_num - 1,
                    exclude_special=exclude_special,
                    normalize_rows=exclude_special,
                )
                if len(attn_data["tokens"]) > 0:
                    fig_attn = plot_attention_heatmap(attn_data, f"Layer {layer_num}", exclude_special)
                    st.pyplot(fig_attn, clear_figure=True)
                    plt.close(fig_attn)

                    with st.expander("<s> (CLS) Attention Profile Across Tokens", expanded=False):
                        cls_df = pd.DataFrame({
                            "Token": attn_data["tokens"],
                            "Normalized CLS Attention": attn_data["cls_saliency"],
                        }).sort_values("Normalized CLS Attention", ascending=False)
                        st.dataframe(cls_df, width="stretch", hide_index=True)
                else:
                    st.info(attn_data.get("unavailable_reason", "Attention map unavailable in Cloud Lite Mode."))
                    masked_img = ASSETS_DIR / "attention_heatmap_cls_masked.png"
                    if masked_img.exists():
                        st.image(
                            str(masked_img),
                            caption="Reference: XLM-RoBERTa Layer 12 Attention (CLS Sink Masked)",
                            width="stretch",
                        )

            st.divider()
            st.subheader("Live Model Comparison on Current Ticket")
            if run_comparisons:
                with st.spinner("Running available intent & NER models..."):
                    cmp_data = pipeline.compare_models(raw_text, include_mbert=True)
                cmp_df = pd.DataFrame([
                    {
                        "Model": row["model"],
                        "Predicted Intent": row["intent"],
                        "Confidence": f"{row['confidence']:.2%}",
                        "Department Route": row["route_to"],
                    }
                    for row in cmp_data["intent_comparisons"]
                ])
                st.dataframe(cmp_df, width="stretch", hide_index=True)

                ner_items = list(cmp_data["ner_comparison"].items())
                ner_cols = st.columns(len(ner_items))
                for col, (ner_name, ner_payload) in zip(ner_cols, ner_items):
                    with col:
                        st.markdown(f"**{ner_name}**")
                        st.json(ner_payload["entities"])
            else:
                st.info("Enable 'Compare available Intent & NER models' in the sidebar to view live baselines.")

    with tab_eval:
        st.subheader("Stage 6: Held-Out Gold Test Evaluation")
        if not bench["metrics_df"].empty:
            st.dataframe(bench["metrics_df"], width="stretch", hide_index=True)

        sig = bench["sig_data"]
        if sig:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("XLM-R vs TF-IDF ΔF1", f"+{sig['observed_f1_delta']:.4f}", f"p = {sig['p_value']}")
            m2.metric("95% Bootstrap CI", f"[{sig['ci_95'][0]:.4f}, {sig['ci_95'][1]:.4f}]", f"N = {sig['n_bootstrap']:,}")
            m3.metric("NER F1 (XLM-R vs HMM)", f"{sig['ner_xlmr_f1']:.4f}", f"HMM: {sig['ner_hmm_f1']:.4f}")
            m4.metric("Bouncer Accuracy", f"{sig['bouncer_accuracy']:.2%}", f"Thresh: {sig['bouncer_threshold']} PPL")

        audit = bench["gold_audit"]
        if audit:
            st.info(
                f"**Gold Test Set Audit (`data/gold_test.csv`)**: {audit['rows']} rows | "
                f"{audit['unique_texts']} unique texts ({audit['duplicates']} template duplicates) | "
                f"{audit['placeholder_leaks']} rows contain literal `__OID__`/`__LOC__` markers from the notebook export."
            )

        st.subheader("Saved Training & Evaluation Plots (`outputs/`)")
        plot_specs = [
            ("model_comparison.png", "Stage 6: Model Comparison"),
            ("confusion_matrices.png", "Stage 6: Normalized Confusion Matrices"),
            ("bouncer_perplexity.png", "Stage 2: Bouncer Perplexity Separation"),
            ("fasttext_neighborhoods.png", "Stage 3: FastText Semantic Neighborhoods"),
            ("lime_explanation.png", "Stage 5: Notebook LIME Explanation"),
            ("attention_heatmap.png", "Stage 5: Notebook Attention Heatmap (raw <s> CLS sink)"),
        ]
        masked_path = ASSETS_DIR / "attention_heatmap_cls_masked.png"
        if masked_path.exists():
            plot_specs.append(("__ASSET_MASKED__", "Stage 5: CLS-Sink Masked Attention Heatmap"))
        for idx in range(0, len(plot_specs), 2):
            pcol1, pcol2 = st.columns(2)
            for col, (fname, caption) in zip((pcol1, pcol2), plot_specs[idx : idx + 2]):
                fpath = masked_path if fname == "__ASSET_MASKED__" else OUTPUT_DIR / fname
                if fpath.exists():
                    col.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
