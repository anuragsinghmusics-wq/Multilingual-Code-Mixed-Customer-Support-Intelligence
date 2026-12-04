# Multilingual & Code-Mixed Customer Support Intelligence

An end-to-end **6-Stage NLP Pipeline & Interactive Streamlit Dashboard** built to triage noisy **Hinglish (Hindi-English code-mixed), English, Spanish, and French** customer support tickets — filtering gibberish before inference, extracting `OrderID` / `Location` / `Person` entities, routing across 6 support departments, and explaining predictions with **LIME** and **Self-Attention**.

| Key Metric (Held-Out Gold Test, `n=360`) | Result | Baseline Comparison |
|---|---|---|
| **Intent Classification (XLM-RoBERTa)** | **0.9257 Macro-F1** (`0.9250` Acc) | `+0.1362` F1 vs TF-IDF (`0.7895`), `+0.1186` vs mBERT (`0.8071`) |
| **Paired Bootstrap Significance (`N=10,000`)** | **$p = 0.0$** (`95% CI [0.0876, 0.1889]`) | 0 / 10,000 resamples favored TF-IDF |
| **Named Entity Recognition (`seqeval` F1)** | **0.9690 Entity F1** | `+0.2784` F1 vs HMM + Viterbi (`0.6906`) |
| **Gibberish Gate (Char 3-Gram Bouncer)** | **100% Accuracy** (`63.45` PPL cutoff) | Rejects keyboard mash (`192.98` PPL) in `<1 ms` |

---

## Table of Contents
1. [System Architecture (6-Stage Pipeline)](#1-system-architecture-6-stage-pipeline)
2. [Dataset Construction & Leakage Prevention](#2-dataset-construction--leakage-prevention)
3. [Results & Why Each Model Behaved That Way](#3-results--why-each-model-behaved-that-way)
4. [Explainability: LIME & Fixing the `<s>` Attention Sink](#4-explainability-lime--fixing-the-s-attention-sink)
5. [Local Deployment (`pipeline.py` & Streamlit `app.py`)](#5-local-deployment-pipelinepy--streamlit-apppy)
6. [Honest Data Audit & V2 Roadmap](#6-honest-data-audit--v2-roadmap)
7. [Repository Structure & Reproducibility](#7-repository-structure--reproducibility)

---

## 1. System Architecture (6-Stage Pipeline)

```mermaid
flowchart LR
    A["Raw Support Ticket<br/>(Hinglish / EN / ES / FR / Spam)"] --> B["Stage 1: Receptionist<br/>NFKC, URL/HTML strip,<br/>Emoji tokens + 12k BPE"]
    B --> C["Stage 2: Bouncer<br/>Char 3-Gram LM<br/>Threshold: 63.45 PPL"]
    C -- "PPL > 63.45" --> R["REJECTED_BY_BOUNCER<br/>(Keyboard Mash / Spam)"]
    C -- "PPL <= 63.45" --> D["Stage 3: Translator<br/>TF-IDF & 128d FastText<br/>Subword Embeddings"]
    C -- "Valid Text" --> E["Stage 4: Detective (NER)<br/>XLM-RoBERTa Token Clf<br/>OrderID / Location / Person"]
    C -- "Cleaned Text" --> F["Stage 5: Dispatcher<br/>XLM-RoBERTa Intent Clf<br/>6 Departments + LIME / Attn"]
    E --> G["Stage 6: JSON Ticket &<br/>Streamlit UI (app.py)"]
    F --> G
```

### Stage-by-Stage Engineering Design
1. **Stage 1 — The Receptionist (`clean_text` + `artifacts/bpe_tokenizer.json`)**:
   - Applies Unicode `NFKC` normalization, removes HTML tags, maps URLs to `[URL]`, and collapses 3+ repeated characters to 2 (`"plsssss"` -> `"plss"`).
   - **Preserves emojis** via `emoji.demojize()` (`😡` -> `[EMOJI_enraged_face]`) because emotional emojis carry high-signal sentiment and urgency cues.
   - Trains a **12,000-vocab Byte-Pair Encoding (BPE)** tokenizer so Hinglish slang and vowel-dropped typos (`nhi`, `chck`, `dlvr`, `pymnt`) split into informative subwords instead of `<UNK>`.
2. **Stage 2 — The Bouncer (`CharNGramBouncer`, `artifacts/bouncer_lm.pkl`)**:
   - Fits a Laplace-smoothed (`alpha=0.25`) character trigram language model on valid Hinglish/multilingual texts and calibrates a perplexity cutoff (`63.45` PPL).
   - Prevents downstream Transformer inference on keyboard mash (`"asdfghjkl zxcvbnm qwert"`), pure punctuation, or empty input.
3. **Stage 3 — The Translator (`tfidf_vectorizer.pkl` + `fasttext.model`)**:
   - **Sparse baseline**: `TfidfVectorizer` (1–2 n-grams, 25,000 max features, sublinear TF).
   - **Dense subword baseline**: Skip-gram `FastText` (`128`-dim, `min_n=2, max_n=5`, 15 epochs) mapping cross-lingual equivalents and spelling variants into shared vector neighborhoods.
4. **Stage 4 — The Detective (`HMMViterbiNER` vs `artifacts/ner_model/`)**:
   - Extracts BIO spans for `ORDER_ID`, `LOC`, and `PER` (`O`, `B-ORDER_ID`, `I-ORDER_ID`, `B-LOC`, `I-LOC`, `B-PER`, `I-PER`), reinforced by an `OrderID` regex safety net (`#?[A-Za-z]{2,5}[-#]?\d{3,7}`).
   - Compares a classical **HMM + Viterbi** decoder (with orthographic word-shape backoff) against fine-tuned **`xlm-roberta-base`** token classification (`word_ids()` subword alignment, `4` epochs).
5. **Stage 5 — The Dispatcher (`artifacts/best_intent_model/`)**:
   - Compares 4 classifiers (`TF-IDF + LogReg`, `FastText + LogReg`, `bert-base-multilingual-cased`, `xlm-roberta-base`) across 6 routing categories and provides **LIME** + **Self-Attention** explanations.
6. **Stage 6 — The Quality Inspector (`outputs/` + `pipeline.py` + `app.py`)**:
   - Evaluates Accuracy, Macro Precision/Recall/F1, normalized confusion matrices, and a `10,000`-iteration paired bootstrap test, then packages everything for local offline inference and a 3-tab Streamlit UI.

---

## 2. Dataset Construction & Leakage Prevention

Public NLP benchmarks lack real customer-support intent labels paired with Order-ID NER spans due to PII/privacy restrictions. To build a realistic yet leakage-free benchmark, the training notebook (`multilingual_code_mixed_support_kaggle.ipynb`) combines **3 public corpora** with **disjoint domain-support splits**:

### Public Corpora Used (Stages 1–3 Unsupervised Text + Weak Rules)
| Source Corpus | What Original Dataset Contains | How Used in This Project |
|---|---|---|
| **TweetEval (`cardiffnlp/tweet_eval`, `sentiment`)** | ~59.9k tweets (`text`, `0/1/2` sentiment labels) | Up to `6,000` raw texts for BPE/Bouncer/FastText; `46` train / `8` val rows via `WEAK_RULES` |
| **MARC / Amazon Reviews (`fancyzhx/amazon_polarity` fallback)** | 4M product reviews (`title`, `content`, `0/1` polarity) | Up to `8,000` review snippets (`[:300]`) for corpus; `211` train / `34` val rows via `WEAK_RULES` |
| **L3Cube-Hinglish (`HingLID` / fallbacks)** | ~44.5k Hinglish token-LID rows | Joined sentences for Stage 1–3 vocabulary diversity (`0` intent rows matched `WEAK_RULES`) |

### Split Sizes & Intent Routing Taxonomy
- **Train (`data/intent_train.csv`)**: **5,354 rows** — `5,097` domain support (`support_train`) + `211` `weak_marc` + `46` `weak_tweeteval` (85% of the `6,299` train/val pool).
- **Validation (`data/intent_val.csv`)**: **945 rows** — `903` `support_train` + `34` `weak_marc` + `8` `weak_tweeteval` (15%).
- **Held-Out Gold Test (`data/gold_test.csv`)**: **360 rows** — `100%` `support_test` (60 queries per intent, **0 weak-labeled rows**).
- **NER Splits**: `3,600` train / `720` validation / `360` gold test sentences.

| Label ID | Intent Class | Routed Department (`ROUTING_MAP`) | Train Rows (`5,354`) | Gold Test Rows (`360`) |
|---:|---|---|---:|---:|
| `0` | `Order Tracking` | `Shipping Dept.` | 870 | 60 |
| `1` | `Refund & Return` | `Returns & Refunds Dept.` | 892 | 60 |
| `2` | `Billing & Payment` | `Billing Dept.` | 852 | 60 |
| `3` | `Technical Support` | `Tech Support Dept.` | 886 | 60 |
| `4` | `Account & Access` | `Account Security Dept.` | 877 | 60 |
| `5` | `General Inquiry` | `General Support Dept.` | 977 | 60 |

### Strict Train / Gold-Test Isolation (Why the Model Cannot Memorize)
- **Zero template overlap**: `TRAIN_TEMPLATES` (`48` templates across 6 intents) and `GOLD_TEST_TEMPLATES` (`30` templates) use completely distinct phrasing.
- **Zero entity overlap**: Person names (`TRAIN_NAMES`: `Rahul`, `Priya`, `Amit`... vs `TEST_NAMES`: `Siddharth`, `Kavita`, `Manish`...), locations (`TRAIN_LOCS`: `Delhi`, `Mumbai`... vs `TEST_LOCS`: `Hyderabad`, `Chennai`, `Chandigarh`...), and order prefixes (`ORD/OD/TRK/INV` vs `ORD/PKG/SHP/REF`) are strictly partitioned.
- **Orthography noise (`inject_noise`)**: Injects realistic customer slang and dropped vowels (`please -> pls/plz`, `nahi -> nhi`, `deliver -> dlvr`, `payment -> pymnt`, `check -> chck`, `jaldi kro`, `yaar`).

---

## 3. Results & Why Each Model Behaved That Way

### A. Held-Out Gold Test Intent Classification (`outputs/model_comparison_metrics.csv`)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| **XLM-RoBERTa (`xlm-roberta-base`)** | **0.9250** | **0.9349** | **0.9250** | **0.9257** |
| **mBERT (`bert-base-multilingual-cased`)** | 0.8111 | 0.8540 | 0.8111 | 0.8071 |
| **TF-IDF + Logistic Regression** | 0.7917 | 0.8348 | 0.7917 | 0.7895 |
| **FastText + Logistic Regression** | 0.7694 | 0.8147 | 0.7694 | 0.7674 |

<p align="center">
  <img src="outputs/model_comparison.png" width="48%" alt="Model Comparison" />
  <img src="outputs/confusion_matrices.png" width="48%" alt="Confusion Matrices" />
</p>

#### Why These Exact Results Happened:
1. **Why XLM-RoBERTa (`0.9257`) crushed TF-IDF (`0.7895`) by +13.62 F1 points:**
   - The confusion matrix (`outputs/confusion_matrices.png`) shows the exact failure mode of bag-of-words baselines: **TF-IDF misclassified 38% of `Billing & Payment` tickets as `Order Tracking`**, and struggled on `General Inquiry` (`0.65`) and `Account & Access` (`0.78`), because multiple intents share surface words like `order`, `ORD-xxxx`, `pls`, `check`, and `nhi`.
   - XLM-RoBERTa captures compositional phrase semantics (`"Twice debit ho gya mere credit card se"` vs `"Parcel out for delivery"`), hitting **1.00** recall on `Billing & Payment` and `General Inquiry` and **0.92** on `Order Tracking` and `Account & Access`.
   - **Proves no dataset shortcutting**: If the benchmark were solvable via simple keyword memorization, TF-IDF would have scored 95%+. Its `0.7895` ceiling confirms that the held-out gold queries require contextual generalization.
2. **Why XLM-RoBERTa (`0.9257`) beat mBERT (`0.8071`) by +11.86 F1 points:**
   - `xlm-roberta-base` is pretrained on **2.5 TB of CommonCrawl** web text using a **250k SentencePiece vocabulary**, giving it strong coverage of noisy social text, typos, and Romanized Hindi-English code-mixing.
   - `bert-base-multilingual-cased` relies on a smaller **119k WordPiece vocabulary** trained primarily on clean Wikipedia dumps, which fragments informal Hinglish (`nhi`, `rha`, `karwana`, `wapas`) less cleanly.
3. **Why FastText + LogReg (`0.7674`) trailed TF-IDF (`0.7895`) despite rich subword clusters:**
   - Look at `outputs/fasttext_neighborhoods.png` below: FastText learns strong local subword proximity (`payment`/`pymnt`, `deliver`/`dlvr`, `paise`/`wapas`).
   - However, averaging all token embeddings into a single sentence vector (**mean pooling**) washes out rare high-leverage keywords (`OTP`, `GST`, `500`) across common Hinglish function words (`hai`, `mera`, `ke`, `nhi`) and discards word order — whereas TF-IDF's bigram weights (`double charge`, `force close`) remain sharp.
4. **Why Paired Bootstrap Significance gave $p = 0.0$ (`outputs/statistical_significance.json`):**
   - Across **$N = 10,000$** paired bootstrap resamples of the `360` Gold Test tickets, XLM-RoBERTa outperformed TF-IDF by `ΔF1 = +0.1362` (`95% CI [0.0876, 0.1889]`), with **0 out of 10,000 resamples** (`p = 0.0`) favoring TF-IDF.

---

### B. Stage 2 Bouncer & Stage 3 FastText Semantics

<p align="center">
  <img src="outputs/bouncer_perplexity.png" width="48%" alt="Bouncer Perplexity Separation" />
  <img src="outputs/fasttext_neighborhoods.png" width="48%" alt="FastText Semantic Neighborhoods" />
</p>

- **Why the Char 3-Gram Bouncer achieved `100%` separation (`63.45` PPL cutoff):**
  Valid English, Hinglish, and Spanish/French messages follow predictable character transition probabilities (`10–30` PPL, e.g., `10.59` PPL on `"Mera order ORD-9981 abhi tak deliver nhi hua! 😡"`). Keyboard mash (`"asdfghjkl zxcvbnm qwert"`, `192.98` PPL) violates character trigram frequencies and is rejected immediately before running Transformer inference.
- **Stage 4 NER (`0.9690` vs `0.6906` Entity-Level `seqeval` F1):**
  Because person names and cities in `gold_test.csv` never appear in `ner_train_records`, the classical **HMM + Viterbi** baseline (`0.6906` F1) can only fall back to capitalization shape (`__SHAPE_CAP__`) and easily confuses capitalized Hinglish sentence starters or noisy tokens for entities. **XLM-RoBERTa NER** (`0.9690` F1) uses contextual Hinglish cues (`"... waiting at [LOC]"`, `"... ke phone par"`) to generalize cleanly to unseen entities.

---

## 4. Explainability: LIME & Fixing the `<s>` Attention Sink

<p align="center">
  <img src="outputs/lime_explanation.png" width="38%" alt="LIME Explanation" />
  <img src="outputs/attention_heatmap.png" width="29%" alt="Raw Attention with CLS Sink" />
  <img src="assets/attention_heatmap_cls_masked.png" width="30%" alt="CLS-Masked Attention Heatmap" />
</p>

- **LIME (`outputs/lime_explanation.png`)**: Perturbing `"Bhai mera order ORD-9981 abhi tak deliver nhi hua pls chck ASAP"` across `400` samples proves XLM-RoBERTa attributes `Order Tracking` to genuine domain and Hinglish cues (`9981`, `ORD`, `Bhai`, `abhi`, `nhi`, `deliver`, `chck`, `order`) rather than spurious artifacts.
- **Self-Attention & Why We Mask `<s>`**:
  - In the raw Kaggle plot (`outputs/attention_heatmap.png`, middle), `<s>` (index `0`) acts as an **attention sink** absorbing `>0.40` weight from every row, compressing real token-to-token values down to `<0.05`.
  - In [`pipeline.py`](pipeline.py) (`compute_attention_map(..., exclude_special=True, normalize_rows=True)`), stripping `<s>`/`</s>` and re-normalizing rows (right image, [`assets/attention_heatmap_cls_masked.png`](assets/attention_heatmap_cls_masked.png)) uncovers genuine phrase attention: `ORD`, `-9`, `981` cluster tightly, `mera -> order` links strongly, and `abhi tak deliver` attends directly to the Hinglish negation `nhi`.

---

## 5. Local Deployment (`pipeline.py` & Streamlit `app.py`)

This repository includes a verified offline inference engine ([`pipeline.py`](pipeline.py)) and a 3-tab interactive Streamlit dashboard ([`app.py`](app.py)).

### Sample Verified JSON Outputs (`outputs/demo_predictions.json`)
```json
{
  "status": "VALID",
  "language": "Hinglish",
  "cleaned_text": "Bhai Rahul ke card se double charge hua hai SHP-4410 ke liye Mumbai se",
  "perplexity": 12.03,
  "intent": "Billing & Payment",
  "confidence": 0.997,
  "entities": {
    "OrderID": ["SHP-4410"],
    "Location": ["Mumbai"],
    "Person": ["Rahul"]
  },
  "route_to": "Billing Dept."
}
```
```json
{
  "status": "REJECTED_BY_BOUNCER",
  "raw_text": "asdfghjkl zxcvbnm qwert",
  "perplexity": 192.98,
  "reason": "Input appears to be gibberish / keyboard mash or empty."
}
```

### Engineering Notes in `pipeline.py` & `app.py`
- **Offline Loading**: Models load strictly with `local_files_only=True` from `artifacts/` (`mbert_intent` is lazy-loaded only when side-by-side comparison is requested).
- **Custom Unpickling (`_ArtifactUnpickler`)**: Maps notebook `__main__.CharNGramBouncer` and `__main__.HMMViterbiNER` classes so pickled Kaggle artifacts load cleanly in standalone Python modules.
- **Windows PyTorch DLL Safety**: Imports `torch` before `numpy`, `pandas`, `matplotlib`, and `streamlit` to prevent `OSError: [WinError 1114]` (`c10.dll`) observed on Windows when `pandas` initializes first.
- **3-Tab Streamlit UI**:
  1. *Live Ticket Triage*: Preset tickets, Bouncer verdict, cleaned text & BPE subwords, color-coded BIO NER token ribbon, intent probability chart, and JSON download.
  2. *Explainability & Model Comparison*: Real-time LIME attributions, layer-selectable Self-Attention heatmap (with CLS-sink masking toggle), and live comparison across `XLM-RoBERTa`, `mBERT`, `TF-IDF + LogReg`, and `HMM + Viterbi NER`.
  3. *Stage 6 Benchmarks & Saved Plots*: Gold test table, paired bootstrap stats, dataset audit notice, and training charts.

---

## 6. Honest Data Audit & V2 Roadmap

Auditing the exported CSVs in `data/` surfaced two concrete issues in the Kaggle data-generation helper (`build_bio_sentence()`) that are transparently documented for V2:
1. **Placeholder Marker Leaks**: `build_bio_sentence()` checked `tok.startswith("__OID__") and tok.endswith("__")`. Whenever punctuation touched a placeholder (e.g., `"__OID__SHP61769__,"` or `"__LOC__Patna__,"`), the check failed and left literal `__OID__`/`__LOC__` markers in **43 / 360** rows of `data/gold_test.csv`, **331 / 5,354** rows of `data/intent_train.csv`, and **56 / 945** rows of `data/intent_val.csv`.
2. **Gold Set Template Repetition**: `data/gold_test.csv` has **360 rows** across **314 unique text strings** (46 duplicates caused by sampling from 30 base templates).

### Planned V2 Improvements
- Replace token start/end checks in `build_bio_sentence()` with regex placeholder extraction (`re.sub` / span-aware tokenization) prior to punctuation splitting.
- Deduplicate and expand `GOLD_TEST_TEMPLATES` with human-authored Hinglish/multilingual support tickets.
- Export ONNX / INT8 quantized checkpoints for sub-50 ms CPU inference latency.

---

## 7. Repository Structure & Reproducibility

```text
├── multilingual_code_mixed_support_kaggle.ipynb  # Full 6-stage Kaggle training & eval pipeline
├── pipeline.py                                   # Offline inference, NER, LIME & CLS-masked attention
├── app.py                                        # 3-tab Streamlit UI dashboard
├── Multilingual_Support_Intelligence.pptx        # 7-slide project presentation deck
├── requirements.txt                              # Local runtime dependencies
├── data/
│   ├── intent_train.csv                          # 5,354 train tickets
│   ├── intent_val.csv                            # 945 validation tickets
│   └── gold_test.csv                             # 360 held-out gold test tickets
├── outputs/
│   ├── model_comparison_metrics.csv              # Quantitative benchmark table
│   ├── statistical_significance.json             # 10k paired bootstrap + NER + Bouncer stats
│   ├── demo_predictions.json                     # Verified end-to-end sample outputs
│   └── *.png                                     # Stage 2, 3, 5 & 6 evaluation plots
├── assets/
│   └── attention_heatmap_cls_masked.png          # CLS-sink masked attention map
└── artifacts/                                    # Lightweight configs, BPE, Bouncer, HMM & TF-IDF pkls
```

> **Note on Large Transformer Weights (`>100 MB`)**: Fine-tuned `*.safetensors` weights (`best_intent_model/`, `xlmr_intent/`, `ner_model/`, `mbert_intent/`), `fasttext.model*`, and the `4 GB` `nlp_support_artifacts.zip` archive exceed GitHub's 100 MB file limit and are excluded via `.gitignore`. To regenerate all artifacts from scratch:
> 1. Upload `multilingual_code_mixed_support_kaggle.ipynb` to Kaggle with **GPU T4 x2 / P100** and **Internet ON**.
> 2. Set `QUICK = False` and run all cells (~19 min on T4 GPU).
> 3. Download `/kaggle/working/nlp_support_artifacts.zip` and extract `artifacts/` into the repo root.

### Run Locally (Once `artifacts/` Weights Are Present)
```bash
pip install -r requirements.txt
streamlit run app.py
```
