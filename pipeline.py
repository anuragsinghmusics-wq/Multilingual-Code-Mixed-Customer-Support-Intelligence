"""Local inference, entity extraction, and explainability pipeline.

Loads the trained Kaggle artifacts from ``D:\\NLP Project\\artifacts`` and exposes
end-to-end multilingual & code-mixed customer support intelligence without
retraining or modifying any saved model weights.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import numpy as np
from tokenizers import Tokenizer
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

try:
    import emoji
except ImportError:  # pragma: no cover - optional fallback
    emoji = None

try:
    from lime.lime_text import LimeTextExplainer
except ImportError:  # pragma: no cover - optional fallback
    LimeTextExplainer = None

try:
    from sklearn.exceptions import InconsistentVersionWarning
except ImportError:  # pragma: no cover
    InconsistentVersionWarning = UserWarning


DEFAULT_PROJECT_DIR = Path(__file__).resolve().parent

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
MULTI_SPACE_RE = re.compile(r"\s+")
ORDER_ID_RE = re.compile(r"#?[A-Za-z]{2,5}[-#]?\d{3,7}")
TRAIL_PUNCT_RE = re.compile(r"^([^\s]+?)([.,!?:;\"')]+)$")
LEAD_PUNCT_RE = re.compile(r"^([\"'(]+)([^\s]+)$")

HINGLISH_MARKERS = {
    "mera", "mere", "meri", "abhi", "tak", "nhi", "nahi", "hua", "hui", "hai", "hain",
    "bhai", "yaar", "karo", "kro", "kya", "paise", "wapas", "kab", "jaldi", "baar",
    "rha", "raha", "gye", "gaya", "chahiye", "batao", "bata", "karna", "milega", "aaya",
    "pe", "me", "se", "ka", "ki", "ko", "aur", "par", "pls", "chck", "toota", "galat",
    "kitna", "pohcha", "din", "hua", "kat", "karwana", "lagte", "bhej", "diya", "kardiya",
}
SPANISH_FRENCH_MARKERS = {
    "cuando", "pedido", "quiero", "devolver", "cuenta", "mon", "paiement", "pour",
    "aplicacion", "reembolso", "hola", "por", "favor", "merci", "bonjour",
}

ENTITY_KEY_MAP = {
    "ORDER_ID": "OrderID",
    "LOC": "Location",
    "PER": "Person",
}


class CharNGramBouncer:
    """Character n-gram language model for gibberish / keyboard-mash rejection."""

    def __init__(self, n: int = 3, alpha: float = 0.25) -> None:
        self.n = n
        self.alpha = alpha
        self.ngram_counts: dict[str, Counter] = defaultdict(Counter)
        self.context_totals: Counter = Counter()
        self.vocab: set[str] = set()
        self.threshold: float = 50.0
        self.vocab_size: int = 1

    def _prepare(self, text: str) -> str:
        collapsed = re.sub(r"\s+", " ", text.lower().strip())
        return ("^" * (self.n - 1)) + collapsed + "$"

    def perplexity(self, text: str) -> float:
        """Compute character-level perplexity of a cleaned text string."""
        s = self._prepare(text)
        if len(s) <= self.n:
            return 9999.0
        vocab_sz = max(getattr(self, "vocab_size", len(self.vocab)), 1)
        log_prob_sum = 0.0
        count = 0
        for i in range(self.n - 1, len(s)):
            ctx = s[i - self.n + 1 : i]
            ch = s[i]
            ctx_counts = self.ngram_counts.get(ctx)
            hit = ctx_counts.get(ch, 0) if ctx_counts else 0
            num = hit + self.alpha
            den = self.context_totals.get(ctx, 0) + self.alpha * vocab_sz
            log_prob_sum += math.log(num / den)
            count += 1
        avg_neg_log = -log_prob_sum / max(count, 1)
        return float(math.exp(min(avg_neg_log, 20.0)))

    def is_valid(self, text: str) -> tuple[bool, float]:
        """Return ``(is_valid, perplexity)`` against the calibrated threshold."""
        cleaned = text.strip()
        if len(cleaned) < 3 or not re.search(r"[A-Za-z0-9\u0900-\u097F]", cleaned):
            return False, 9999.0
        ppl = self.perplexity(cleaned)
        return (ppl <= self.threshold), ppl


class HMMViterbiNER:
    """Classical HMM + Viterbi decoder baseline for BIO entity extraction."""

    def __init__(self, tags: list[str] | None = None, smooth: float = 0.1) -> None:
        self.tags = tags or []
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.smooth = smooth
        self.log_start = np.array([])
        self.log_trans = np.array([])
        self.tag_totals = np.array([])
        self.emit_c: dict[str, np.ndarray] = {}
        self.shape_c: dict[str, np.ndarray] = {}
        self.vocab_size = 1

    @staticmethod
    def _word_shape(tok: str) -> str:
        if re.match(r"^#?[A-Za-z]{2,4}[-#]?\d{3,6}$", tok):
            return "__SHAPE_ORD__"
        if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok):
            return "__SHAPE_ALNUM__"
        if tok.isdigit():
            return "__SHAPE_NUM__"
        if tok[:1].isupper() and tok[1:].islower():
            return "__SHAPE_CAP__"
        return "__SHAPE_OTHER__"

    def _log_emit(self, tok: str) -> np.ndarray:
        lw = tok.lower()
        if lw in self.emit_c:
            probs = self.emit_c[lw] / (self.tag_totals + self.smooth * self.vocab_size)
            return np.log(probs)
        shp = self._word_shape(tok)
        if shp in self.shape_c:
            probs = self.shape_c[shp] / (self.tag_totals + self.smooth * 5.0)
            return np.log(probs)
        return np.log(
            np.full(len(self.tags), self.smooth)
            / (self.tag_totals + self.smooth * self.vocab_size)
        )

    def predict_sentence(self, toks: list[str]) -> list[str]:
        """Decode the most likely BIO tag sequence for whitespace/punct tokens."""
        if not toks:
            return []
        t_len = len(toks)
        k_tags = len(self.tags)
        dp = np.zeros((t_len, k_tags))
        bp = np.zeros((t_len, k_tags), dtype=int)

        dp[0] = self.log_start + self._log_emit(toks[0])
        for t in range(1, t_len):
            emit = self._log_emit(toks[t])
            scores = dp[t - 1][:, None] + self.log_trans
            bp[t] = np.argmax(scores, axis=0)
            dp[t] = scores[bp[t], np.arange(k_tags)] + emit

        best_path = [int(np.argmax(dp[-1]))]
        for t in range(t_len - 1, 0, -1):
            best_path.append(int(bp[t, best_path[-1]]))
        best_path.reverse()
        return [self.tags[i] for i in best_path]


class _ArtifactUnpickler(pickle.Unpickler):
    """Unpickler resolving notebook ``__main__`` classes to module classes."""

    _CLASS_MAP = {
        ("__main__", "CharNGramBouncer"): CharNGramBouncer,
        ("__main__", "HMMViterbiNER"): HMMViterbiNER,
    }

    def find_class(self, module: str, name: str) -> Any:
        mapped = self._CLASS_MAP.get((module, name))
        if mapped is not None:
            return mapped
        return super().find_class(module, name)


def _load_pickle_artifact(path: Path) -> Any:
    """Load a pickle file while remapping ``__main__`` classes safely."""
    with open(path, "rb") as f:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            return _ArtifactUnpickler(f).load()


def clean_text(text: str, preserve_emojis: bool = True) -> str:
    """Apply Stage 1 normalization: NFKC, HTML/URL stripping, emoji tokens, repeat collapse."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub(" [URL] ", s)
    if preserve_emojis:
        if emoji is not None:
            s = emoji.demojize(s, delimiters=(" [EMOJI_", "] "))
    else:
        if emoji is not None:
            s = emoji.replace_emoji(s, replace=" ")
        else:
            s = "".join(ch if ord(ch) < 0x1F000 else " " for ch in s)
    s = REPEAT_CHAR_RE.sub(r"\1\1", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def detect_language(text: str) -> str:
    """Detect English, Hinglish, Hindi (Devanagari), or ES/FR multilingual queries."""
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi / Hinglish (Devanagari)"
    toks = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(toks & HINGLISH_MARKERS) >= 2:
        return "Hinglish"
    if len(toks & SPANISH_FRENCH_MARKERS) >= 2:
        return "Multilingual (ES/FR)"
    if len(toks & HINGLISH_MARKERS) == 1:
        return "Hinglish"
    return "English"


def _split_ner_words(raw_text: str) -> list[str]:
    """Split raw text into words while detaching edge punctuation for NER parity."""
    words: list[str] = []
    for raw_tok in raw_text.split():
        prefix_tokens: list[str] = []
        suffix_tokens: list[str] = []
        core = raw_tok
        lead_match = LEAD_PUNCT_RE.match(core)
        if lead_match and not core.startswith("#"):
            prefix_tokens.append(lead_match.group(1))
            core = lead_match.group(2)
        trail_match = TRAIL_PUNCT_RE.match(core)
        if trail_match:
            core = trail_match.group(1)
            suffix_tokens.append(trail_match.group(2))
        words.extend(prefix_tokens)
        if core:
            words.append(core)
        words.extend(suffix_tokens)
    return words


def _decode_bio_entities(words: list[str], word_tags: list[str], raw_text: str) -> dict[str, list[str]]:
    """Convert word-level BIO tags into structured entity lists plus regex OrderID fallback."""
    entities: dict[str, list[str]] = {"OrderID": [], "Location": [], "Person": []}
    curr_type: str | None = None
    curr_buf: list[str] = []

    def flush() -> None:
        nonlocal curr_type, curr_buf
        if curr_type and curr_buf:
            val = " ".join(curr_buf).strip(".,!?:;\"'")
            key = ENTITY_KEY_MAP.get(curr_type)
            if key and val and val not in entities[key]:
                entities[key].append(val)
        curr_type = None
        curr_buf = []

    for word, tag in zip(words, word_tags):
        if tag.startswith("B-"):
            flush()
            curr_type = tag[2:]
            curr_buf = [word]
        elif tag.startswith("I-") and curr_type == tag[2:]:
            curr_buf.append(word)
        else:
            flush()
    flush()

    for match in ORDER_ID_RE.findall(raw_text):
        if match not in entities["OrderID"]:
            entities["OrderID"].append(match)

    return {k: v for k, v in entities.items() if v}


def _has_model_checkpoint(model_dir: Path) -> bool:
    """Return True if a Hugging Face weights file exists in ``model_dir``."""
    if not model_dir.is_dir():
        return False
    weight_files = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    return any((model_dir / fname).is_file() for fname in weight_files)


def _has_tokenizer_files(model_dir: Path) -> bool:
    """Return True if tokenizer vocabulary/data files exist in ``model_dir``."""
    if not model_dir.is_dir():
        return False
    tok_files = ("tokenizer.json", "sentencepiece.bpe.model", "vocab.txt", "spiece.model")
    return any((model_dir / fname).is_file() for fname in tok_files)


class SupportIntelligencePipeline:
    """End-to-end multilingual & code-mixed customer support inference engine."""

    def __init__(
        self,
        artifact_dir: Path | str | None = None,
        device: str | torch.device | None = None,
        hf_intent_repo: str | None = None,
        hf_ner_repo: str | None = None,
    ) -> None:
        self.project_dir = DEFAULT_PROJECT_DIR
        self.artifact_dir = Path(artifact_dir) if artifact_dir else self.project_dir / "artifacts"
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        with open(self.artifact_dir / "label_map.json", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.intent_labels: list[str] = self.meta["intent_labels"]
        self.routing_map: dict[str, str] = self.meta["routing_map"]
        self.ner_tags: list[str] = self.meta["ner_tags"]
        self.best_classifier_name: str = self.meta.get("best_classifier", "XLM-RoBERTa")

        # Stage 1 & Stage 2 artifacts
        self.bpe_tokenizer = Tokenizer.from_file(str(self.artifact_dir / "bpe_tokenizer.json"))
        self.bouncer: CharNGramBouncer = _load_pickle_artifact(self.artifact_dir / "bouncer_lm.pkl")

        # Stage 3 & Stage 4 classical artifacts
        self.hmm_ner: HMMViterbiNER = _load_pickle_artifact(self.artifact_dir / "hmm_ner.pkl")
        self.tfidf_vectorizer = _load_pickle_artifact(self.artifact_dir / "tfidf_vectorizer.pkl")
        self.tfidf_clf = _load_pickle_artifact(self.artifact_dir / "tfidf_logreg.pkl")

        # Stage 4 Transformer NER (optional when weights are excluded from Git/Cloud)
        ner_path = self.artifact_dir / "ner_model"
        ner_hub = hf_ner_repo or os.environ.get("HF_NER_REPO")
        self.ner_tok: Any = None
        self.ner_mdl: Any = None
        if _has_model_checkpoint(ner_path) and _has_tokenizer_files(ner_path):
            self.ner_tok = AutoTokenizer.from_pretrained(str(ner_path), local_files_only=True)
            self.ner_mdl = AutoModelForTokenClassification.from_pretrained(
                str(ner_path), local_files_only=True
            ).to(self.device).eval()
        elif ner_hub:
            self.ner_tok = AutoTokenizer.from_pretrained(ner_hub)
            self.ner_mdl = AutoModelForTokenClassification.from_pretrained(ner_hub).to(self.device).eval()

        # Stage 5 Primary Intent Transformer (optional when weights are excluded from Git/Cloud)
        clf_path = self.artifact_dir / "best_intent_model"
        clf_hub = hf_intent_repo or os.environ.get("HF_INTENT_REPO")
        self.clf_tok: Any = None
        self.clf_mdl: Any = None
        if _has_model_checkpoint(clf_path) and _has_tokenizer_files(clf_path):
            self.clf_tok = AutoTokenizer.from_pretrained(str(clf_path), local_files_only=True)
            self.clf_mdl = self._load_seq_classifier(str(clf_path), eager_attention=True, local_only=True)
        elif clf_hub:
            self.clf_tok = AutoTokenizer.from_pretrained(clf_hub)
            self.clf_mdl = self._load_seq_classifier(clf_hub, eager_attention=True, local_only=False)

        # Lazy-loaded mBERT comparison model
        mbert_path = self.artifact_dir / "mbert_intent"
        self.has_mbert: bool = _has_model_checkpoint(mbert_path) and _has_tokenizer_files(mbert_path)
        self._mbert_tok: Any = None
        self._mbert_mdl: Any = None

    @property
    def has_transformer_intent(self) -> bool:
        return self.clf_mdl is not None and self.clf_tok is not None

    @property
    def has_transformer_ner(self) -> bool:
        return self.ner_mdl is not None and self.ner_tok is not None

    @property
    def active_intent_model(self) -> str:
        return self.best_classifier_name if self.has_transformer_intent else "TF-IDF + LogReg (Cloud Lite)"

    @property
    def active_ner_model(self) -> str:
        return "XLM-RoBERTa NER" if self.has_transformer_ner else "HMM + Viterbi NER (Cloud Lite)"

    def _load_seq_classifier(
        self, model_ref: str, eager_attention: bool = False, local_only: bool = True
    ) -> Any:
        kwargs: dict[str, Any] = {"local_files_only": local_only}
        if eager_attention:
            kwargs["attn_implementation"] = "eager"
        try:
            mdl = AutoModelForSequenceClassification.from_pretrained(model_ref, **kwargs)
        except TypeError:
            kwargs.pop("attn_implementation", None)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_ref, **kwargs)
        return mdl.to(self.device).eval()

    def _ensure_mbert(self) -> bool:
        if not self.has_mbert:
            return False
        if self._mbert_mdl is None:
            mbert_dir = str(self.artifact_dir / "mbert_intent")
            self._mbert_tok = AutoTokenizer.from_pretrained(mbert_dir, local_files_only=True)
            self._mbert_mdl = self._load_seq_classifier(mbert_dir, eager_attention=False, local_only=True)
        return True

    def tokenize_bpe(self, text: str) -> list[str]:
        """Encode cleaned text using the Stage 1 custom BPE subword tokenizer."""
        cleaned = clean_text(text)
        if not cleaned:
            return []
        return self.bpe_tokenizer.encode(cleaned).tokens

    def check_bouncer(self, raw_text: str) -> dict[str, Any]:
        """Run Stage 2 perplexity filtering on the raw user query."""
        bouncer_input = clean_text(raw_text, preserve_emojis=False)
        is_valid, ppl = self.bouncer.is_valid(bouncer_input)
        return {
            "is_valid": bool(is_valid),
            "perplexity": round(float(ppl), 2),
            "threshold": round(float(self.bouncer.threshold), 2),
            "bouncer_input": bouncer_input,
        }

    def extract_entities(
        self, raw_text: str, use_hmm: bool = False
    ) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
        """Extract OrderID, Location, and Person entities plus word-level BIO tags."""
        words = _split_ner_words(raw_text)
        if not words:
            return {}, []

        if use_hmm or not self.has_transformer_ner:
            word_tags = self.hmm_ner.predict_sentence(words)
        else:
            enc = self.ner_tok(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            with torch.no_grad():
                logits = self.ner_mdl(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                ).logits[0].cpu().numpy()
            pred_ids = np.argmax(logits, axis=-1)

            word_tags = ["O"] * len(words)
            seen: set[int] = set()
            for tok_idx, wid in enumerate(word_ids):
                if wid is not None and wid not in seen and wid < len(words):
                    word_tags[wid] = self.ner_tags[int(pred_ids[tok_idx])]
                    seen.add(wid)

        entities = _decode_bio_entities(words, word_tags, raw_text)
        return entities, list(zip(words, word_tags))

    def predict_transformer_probs(
        self,
        texts: list[str],
        model: Any | None = None,
        tokenizer: Any | None = None,
        batch_size: int = 32,
        clean_inputs: bool = True,
    ) -> np.ndarray:
        """Return probability matrix ``(N, num_intents)`` from a sequence classifier."""
        mdl = model or self.clf_mdl
        tok = tokenizer or self.clf_tok
        prepared = [clean_text(t) if clean_inputs else t for t in texts]
        probs_all: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(prepared), batch_size):
                batch_txt = prepared[i : i + batch_size]
                enc = tok(
                    batch_txt,
                    truncation=True,
                    max_length=128,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = mdl(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                probs_all.append(probs)
        return np.vstack(probs_all)

    def predict_tfidf_probs(self, raw_text: str) -> np.ndarray:
        """Predict intent class probabilities with the TF-IDF + LogReg baseline."""
        cleaned = clean_text(raw_text)
        features = self.tfidf_vectorizer.transform([cleaned])
        return self.tfidf_clf.predict_proba(features)[0]

    def predict_intent_probs(
        self, texts: list[str], clean_inputs: bool = True, batch_size: int = 32
    ) -> np.ndarray:
        """Return ``(N, num_intents)`` probabilities from XLM-RoBERTa or TF-IDF fallback."""
        if self.has_transformer_intent:
            return self.predict_transformer_probs(
                texts, batch_size=batch_size, clean_inputs=clean_inputs
            )
        prepared = [clean_text(t) if clean_inputs else t for t in texts]
        features = self.tfidf_vectorizer.transform(prepared)
        return self.tfidf_clf.predict_proba(features)

    def _format_prob_map(self, probs: np.ndarray) -> dict[str, float]:
        return {
            label: round(float(probs[idx]), 4)
            for idx, label in enumerate(self.intent_labels)
        }

    def analyze(self, raw_text: str, include_details: bool = True) -> dict[str, Any]:
        """Run Stages 1-5 on a single support message and return a structured ticket."""
        t0 = time.perf_counter()
        raw_text = "" if raw_text is None else str(raw_text)
        cleaned = clean_text(raw_text)
        bouncer_res = self.check_bouncer(raw_text)

        if not bouncer_res["is_valid"]:
            res: dict[str, Any] = {
                "status": "REJECTED_BY_BOUNCER",
                "raw_text": raw_text,
                "perplexity": bouncer_res["perplexity"],
                "reason": "Input appears to be gibberish / keyboard mash or empty.",
            }
            if include_details:
                res["bouncer_threshold"] = bouncer_res["threshold"]
                res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return res

        probs = self.predict_intent_probs([cleaned], clean_inputs=False)[0]
        pred_id = int(np.argmax(probs))
        intent = self.intent_labels[pred_id]
        confidence = float(probs[pred_id])
        entities, ner_bio = self.extract_entities(raw_text, use_hmm=not self.has_transformer_ner)

        result: dict[str, Any] = {
            "status": "VALID",
            "language": detect_language(raw_text),
            "cleaned_text": cleaned,
            "perplexity": bouncer_res["perplexity"],
            "intent": intent,
            "confidence": round(confidence, 4),
            "entities": entities,
            "route_to": self.routing_map[intent],
        }
        if include_details:
            result["bouncer_threshold"] = bouncer_res["threshold"]
            result["probabilities"] = self._format_prob_map(probs)
            result["ner_bio"] = ner_bio
            result["bpe_tokens"] = self.tokenize_bpe(raw_text)
            result["intent_model"] = self.active_intent_model
            result["ner_model"] = self.active_ner_model
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return result

    def compare_models(self, raw_text: str, include_mbert: bool = True) -> dict[str, Any]:
        """Compare available intent classifiers and NER decoders on one ticket."""
        cleaned = clean_text(raw_text)
        comparisons: list[dict[str, Any]] = []

        if self.has_transformer_intent:
            xlmr_probs = self.predict_transformer_probs([cleaned], clean_inputs=False)[0]
            xlmr_id = int(np.argmax(xlmr_probs))
            comparisons.append({
                "model": self.best_classifier_name,
                "intent": self.intent_labels[xlmr_id],
                "confidence": round(float(xlmr_probs[xlmr_id]), 4),
                "route_to": self.routing_map[self.intent_labels[xlmr_id]],
                "probabilities": self._format_prob_map(xlmr_probs),
            })

        if include_mbert and self._ensure_mbert():
            mbert_probs = self.predict_transformer_probs(
                [cleaned], model=self._mbert_mdl, tokenizer=self._mbert_tok, clean_inputs=False
            )[0]
            mbert_id = int(np.argmax(mbert_probs))
            comparisons.append({
                "model": "mBERT",
                "intent": self.intent_labels[mbert_id],
                "confidence": round(float(mbert_probs[mbert_id]), 4),
                "route_to": self.routing_map[self.intent_labels[mbert_id]],
                "probabilities": self._format_prob_map(mbert_probs),
            })

        tfidf_probs = self.predict_tfidf_probs(raw_text)
        tfidf_id = int(np.argmax(tfidf_probs))
        comparisons.append({
            "model": "TF-IDF + LogReg",
            "intent": self.intent_labels[tfidf_id],
            "confidence": round(float(tfidf_probs[tfidf_id]), 4),
            "route_to": self.routing_map[self.intent_labels[tfidf_id]],
            "probabilities": self._format_prob_map(tfidf_probs),
        })

        ner_comp: dict[str, Any] = {}
        if self.has_transformer_ner:
            xlmr_ent, xlmr_bio = self.extract_entities(raw_text, use_hmm=False)
            ner_comp["XLM-RoBERTa NER"] = {"entities": xlmr_ent, "bio": xlmr_bio}
        hmm_ent, hmm_bio = self.extract_entities(raw_text, use_hmm=True)
        ner_comp["HMM + Viterbi NER"] = {"entities": hmm_ent, "bio": hmm_bio}

        return {
            "intent_comparisons": comparisons,
            "ner_comparison": ner_comp,
        }

    def explain_lime(
        self, raw_text: str, num_features: int = 8, num_samples: int = 80
    ) -> dict[str, Any]:
        """Explain active intent decision with LIME (or leave-one-out fallback)."""
        cleaned = clean_text(raw_text)
        base_probs = self.predict_intent_probs([cleaned], clean_inputs=False)[0]
        top_id = int(np.argmax(base_probs))
        top_label = self.intent_labels[top_id]

        if LimeTextExplainer is not None:
            explainer = LimeTextExplainer(class_names=self.intent_labels, random_state=42)
            exp = explainer.explain_instance(
                raw_text,
                lambda texts: self.predict_intent_probs(texts, clean_inputs=True),
                num_features=num_features,
                num_samples=num_samples,
                labels=(top_id,),
            )
            weights = [
                {"feature": str(feat), "weight": round(float(weight), 4)}
                for feat, weight in exp.as_list(label=top_id)
            ]
            method = "LIME"
        else:
            words = raw_text.split()
            variants = [
                " ".join(words[:i] + words[i + 1 :]) or " " for i in range(len(words))
            ]
            var_probs = (
                self.predict_intent_probs(variants, clean_inputs=True)
                if variants
                else np.empty((0, len(self.intent_labels)))
            )
            weights = []
            for idx, word in enumerate(words):
                delta = float(base_probs[top_id] - var_probs[idx, top_id])
                weights.append({"feature": word, "weight": round(delta, 4)})
            weights.sort(key=lambda item: abs(item["weight"]), reverse=True)
            weights = weights[:num_features]
            method = "Leave-One-Out Occlusion"

        return {
            "method": method,
            "model": self.active_intent_model,
            "predicted_intent": top_label,
            "confidence": round(float(base_probs[top_id]), 4),
            "num_samples": num_samples,
            "contributions": weights,
        }

    def compute_attention_map(
        self,
        raw_text: str,
        layer_idx: int = -1,
        exclude_special: bool = True,
        normalize_rows: bool = True,
        max_tokens: int = 24,
    ) -> dict[str, Any]:
        """Extract head-averaged self-attention matrix and BOS (<s>) token saliency.

        Setting ``exclude_special=True`` removes the dominant ``<s>`` / ``</s>`` sink
        columns so content-token interactions remain clearly visible.
        """
        if not self.has_transformer_intent:
            return {
                "tokens": [],
                "matrix": np.empty((0, 0)),
                "cls_saliency": [],
                "num_layers": 0,
                "unavailable_reason": (
                    "Interactive Self-Attention requires Transformer weights (`model.safetensors`), "
                    "which are excluded from Git (>100 MB). View the saved CLS-masked heatmap below or run locally."
                ),
            }
        cleaned = clean_text(raw_text)
        enc = self.clf_tok(
            cleaned, return_tensors="pt", truncation=True, max_length=64
        ).to(self.device)
        with torch.no_grad():
            out = self.clf_mdl(**enc, output_attentions=True)

        if not out.attentions:
            return {"tokens": [], "matrix": np.empty((0, 0)), "cls_saliency": []}

        layer_attn = out.attentions[layer_idx][0].mean(dim=0).cpu().numpy()
        raw_tokens = self.clf_tok.convert_ids_to_tokens(enc["input_ids"][0].cpu().tolist())
        special_set = set(self.clf_tok.all_special_tokens)

        cls_row = layer_attn[0]
        if exclude_special:
            keep_indices = [
                i for i, tok in enumerate(raw_tokens) if tok not in special_set
            ][:max_tokens]
        else:
            keep_indices = list(range(min(len(raw_tokens), max_tokens)))

        if not keep_indices:
            return {"tokens": [], "matrix": np.empty((0, 0)), "cls_saliency": []}

        display_tokens = [
            raw_tokens[i][1:] if raw_tokens[i].startswith("▁") and len(raw_tokens[i]) > 1 else raw_tokens[i]
            for i in keep_indices
        ]
        sub_matrix = layer_attn[np.ix_(keep_indices, keep_indices)].copy()
        if normalize_rows:
            row_sums = sub_matrix.sum(axis=1, keepdims=True)
            sub_matrix = np.divide(
                sub_matrix,
                row_sums,
                out=np.zeros_like(sub_matrix),
                where=row_sums > 0,
            )

        cls_scores = cls_row[keep_indices].copy()
        cls_sum = float(cls_scores.sum())
        if cls_sum > 0:
            cls_scores = cls_scores / cls_sum

        return {
            "tokens": display_tokens,
            "raw_tokens": [raw_tokens[i] for i in keep_indices],
            "matrix": sub_matrix,
            "cls_saliency": [round(float(val), 4) for val in cls_scores],
            "num_layers": len(out.attentions),
        }


def format_ticket_json(result: dict[str, Any]) -> dict[str, Any]:
    """Return the compact production ticket JSON schema matching demo_predictions.json."""
    if result.get("status") != "VALID":
        return {
            "status": result.get("status", "REJECTED_BY_BOUNCER"),
            "raw_text": result.get("raw_text", ""),
            "perplexity": result.get("perplexity"),
            "reason": result.get("reason", ""),
        }
    return {
        "status": "VALID",
        "language": result["language"],
        "cleaned_text": result["cleaned_text"],
        "perplexity": result["perplexity"],
        "intent": result["intent"],
        "confidence": result["confidence"],
        "entities": result["entities"],
        "route_to": result["route_to"],
    }
