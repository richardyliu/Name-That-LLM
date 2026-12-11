"""Reusable lossless stylometry, typography, rhythm, function-word, and multi-view TF-IDF features.

CRITICAL DESIGN RULE:
Never lowercase, strip Unicode punctuation, or NFKC-normalize raw text before feature extraction.
LLM fingerprints heavily reside in exact punctuation spacing (` — ` vs `—`), curly vs straight quotes,
contraction apostrophes, function-word rates, and opening/closing sentence rhythm.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

# Topic-independent function words, discourse markers, and common LLM rhetorical habits
FUNCTION_WORDS = [
    # Core function words & pronouns
    "the", "of", "and", "to", "a", "in", "that", "is", "it", "for", "as", "with", "on", "by",
    "this", "from", "or", "an", "be", "are", "at", "not", "but", "they", "their", "them",
    "we", "our", "us", "you", "your", "one", "ones", "its", "itself", "themselves",
    "which", "who", "whom", "whose", "where", "when", "while", "whereas", "whether",
    "what", "how", "why", "if", "than", "then", "so", "no", "nor", "neither", "both",
    "each", "every", "all", "some", "any", "many", "much", "more", "most", "less", "few",
    "only", "even", "just", "still", "already", "yet", "never", "always", "often", "sometimes",
    "perhaps", "maybe", "almost", "nearly", "rather", "quite", "very", "too", "also",
    "into", "onto", "upon", "within", "without", "through", "throughout", "across", "beyond",
    "beneath", "under", "over", "between", "among", "around", "against", "toward", "towards",
    "before", "after", "during", "until", "since", "because", "although", "though", "unless",
    # Discourse / rhetorical markers (strong LLM sibling signals)
    "however", "moreover", "furthermore", "therefore", "thus", "hence", "instead", "otherwise",
    "meanwhile", "nonetheless", "nevertheless", "indeed", "ultimately", "essentially",
    "merely", "simply", "precisely", "quietly", "deeply", "truly", "entirely", "purely",
    "gradually", "suddenly", "constantly", "inevitably", "fundamentally", "inherently",
    "simultaneously", "paradoxically", "remarkably", "strikingly", "notably", "importantly",
    "crucially", "significantly", "increasingly", "particularly", "especially", "specifically",
    # High-signal LLM stylistic verbs/adjectives
    "becomes", "remains", "emerges", "reveals", "reflects", "shapes", "transforms", "shifts",
    "creates", "allows", "enables", "requires", "suggests", "implies", "demonstrates",
    "becomes", "seems", "appears", "feels", "holds", "carries", "mirrors", "echoes",
    "own", "same", "other", "another", "such", "new", "old", "first", "last", "single",
    "entire", "whole", "true", "real", "human", "living", "quiet", "subtle", "delicate",
    "fragile", "vast", "deep", "hidden", "silent", "shared", "common", "complex", "profound",
]
# Deduplicate preserving order
FUNCTION_WORDS = list(dict.fromkeys(FUNCTION_WORDS))

LLM_PHRASE_PATTERNS = {
    "phr_not_merely": re.compile(r"\bnot\s+(?:merely|just|only|simply)\b", re.I),
    "phr_rather_than": re.compile(r"\brather\s+than\b", re.I),
    "phr_not_a_but": re.compile(r"\bnot\s+(?:a|an|the)\b[^.!?]{1,60}\bbut\b", re.I),
    "phr_it_is_not": re.compile(r"\bit\s+(?:is|’s|'s)\s+not\b", re.I),
    "phr_in_other_words": re.compile(r"\bin\s+other\s+words\b", re.I),
    "phr_in_fact": re.compile(r"\bin\s+fact\b", re.I),
    "phr_at_its_core": re.compile(r"\bat\s+(?:its|the)\s+core\b", re.I),
    "phr_far_from": re.compile(r"\bfar\s+from\b", re.I),
    "phr_more_than": re.compile(r"\bmore\s+than\b", re.I),
    "phr_as_if": re.compile(r"\bas\s+(?:if|though)\b", re.I),
    "phr_whether_or": re.compile(r"\bwhether\b[^.!?]{1,60}\bor\b", re.I),
    "phr_comma_which": re.compile(r",\s+which\b"),
    "phr_comma_where": re.compile(r",\s+where\b"),
    "phr_comma_yet": re.compile(r",\s+yet\b"),
    "phr_comma_and_yet": re.compile(r",\s+and\s+yet\b"),
    "phr_comma_not": re.compile(r",\s+not\s+"),
    "phr_semicolon_clause": re.compile(r";\s+[a-z]"),
    "phr_colon_lower": re.compile(r":\s+[a-z]"),
    "phr_colon_upper": re.compile(r":\s+[A-Z]"),
    "phr_list_of_three": re.compile(r",\s+[a-zA-Z\-]+\s*,\s+and\s+[a-zA-Z\-]+"),  # Oxford comma
    "phr_no_oxford_comma": re.compile(r"[a-zA-Z]+,\s+[a-zA-Z]+\s+and\s+[a-zA-Z]+"),
    "phr_em_parenthetical": re.compile(r"\u2014[^.!?\u2014]{3,80}\u2014"),
}

STRAIGHT_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+'(?:t|s|re|ve|ll|d|m)\b")
CURLY_CONTRACTION_RE = re.compile(r"\b[A-Za-z]+\u2019(?:t|s|re|ve|ll|d|m)\b")
WORD_RE = re.compile(r"[A-Za-z]+(?:['\u2019\-][A-Za-z]+)*")
HYPHEN_WORD_RE = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

OPENING_WORDS = [
    "when", "in", "the", "a", "an", "to", "for", "if", "every", "imagine",
    "consider", "long", "at", "by", "as", "from", "there", "it", "we", "one",
]


def extract_stylometry_features(texts: pd.Series) -> pd.DataFrame:
    """Extract ~190 lossless stylometric, typographic, rhythmic, and function-word features."""
    rows = []
    for raw in texts.fillna("").astype(str):
        n_chars = len(raw)
        n_chars_safe = max(n_chars, 1)

        ws_tokens = raw.split()
        n_words = len(ws_tokens)
        n_words_safe = max(n_words, 1)

        words = WORD_RE.findall(raw)
        n_alpha_words = max(len(words), 1)
        words_lower = [w.lower() for w in words]
        word_counts = Counter(words_lower)
        unique_words = len(word_counts)

        # Lexical richness metrics
        ttr = unique_words / n_alpha_words
        root_ttr = unique_words / math.sqrt(n_alpha_words)
        hapax_ratio = sum(1 for c in word_counts.values() if c == 1) / n_alpha_words
        dis_ratio = sum(1 for c in word_counts.values() if c == 2) / n_alpha_words
        # Yule's K
        m2 = sum(c * c for c in word_counts.values())
        yules_k = 1e4 * (m2 - n_alpha_words) / max(n_alpha_words * n_alpha_words, 1)
        # Word entropy
        probs = np.array(list(word_counts.values()), dtype=np.float64) / n_alpha_words
        word_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))

        # Word length statistics
        w_lens = np.array([len(w) for w in words], dtype=np.float64) if words else np.array([0.0])
        mean_wlen = float(w_lens.mean())
        std_wlen = float(w_lens.std())
        p90_wlen = float(np.percentile(w_lens, 90))
        short_w_ratio = float((w_lens <= 3).mean())
        med_w_ratio = float(((w_lens >= 4) & (w_lens <= 7)).mean())
        long_w_ratio = float((w_lens >= 8).mean())
        vlong_w_ratio = float((w_lens >= 11).mean())

        # Sentence structure & rhythm
        sents = [s.strip() for s in SENT_SPLIT_RE.split(raw.strip()) if s.strip()]
        if not sents:
            sents = [raw.strip()]
        n_sents = len(sents)
        n_sents_safe = max(n_sents, 1)
        sent_wlens = np.array([len(s.split()) for s in sents], dtype=np.float64)
        mean_slen = float(sent_wlens.mean())
        std_slen = float(sent_wlens.std())
        min_slen = float(sent_wlens.min())
        max_slen = float(sent_wlens.max())
        burstiness_slen = std_slen / (mean_slen + 1e-6)
        first_slen = float(sent_wlens[0])
        last_slen = float(sent_wlens[-1])
        first_to_mean_slen = first_slen / (mean_slen + 1e-6)
        last_to_mean_slen = last_slen / (mean_slen + 1e-6)
        short_sent_ratio = float((sent_wlens <= 12).mean())
        long_sent_ratio = float((sent_wlens >= 30).mean())
        # Adjacent sentence length contrast (rhythm oscillation)
        if n_sents > 1:
            adj_diff = float(np.mean(np.abs(np.diff(sent_wlens))))
        else:
            adj_diff = 0.0

        # Exact typography & Unicode fingerprints (HIGHEST-SIGNAL FEATURES)
        n_em = raw.count("\u2014")
        n_spaced_em = raw.count(" \u2014 ")
        n_unspaced_em = len(re.findall(r"\S\u2014\S", raw))
        n_en = raw.count("\u2013")
        n_minus = raw.count("\u2212")
        n_hyphen_words = len(HYPHEN_WORD_RE.findall(raw))
        n_double_hyphen = raw.count("--")

        n_curly_open_dq = raw.count("\u201c")
        n_curly_close_dq = raw.count("\u201d")
        n_curly_dq = n_curly_open_dq + n_curly_close_dq
        n_straight_dq = raw.count('"')

        n_curly_open_sq = raw.count("\u2018")
        n_curly_close_sq = raw.count("\u2019")
        n_curly_sq = n_curly_open_sq + n_curly_close_sq
        n_straight_sq = raw.count("'")

        n_straight_contr = len(STRAIGHT_CONTRACTION_RE.findall(raw))
        n_curly_contr = len(CURLY_CONTRACTION_RE.findall(raw))

        total_dq = n_curly_dq + n_straight_dq
        total_sq = n_curly_sq + n_straight_sq
        total_quotes = total_dq + total_sq

        # Standard punctuation
        n_comma = raw.count(",")
        n_period = raw.count(".")
        n_semi = raw.count(";")
        n_colon = raw.count(":")
        n_excl = raw.count("!")
        n_qmark = raw.count("?")
        n_paren = raw.count("(")
        n_ellipsis_uni = raw.count("\u2026")
        n_ellipsis_asc = raw.count("...")
        n_digits = sum(ch.isdigit() for ch in raw)
        n_upper = sum(ch.isupper() for ch in raw)
        n_non_ascii = sum(ord(ch) > 127 for ch in raw)
        # Non-ASCII excluding standard typography (em/en dash, curly quotes) -> foreign/scientific chars
        n_other_non_ascii = sum(
            1 for ch in raw if ord(ch) > 127 and ch not in "\u2014\u2013\u2018\u2019\u201c\u201d\u2026"
        )
        n_cap_mid_words = sum(1 for w in ws_tokens[1:] if len(w) > 1 and w[0].isupper())

        # Sentence ending types
        ends_with_q = int(raw.strip().endswith("?"))
        ends_with_excl = int(raw.strip().endswith("!"))
        ends_with_quote = int(raw.strip().endswith(('"', "\u201d")))

        # Opening word indicators
        first_word = words_lower[0] if words_lower else ""

        feat = {
            # Length & scale
            "n_chars": n_chars,
            "n_words": n_words,
            "log_n_words": math.log1p(n_words),
            "n_sents": n_sents,
            "mean_wlen": mean_wlen,
            "std_wlen": std_wlen,
            "p90_wlen": p90_wlen,
            "short_w_ratio": short_w_ratio,
            "med_w_ratio": med_w_ratio,
            "long_w_ratio": long_w_ratio,
            "vlong_w_ratio": vlong_w_ratio,
            # Lexical richness
            "ttr": ttr,
            "root_ttr": root_ttr,
            "hapax_ratio": hapax_ratio,
            "dis_ratio": dis_ratio,
            "yules_k": yules_k,
            "word_entropy": word_entropy,
            # Sentence rhythm
            "mean_slen": mean_slen,
            "std_slen": std_slen,
            "min_slen": min_slen,
            "max_slen": max_slen,
            "burstiness_slen": burstiness_slen,
            "first_slen": first_slen,
            "last_slen": last_slen,
            "first_to_mean_slen": first_to_mean_slen,
            "last_to_mean_slen": last_to_mean_slen,
            "short_sent_ratio": short_sent_ratio,
            "long_sent_ratio": long_sent_ratio,
            "adj_slen_diff": adj_diff,
            # Exact typography counts & rates
            "has_em_dash": int(n_em > 0),
            "has_spaced_em": int(n_spaced_em > 0),
            "has_unspaced_em": int(n_unspaced_em > 0),
            "em_dash_cnt": n_em,
            "em_dash_rate": n_em * 100.0 / n_words_safe,
            "spaced_em_rate": n_spaced_em * 100.0 / n_words_safe,
            "unspaced_em_rate": n_unspaced_em * 100.0 / n_words_safe,
            "spaced_em_frac": n_spaced_em / n_em if n_em > 0 else -0.1,
            "en_dash_rate": n_en * 100.0 / n_words_safe,
            "minus_rate": n_minus * 100.0 / n_words_safe,
            "hyphen_word_rate": n_hyphen_words * 100.0 / n_words_safe,
            "double_hyphen_rate": n_double_hyphen * 100.0 / n_words_safe,
            "has_curly_dq": int(n_curly_dq > 0),
            "has_straight_dq": int(n_straight_dq > 0),
            "has_curly_sq": int(n_curly_sq > 0),
            "has_straight_sq": int(n_straight_sq > 0),
            "has_any_curly": int((n_curly_dq + n_curly_sq) > 0),
            "has_any_straight_q": int((n_straight_dq + n_straight_sq) > 0),
            "curly_dq_rate": n_curly_dq * 100.0 / n_words_safe,
            "straight_dq_rate": n_straight_dq * 100.0 / n_words_safe,
            "curly_sq_rate": n_curly_sq * 100.0 / n_words_safe,
            "straight_sq_rate": n_straight_sq * 100.0 / n_words_safe,
            "curly_dq_frac": n_curly_dq / total_dq if total_dq > 0 else -0.1,
            "curly_sq_frac": n_curly_sq / total_sq if total_sq > 0 else -0.1,
            "curly_all_frac": (n_curly_dq + n_curly_sq) / total_quotes if total_quotes > 0 else -0.1,
            "straight_contr_rate": n_straight_contr * 100.0 / n_words_safe,
            "curly_contr_rate": n_curly_contr * 100.0 / n_words_safe,
            "total_contr_rate": (n_straight_contr + n_curly_contr) * 100.0 / n_words_safe,
            # Standard punctuation & character classes
            "comma_rate": n_comma * 100.0 / n_words_safe,
            "comma_per_sent": n_comma / n_sents_safe,
            "semi_rate": n_semi * 100.0 / n_words_safe,
            "has_semi": int(n_semi > 0),
            "colon_rate": n_colon * 100.0 / n_words_safe,
            "has_colon": int(n_colon > 0),
            "excl_rate": n_excl * 100.0 / n_words_safe,
            "qmark_rate": n_qmark * 100.0 / n_words_safe,
            "paren_rate": n_paren * 100.0 / n_words_safe,
            "has_paren": int(n_paren > 0),
            "ellipsis_uni": n_ellipsis_uni,
            "ellipsis_asc": n_ellipsis_asc,
            "punct_per_word": (n_comma + n_period + n_semi + n_colon + n_em + n_paren) / n_words_safe,
            "digit_rate": n_digits * 100.0 / n_chars_safe,
            "upper_rate": n_upper * 100.0 / n_chars_safe,
            "cap_mid_word_rate": n_cap_mid_words * 100.0 / n_words_safe,
            "non_ascii_rate": n_non_ascii * 1000.0 / n_chars_safe,
            "other_non_ascii_rate": n_other_non_ascii * 1000.0 / n_chars_safe,
            "ends_with_q": ends_with_q,
            "ends_with_excl": ends_with_excl,
            "ends_with_quote": ends_with_quote,
        }

        # Rhetorical / syntactic patterns
        for pname, pat in LLM_PHRASE_PATTERNS.items():
            cnt = len(pat.findall(raw))
            feat[pname] = cnt * 100.0 / n_words_safe

        # Opening word indicators
        for ow in OPENING_WORDS:
            feat[f"open_{ow}"] = int(first_word == ow)

        # Function word relative frequencies (per 100 words)
        for fw in FUNCTION_WORDS:
            feat[f"fw_{fw}"] = word_counts.get(fw, 0) * 100.0 / n_alpha_words

        rows.append(feat)

    return pd.DataFrame(rows, index=texts.index, dtype=np.float32)


class MultiViewTextFeaturizer:
    """Leak-free multi-view TF-IDF + Scaled Stylometry feature pipeline.

    Must be `.fit()` strictly on the training fold and `.transform()` on val/test.
    """

    def __init__(
        self,
        char_max_features: int = 80_000,
        char_wb_max_features: int = 40_000,
        word_max_features: int = 40_000,
        stylo_weight: float = 0.35,
    ):
        self.char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            lowercase=False,
            sublinear_tf=True,
            min_df=3,
            max_features=char_max_features,
            dtype=np.float32,
        )
        self.char_wb_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=False,
            sublinear_tf=True,
            min_df=3,
            max_features=char_wb_max_features,
            dtype=np.float32,
        )
        # Keep punctuation tokens (em-dash, quotes, semicolons, colons, commas) as explicit tokens!
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            lowercase=False,
            sublinear_tf=True,
            min_df=2,
            max_features=word_max_features,
            token_pattern=r"(?u)\b\w+\b|[—–\-.,;:!?\"'“”‘’()]",
            dtype=np.float32,
        )
        self.scaler = StandardScaler()
        self.stylo_weight = stylo_weight

    def fit_transform(self, texts: pd.Series, stylo_df: pd.DataFrame) -> sparse.csr_matrix:
        x_char = self.char_vec.fit_transform(texts)
        x_char_wb = self.char_wb_vec.fit_transform(texts)
        x_word = self.word_vec.fit_transform(texts)
        x_stylo = self.scaler.fit_transform(stylo_df.to_numpy(dtype=np.float32))
        # Clip extreme z-scores so single outliers don't dominate linear margins
        x_stylo = np.clip(x_stylo, -6.0, 6.0)
        # Normalize stylo row-wise to L2 unit norm scaled by stylo_weight
        norms = np.linalg.norm(x_stylo, axis=1, keepdims=True) + 1e-8
        x_stylo = (x_stylo / norms) * self.stylo_weight
        return sparse.hstack([x_char, x_char_wb, x_word, sparse.csr_matrix(x_stylo)], format="csr")

    def transform(self, texts: pd.Series, stylo_df: pd.DataFrame) -> sparse.csr_matrix:
        x_char = self.char_vec.transform(texts)
        x_char_wb = self.char_wb_vec.transform(texts)
        x_word = self.word_vec.transform(texts)
        x_stylo = self.scaler.transform(stylo_df.to_numpy(dtype=np.float32))
        x_stylo = np.clip(x_stylo, -6.0, 6.0)
        norms = np.linalg.norm(x_stylo, axis=1, keepdims=True) + 1e-8
        x_stylo = (x_stylo / norms) * self.stylo_weight
        return sparse.hstack([x_char, x_char_wb, x_word, sparse.csr_matrix(x_stylo)], format="csr")
