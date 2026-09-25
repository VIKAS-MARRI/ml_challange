from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
    "llc", "llp", "plc", "pvt", "private", "privatelimited", "pvtltd", "ltdco",
    "limitedliabilitycompany", "gmbh", "sas", "sa", "bv", "ag", "sarl", "pte", "pty"
}

_ws_re = re.compile(r"\s+")
_nonword_re = re.compile(r"[^a-z0-9 ]+")
_digit_re = re.compile(r"\d{4,}")


def norm_text(x: object) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("&", " and ")
    s = _nonword_re.sub(" ", s)
    return _ws_re.sub(" ", s).strip()


def norm_name(x: object) -> str:
    s = norm_text(x)
    toks = [t for t in s.split() if t not in LEGAL_SUFFIXES]
    return " ".join(toks)


def compact(x: str) -> str:
    return x.replace(" ", "")


def tokens(x: str) -> set[str]:
    return set(x.split()) if x else set()


def digits(x: str) -> set[str]:
    return set(_digit_re.findall(x)) if x else set()


def safe_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return len(a) / max(len(b), 1)


def f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    b2 = beta * beta
    den = b2 * precision + recall
    if den == 0:
        return 0.0
    return (1 + b2) * precision * recall / den


def macro_f05(pred: dict[str, set[str]], truth: dict[str, set[str]]) -> float:
    vals = []
    for sid, t in truth.items():
        p = pred.get(sid, set())
        if not t:
            vals.append(1.0 if not p else 0.0)
            continue
        tp = len(p & t)
        precision = tp / len(p) if p else 0.0
        recall = tp / len(t) if t else 1.0
        vals.append(f_beta(precision, recall, 0.5))
    return float(np.mean(vals)) if vals else 0.0


@dataclass
class SourceIndex:
    df: pd.DataFrame
    name_vec: TfidfVectorizer
    addr_vec: TfidfVectorizer
    name_matrix: object
    addr_matrix: object
    name_nn: NearestNeighbors
    addr_nn: NearestNeighbors
    exact_name: dict[str, list[int]]
    exact_addr: dict[str, list[int]]
    digit_index: dict[str, list[int]]


class CandidateGenerator:
    def __init__(self, topk_name: int = 40, topk_addr: int = 40, max_exact_block: int = 50):
        self.topk_name = topk_name
        self.topk_addr = topk_addr
        self.max_exact_block = max_exact_block
        self.indexes: dict[str, SourceIndex] = {}

    def fit_source(self, source: str, df: pd.DataFrame) -> None:
        work = df.copy().reset_index(drop=True)
        nv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        av = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        nm = nv.fit_transform(work["name_n"])
        am = av.fit_transform(work["address_n"])
        k1 = min(self.topk_name, len(work))
        k2 = min(self.topk_addr, len(work))
        nnn = NearestNeighbors(n_neighbors=k1, metric="cosine", algorithm="brute").fit(nm)
        ann = NearestNeighbors(n_neighbors=k2, metric="cosine", algorithm="brute").fit(am)

        e_name = defaultdict(list)
        e_addr = defaultdict(list)
        d_idx = defaultdict(list)
        for i, r in work.iterrows():
            if r.name_n and len(r.name_n) >= 4:
                e_name[r.name_n].append(i)
            if r.address_n and len(r.address_n) >= 6:
                e_addr[r.address_n].append(i)
            for d in digits(r.address_n):
                d_idx[d].append(i)

        # Keep only reasonably selective exact blocks.
        e_name = {k: v for k, v in e_name.items() if len(v) <= self.max_exact_block}
        e_addr = {k: v for k, v in e_addr.items() if len(v) <= self.max_exact_block}

        self.indexes[source] = SourceIndex(work, nv, av, nm, am, nnn, ann, e_name, e_addr, dict(d_idx))

    def fit(self, s2: pd.DataFrame, s3: pd.DataFrame) -> None:
        self.fit_source("S2", s2)
        self.fit_source("S3", s3)

    def generate(self, s1: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
        out: dict[str, list[tuple[str, str]]] = {}
        # Batch NN lookup by source.
        for _, q in s1.iterrows():
            sid = q.entity_id
            pairs: set[tuple[str, str]] = set()
            for src, idx in self.indexes.items():
                # Exact blocks.
                for j in idx.exact_name.get(q.name_n, []):
                    pairs.add((src, idx.df.iloc[j].entity_id))
                for j in idx.exact_addr.get(q.address_n, []):
                    pairs.add((src, idx.df.iloc[j].entity_id))
                for d in digits(q.address_n):
                    # Limit very common numeric blocks.
                    js = idx.digit_index.get(d, [])
                    if len(js) <= 30:
                        for j in js:
                            pairs.add((src, idx.df.iloc[j].entity_id))

                if len(idx.df):
                    ni = idx.name_nn.kneighbors(idx.name_vec.transform([q.name_n]), return_distance=False)[0]
                    ai = idx.addr_nn.kneighbors(idx.addr_vec.transform([q.address_n]), return_distance=False)[0]
                    for j in ni:
                        pairs.add((src, idx.df.iloc[int(j)].entity_id))
                    for j in ai:
                        pairs.add((src, idx.df.iloc[int(j)].entity_id))
            out[sid] = sorted(pairs)
        return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["name_n"] = x["business_name"].map(norm_name)
    x["address_n"] = x["business_address"].map(norm_text)
    x["country_n"] = x["country"].map(norm_text)
    x["name_c"] = x["name_n"].map(compact)
    x["address_c"] = x["address_n"].map(compact)
    return x


def build_feature_rows(s1_map, src_maps, candidate_dict):
    rows = []
    pair_ids = []
    for sid, pairs in candidate_dict.items():
        a = s1_map[sid]
        for src, eid in pairs:
            b = src_maps[src][eid]
            n1, n2 = a["name_n"], b["name_n"]
            a1, a2 = a["address_n"], b["address_n"]
            nt1, nt2 = tokens(n1), tokens(n2)
            at1, at2 = tokens(a1), tokens(a2)
            dg1, dg2 = digits(a1), digits(a2)
            n_inter = len(nt1 & nt2)
            n_union = len(nt1 | nt2)
            a_inter = len(at1 & at2)
            a_union = len(at1 | at2)
            d_inter = len(dg1 & dg2)
            d_union = len(dg1 | dg2)
            row = {
                "name_ratio": fuzz.ratio(n1, n2) / 100.0,
                "name_wratio": fuzz.WRatio(n1, n2) / 100.0 if n1 and n2 else 0.0,
                "name_partial": fuzz.partial_ratio(n1, n2) / 100.0 if n1 and n2 else 0.0,
                "name_token": fuzz.token_set_ratio(n1, n2) / 100.0 if n1 and n2 else 0.0,
                "name_jaccard": n_inter / n_union if n_union else 0.0,
                "name_len_ratio": min(safe_ratio(n1, n2), safe_ratio(n2, n1)) if n1 and n2 else 0.0,
                "addr_ratio": fuzz.ratio(a1, a2) / 100.0,
                "addr_wratio": fuzz.WRatio(a1, a2) / 100.0 if a1 and a2 else 0.0,
                "addr_partial": fuzz.partial_ratio(a1, a2) / 100.0 if a1 and a2 else 0.0,
                "addr_token": fuzz.token_set_ratio(a1, a2) / 100.0 if a1 and a2 else 0.0,
                "addr_jaccard": a_inter / a_union if a_union else 0.0,
                "addr_len_ratio": min(safe_ratio(a1, a2), safe_ratio(a2, a1)) if a1 and a2 else 0.0,
                "country_eq": float(a["country_n"] != "" and a["country_n"] == b["country_n"]),
                "name_exact": float(n1 != "" and n1 == n2),
                "name_compact_exact": float(a["name_c"] != "" and a["name_c"] == b["name_c"]),
                "addr_exact": float(a1 != "" and a1 == a2),
                "digits_overlap": d_inter / d_union if d_union else 0.0,
                "digit_exact_any": float(bool(dg1 & dg2)),
                "same_initial": float(n1[:1] != "" and n1[:1] == n2[:1]),
                "source_is_s3": float(src == "S3"),
            }
            rows.append(row)
            pair_ids.append((sid, eid, src))
    return pd.DataFrame(rows), pair_ids


def truth_from_gt(gt: pd.DataFrame) -> dict[str, set[str]]:
    out = {}
    for _, r in gt.iterrows():
        s = str(r.matched_entity_ids) if not pd.isna(r.matched_entity_ids) else ""
        vals = {x.strip() for x in s.split(",") if x.strip()}
        out[str(r.source1_entity_id)] = vals
    return out


def train_model(train_s1, s2, s3, gt, val_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    s1_ids = train_s1.entity_id.tolist()
    rng.shuffle(s1_ids)
    n_val = max(1, int(round(len(s1_ids) * val_frac)))
    val_ids = set(s1_ids[:n_val])
    fit_ids = set(s1_ids[n_val:])

    gen = CandidateGenerator()
    gen.fit(s2, s3)
    candidates = gen.generate(train_s1)

    truth = truth_from_gt(gt)
    # candidate recall diagnostic over validation entities
    total_true = 0
    covered_true = 0
    for sid in val_ids:
        cand = {eid for _, eid in candidates.get(sid, [])}
        t = truth.get(sid, set())
        total_true += len(t)
        covered_true += len(t & cand)
    block_recall = covered_true / total_true if total_true else 1.0

    s1_map = train_s1.set_index("entity_id").to_dict("index")
    src_maps = {"S2": s2.set_index("entity_id").to_dict("index"), "S3": s3.set_index("entity_id").to_dict("index")}
    all_X, pair_ids = build_feature_rows(s1_map, src_maps, {sid: candidates[sid] for sid in fit_ids})

    # Candidate-level labels. Keep all positives; sample negatives per entity to avoid swamping the learner.
    labels = []
    keep = []
    for i, (sid, eid, src) in enumerate(pair_ids):
        y = int(eid in truth.get(sid, set()))
        if y:
            keep.append(i); labels.append(1)
    pos_idx = set(keep)
    for sid in fit_ids:
        inds = [i for i, (xid, _, _) in enumerate(pair_ids) if xid == sid and i not in pos_idx]
        if not inds:
            continue
        # hard negatives: highest name/address evidence
        inds.sort(key=lambda i: float(all_X.iloc[i]["name_token"] + all_X.iloc[i]["addr_token"]), reverse=True)
        for i in inds[:40]:
            keep.append(i); labels.append(0)
    X = all_X.iloc[keep].reset_index(drop=True)
    y = np.array(labels)

    if y.sum() == 0:
        raise RuntimeError("No positive candidate pairs were found in the training split; increase blocking recall or inspect the ground truth.")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.5, solver="liblinear")
    )
    model.fit(X, y)

    # Validation scoring.
    val_cand = {sid: candidates[sid] for sid in val_ids}
    VX, vpairs = build_feature_rows(s1_map, src_maps, val_cand)
    probs = model.predict_proba(VX)[:, 1] if len(VX) else np.array([])

    def score_threshold(t2, t3):
        pred = {sid: set() for sid in val_ids}
        for p, (sid, eid, src) in zip(probs, vpairs):
            t = t3 if src == "S3" else t2
            if p >= t:
                pred[sid].add(eid)
        return macro_f05(pred, {sid: truth.get(sid, set()) for sid in val_ids})

    best = (-1.0, 0.90, 0.90)
    grid = np.arange(0.50, 0.996, 0.02)
    for t2 in grid:
        for t3 in grid:
            s = score_threshold(float(t2), float(t3))
            if s > best[0]:
                best = (s, float(t2), float(t3))

    meta = {"val_f05": best[0], "threshold_s2": best[1], "threshold_s3": best[2], "validation_block_recall": block_recall}
    return model, gen, meta


def fit_full_model(train_s1, s2, s3, gt, seed=42):
    # Train full-data candidate pairs with the same blocker.
    gen = CandidateGenerator()
    gen.fit(s2, s3)
    candidates = gen.generate(train_s1)
    truth = truth_from_gt(gt)
    s1_map = train_s1.set_index("entity_id").to_dict("index")
    src_maps = {"S2": s2.set_index("entity_id").to_dict("index"), "S3": s3.set_index("entity_id").to_dict("index")}
    Xall, pairs = build_feature_rows(s1_map, src_maps, candidates)
    keep, y = [], []
    by_sid = defaultdict(list)
    for i, (sid, eid, src) in enumerate(pairs):
        by_sid[sid].append(i)
        if eid in truth.get(sid, set()):
            keep.append(i); y.append(1)
    rng = np.random.default_rng(seed)
    for sid, inds in by_sid.items():
        neg = [i for i in inds if i not in set(keep)]
        neg.sort(key=lambda i: float(Xall.iloc[i]["name_token"] + Xall.iloc[i]["addr_token"]), reverse=True)
        # 60 hard negatives per entity is enough for this small feature set.
        chosen = neg[:60]
        keep.extend(chosen); y.extend([0] * len(chosen))
    X = Xall.iloc[keep].reset_index(drop=True)
    y = np.array(y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.5, solver="liblinear"))
    model.fit(X, y)
    return model, gen


def write_outputs(model, gen, test_s1, test_s2, test_s3, thresholds, out_dir):
    candidates = gen.generate(test_s1)
    s1_map = test_s1.set_index("entity_id").to_dict("index")
    src_maps = {"S2": test_s2.set_index("entity_id").to_dict("index"), "S3": test_s3.set_index("entity_id").to_dict("index")}
    X, pairs = build_feature_rows(s1_map, src_maps, candidates)
    probs = model.predict_proba(X)[:, 1] if len(X) else np.array([])

    matched = defaultdict(list)
    for p, (sid, eid, src) in zip(probs, pairs):
        if p >= thresholds["S3" if src == "S3" else "S2"]:
            matched[sid].append(eid)

    os.makedirs(out_dir, exist_ok=True)
    match_path = os.path.join(out_dir, "matching_results.tsv")
    cand_path = os.path.join(out_dir, "candidate_pairs.tsv")

    with open(match_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for sid in test_s1.entity_id:
            ids = sorted(set(matched.get(sid, [])))
            f.write(f"{sid}\t{','.join(ids)}\n")

    with open(cand_path, "w", encoding="utf-8", newline="") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for sid in test_s1.entity_id:
            ids = sorted({eid for _, eid in candidates.get(sid, [])})
            f.write(f"{sid}\t{','.join(ids)}\n")
    return match_path, cand_path


def load_data(data_dir):
    tr = os.path.join(data_dir, "train")
    te = os.path.join(data_dir, "test")
    train_s1 = prepare(pd.read_csv(os.path.join(tr, "train_source1.tsv"), sep="\t"))
    train_s2 = prepare(pd.read_csv(os.path.join(tr, "train_source2.tsv"), sep="\t"))
    train_s3 = prepare(pd.read_csv(os.path.join(tr, "train_source3.tsv"), sep="\t"))
    gt = pd.read_csv(os.path.join(tr, "train_ground_truth.tsv"), sep="\t")
    test_s1 = prepare(pd.read_csv(os.path.join(te, "test_source1.tsv"), sep="\t"))
    test_s2 = prepare(pd.read_csv(os.path.join(te, "test_source2.tsv"), sep="\t"))
    test_s3 = prepare(pd.read_csv(os.path.join(te, "test_source3.tsv"), sep="\t"))
    return train_s1, train_s2, train_s3, gt, test_s1, test_s2, test_s3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset")
    ap.add_argument("--output-dir", default="output")
    args = ap.parse_args()

    train_s1, train_s2, train_s3, gt, test_s1, test_s2, test_s3 = load_data(args.data_dir)
    print("Training entities:", len(train_s1), "S2:", len(train_s2), "S3:", len(train_s3))
    print("Test entities:", len(test_s1), "S2:", len(test_s2), "S3:", len(test_s3))

    # 1) Tune on a held-out set of Source-1 entities.
    model, _, meta = train_model(train_s1, train_s2, train_s3, gt, val_frac=0.2)
    print(json.dumps(meta, indent=2))

    # 2) Refit model on all labelled training entities.
    full_model, _train_gen = fit_full_model(train_s1, train_s2, train_s3, gt)
    # Candidate retrieval at inference must be indexed over the TEST Source 2/3 records.
    test_gen = CandidateGenerator()
    test_gen.fit(test_s2, test_s3)
    paths = write_outputs(
        full_model, test_gen, test_s1, test_s2, test_s3,
        {"S2": meta["threshold_s2"], "S3": meta["threshold_s3"]},
        args.output_dir
    )
    print("Wrote:", *paths, sep="\n")
    print("Validate with: python3 utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test")


if __name__ == "__main__":
    main()
