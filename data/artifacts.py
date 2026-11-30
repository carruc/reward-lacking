"""Automated corruption detection over the audit features (``data.audit``).

Every threshold is fitted on TRAIN images only (test is scored, never fitted) and none is
chosen to reproduce a known count. Outputs go to ``artifacts/audit/`` (git-ignored).

Detectors (score -> flag):
- blank:        std_gray < 5 grey levels (definition reused from ``data.cleaning``).
- overexposed:  sky_level > Otsu threshold of the bimodal train sky-level histogram.
  A train image is *verified* overexposed-duplicate when its border-ring star field
  (``data.cleaning`` vector) matches a non-overexposed train image above the null
  (best match > 99.999th pct of all non-best bright x dark similarities).
- banding:      max(row_band, col_band) robust-z vs clean-train reference > BAND_Z.
- colour cast:  sky_cast robust-z > CAST_Z (whole-frame tint).
- colour local: fraction of 8x8 blocks with |R-G| block-median above the train block
  99.9th pct >= OFFAXIS_AREA. Natural galaxy/sky colours lie on the yellow-blue axis (R~G),
  so green/magenta/cyan/red patches and hue-rotated galaxies leave it.
- blur:         sky_lap_ratio (MAD of sky Laplacian / MAD of sky pixels; white noise = 4.47,
  blur lowers it) below the clean-train BLUR_Q quantile. Blur is a continuous shift here,
  so the score is primary and the flag only marks "softer than 99% of clean train".
- alien:        1-nearest-neighbour in a general-purpose ImageNet ConvNeXt-T embedding,
  exemplars = annotated *dev* split only; flag when the nearest alien exemplar is closer
  than the nearest non-alien exemplar (margin > 0, no tuned threshold). The disjoint
  *eval* split of the annotations is used only to measure precision/recall.

"Verified" = backed by independent evidence (manual annotation, cross-image duplicate
match, or a constant frame). Everything else a detector raises is "suspected".
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from data.audit import ARTIFACTS_DIR, AUDIT_DIR, DATASET_DIR, compute_features, load_aligned, save_aligned
from eval.metrics import compute_classification_metrics
from model.device import select_device

ANNOTATIONS = ARTIFACTS_DIR / "annotations" / "train_extra_labels_2026-11-26.csv"
BLANK_STD = 5.0
BAND_Z = 8.0
CAST_Z = 8.0
BLUR_Q = 0.01
OFFAXIS_BLOCK_Q = 0.999
OFFAXIS_AREA = 0.01  # >= 10 of 1024 blocks (~640 px^2), larger than any star after block medians
DUP_NULL_Q = 0.99999
NEAR_DUP_SIM = 0.90  # data.cleaning grouping threshold
ALIEN_DEV_FRAC = 0.3
EMBED_MODEL = "convnext_tiny.fb_in1k"  # general-purpose ImageNet-1k weights


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold of a 1-D sample (maximises between-class variance)."""
    hist, edges = np.histogram(values, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return float(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def robust_z(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(x - median(ref)) / (1.4826 * MAD(ref))."""
    med = np.median(ref)
    return (np.asarray(x) - med) / (1.4826 * np.median(np.abs(ref - med)) + 1e-9)


def is_dev(ids: pd.Series) -> np.ndarray:
    """Deterministic, fold-independent dev membership (~30%) from a hash of the id."""
    return np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 1000 < ALIEN_DEV_FRAC * 1000 for i in ids])


def fit_reference(df: pd.DataFrame, chroma: np.ndarray) -> dict:
    """Fit all thresholds on train rows only."""
    tr = (df["split"] == "train").to_numpy()
    sky_thr = otsu(df.loc[tr, "sky_level"].to_numpy())
    clean = tr & (df["sky_level"].to_numpy() <= sky_thr) & (df["std_gray"].to_numpy() >= BLANK_STD)
    band = df[["row_band", "col_band"]].max(axis=1).to_numpy()
    return dict(
        n_train_reference=int(clean.sum()),
        blank_std=BLANK_STD,
        sky_level_otsu=sky_thr,
        band_ref=band[clean].tolist(),
        cast_ref=df.loc[clean, "sky_cast"].to_list(),
        blur_threshold=float(df.loc[clean, "sky_lap_ratio"].quantile(BLUR_Q)),
        offaxis_block_tau=float(np.quantile(np.abs(chroma[tr, ..., 0].astype(np.float32)), OFFAXIS_BLOCK_Q)),
    )


def score(df: pd.DataFrame, chroma: np.ndarray, ref: dict) -> pd.DataFrame:
    """Per-image corruption scores and flags (no labels used)."""
    out = df[["split", "id", "label"]].copy()
    band = df[["row_band", "col_band"]].max(axis=1).to_numpy()
    out["blank_flag"] = df["std_gray"] < ref["blank_std"]
    out["overexposed_score"] = df["sky_level"]
    out["overexposed_flag"] = df["sky_level"] > ref["sky_level_otsu"]
    out["banding_z"] = robust_z(band, np.array(ref["band_ref"]))
    out["banding_flag"] = out["banding_z"] > BAND_Z
    out["colour_cast_z"] = robust_z(df["sky_cast"], np.array(ref["cast_ref"]))
    out["colour_cast_flag"] = out["colour_cast_z"] > CAST_Z
    out["colour_offaxis_area"] = (np.abs(chroma[..., 0].astype(np.float32)) > ref["offaxis_block_tau"]).mean((1, 2))
    out["colour_local_flag"] = out["colour_offaxis_area"] >= OFFAXIS_AREA
    out["blur_score"] = df["sky_lap_ratio"]
    out["blur_flag"] = out["blur_score"] < ref["blur_threshold"]
    return out


def match_overexposed(df: pd.DataFrame, ring: np.ndarray, flags: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Best border-ring match of each overexposed train image among normal-exposure train images."""
    tr = (df["split"] == "train").to_numpy()
    bright = np.where(tr & flags["overexposed_flag"].to_numpy() & ~flags["blank_flag"].to_numpy())[0]
    dark = np.where(tr & ~flags["overexposed_flag"].to_numpy() & ~flags["blank_flag"].to_numpy())[0]
    v = ring.astype(np.float32) / np.sqrt(ring.shape[1])
    sim = v[bright] @ v[dark].T
    best = sim.argmax(1)
    best_sim = sim[np.arange(len(bright)), best]
    sim[np.arange(len(bright)), best] = np.nan
    null_thr = float(np.nanquantile(sim, DUP_NULL_Q))
    m = pd.DataFrame({
        "id": df["id"].to_numpy()[bright], "label": df["label"].to_numpy()[bright],
        "matched_id": df["id"].to_numpy()[dark[best]], "matched_label": df["label"].to_numpy()[dark[best]],
        "border_sim": best_sim,
    })
    m["verified"] = m["border_sim"] > null_thr
    return m, null_thr


def near_duplicates(df: pd.DataFrame, ring: np.ndarray, keep: np.ndarray, thr: float = NEAR_DUP_SIM) -> pd.DataFrame:
    """Train pairs with border-ring similarity > ``thr`` among ``keep`` rows."""
    idx = np.where(keep)[0]
    v = ring[idx].astype(np.float32) / np.sqrt(ring.shape[1])
    s = v @ v.T
    i, j = np.where(np.triu(s > thr, 1))
    ids, lab = df["id"].to_numpy(), df["label"].to_numpy()
    return pd.DataFrame({"id_a": ids[idx[i]], "label_a": lab[idx[i]], "id_b": ids[idx[j]],
                         "label_b": lab[idx[j]], "border_sim": s[i, j]}).assign(label_conflict=lambda d: d.label_a != d.label_b)


@torch.no_grad()
def embed(df: pd.DataFrame, model_name: str = EMBED_MODEL, root: Path = DATASET_DIR, out_dir: Path = AUDIT_DIR,
          batch: int = 64, force: bool = False, transform=None, tag: str = "") -> np.ndarray:
    """L2-normalised pooled embeddings of a general-purpose timm model at native 256 px, cached by image id.

    ``transform`` maps each HxWx3 uint8 image to an HxWx3 array in [0, 255] (e.g. a blurred or rotated view);
    ``tag`` distinguishes its cache file.
    """
    cache = out_dir / f"embed_{model_name}{tag}.npz"
    if cache.exists() and not force:
        return load_aligned(cache, df["id"])
    import timm

    dev = select_device()
    model = timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(dev)
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    feats = []
    paths = [root / s / f"{i}.png" for s, i in zip(df["split"], df["id"], strict=True)]
    for k in range(0, len(paths), batch):
        imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths[k : k + batch]]
        arr = np.stack([transform(a) for a in imgs] if transform else imgs).astype(np.float32)
        x = torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).div(255)
        feats.append(torch.nn.functional.normalize(model((x - mean) / std), dim=1).cpu().numpy())
    out = np.concatenate(feats).astype(np.float32)
    save_aligned(cache, df["id"], out)
    return out


def alien_margin(emb: np.ndarray, ref_mask: np.ndarray, ref_alien: np.ndarray) -> np.ndarray:
    """max cos-sim to alien exemplars minus max cos-sim to non-alien exemplars (self excluded)."""
    ref = np.where(ref_mask)[0]
    sim = emb @ emb[ref].T
    sim[ref, np.arange(len(ref))] = -np.inf  # leave-one-out for exemplars scored against themselves
    a = ref_alien[ref]
    return sim[:, a].max(1) - sim[:, ~a].max(1)


def binary_report(y: np.ndarray, pred: np.ndarray) -> dict:
    """Precision/recall/F1 + confusion counts for a binary detector."""
    m = compute_classification_metrics(y.astype(int), pred.astype(int), num_classes=2)
    tn, fp, fn, tp = np.asarray(m["confusion_matrix"]).ravel()
    return dict(n=int(len(y)), positives=int(y.sum()), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)), f1=m["per_class_f1"]["1"])


def run(out_dir: Path = AUDIT_DIR, annotations: Path = ANNOTATIONS, force: bool = False) -> dict:
    """Score every image, verify what can be verified, and write the audit outputs."""
    data = compute_features(out_dir=out_dir, force=force)
    df, chroma, ring = data["features"], data["chroma"], data["ring"]
    ref = fit_reference(df, chroma)
    flags = score(df, chroma, ref)
    tr = (df["split"] == "train").to_numpy()

    ov, dup_null = match_overexposed(df, ring, flags)
    flags["overexposed_dup_verified"] = flags["id"].isin(ov.loc[ov["verified"], "id"])

    ann = pd.read_csv(annotations, keep_default_na=False).set_index("id")["extra_labels"]
    alien_true = df["id"].map(ann).fillna("").str.contains("alien").to_numpy()
    dev = tr & is_dev(df["id"])
    emb = embed(df, out_dir=out_dir, force=force)
    flags["alien_margin"] = alien_margin(emb, dev, alien_true)
    flags["alien_flag"] = flags["alien_margin"] > 0
    flags["alien_annotated"] = tr & alien_true
    flags["annotation_split"] = np.where(~tr, "", np.where(dev, "dev", "eval"))
    ev = tr & ~dev
    alien_eval = binary_report(alien_true[ev], flags["alien_flag"].to_numpy()[ev])  # vs raw manual annotations only
    # detector positives without an annotation: candidates for teammate confirmation, never counted as positives
    cand = flags.loc[tr & flags["alien_flag"].to_numpy() & ~alien_true, ["id", "label", "annotation_split", "alien_margin"]]
    cand = cand.assign(status="candidate: visual inspection says alien; pending independent teammate confirmation")

    verified_cols = {"blank": "blank_flag", "overexposed_duplicate": "overexposed_dup_verified", "alien": "alien_annotated"}
    suspected_cols = {"overexposed": "overexposed_flag", "alien": "alien_flag", "banding": "banding_flag",
                      "colour_cast": "colour_cast_flag", "colour_local": "colour_local_flag", "blur": "blur_flag"}
    tags = lambda cols: flags[list(cols.values())].apply(lambda r: ";".join(k for k, c in cols.items() if r[c]), axis=1)
    flags["verified"] = tags(verified_cols)
    flags["suspected"] = tags(suspected_cols)

    keep = tr & ~alien_true & ~flags["overexposed_flag"].to_numpy() & ~flags["blank_flag"].to_numpy()
    nd = near_duplicates(df, ring, keep)

    thresholds = {k: v for k, v in ref.items() if not k.endswith("_ref")} | dict(
        band_z=BAND_Z, cast_z=CAST_Z, blur_q=BLUR_Q, offaxis_area=OFFAXIS_AREA, offaxis_block_q=OFFAXIS_BLOCK_Q,
        dup_null_q=DUP_NULL_Q, dup_null_threshold=dup_null, near_dup_sim=NEAR_DUP_SIM,
        alien_rule="1-NN margin > 0", alien_dev_frac=ALIEN_DEV_FRAC, embed_model=EMBED_MODEL,
        annotations_sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),
    )
    summary = dict(thresholds=thresholds, alien_eval_vs_raw_annotations=alien_eval, alien_candidates=cand["id"].tolist(),
                   alien_dev_exemplars=dict(alien=int((dev & alien_true).sum()), non_alien=int((dev & ~alien_true).sum())))
    out_dir.mkdir(parents=True, exist_ok=True)
    flags.to_csv(out_dir / "artifact_flags.csv", index=False)
    ov.to_csv(out_dir / "overexposed_matches.csv", index=False)
    nd.to_csv(out_dir / "near_duplicates.csv", index=False)
    cand.to_csv(out_dir / "alien_candidates.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    return dict(flags=flags, overexposed=ov, near_duplicates=nd, alien_candidates=cand, summary=summary, features=df, chroma=chroma)


def main() -> None:
    """CLI: ``uv run detect-artifacts``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute cached features and embeddings")
    res = run(force=ap.parse_args().force)
    print(json.dumps(res["summary"], indent=2, default=float))


if __name__ == "__main__":
    main()
