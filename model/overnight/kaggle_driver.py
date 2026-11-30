"""Push and monitor multi-GPU 2xT4 Kaggle kernels for full-res hedged 5-fold CV."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from model.overnight import REPO_ROOT
from model.overnight.backbones import FULLRES_BACKBONE_ORDER, get_backbone_spec
from model.overnight.run_fullres_hedged import FULLRES_OUT_ROOT, stitch_backbone_local

DEFAULT_KAGGLE_USER = "pietrocarrucciu"
DEFAULT_COMPETITION = "an2dl2627"
DEFAULT_DATASET_SLUG = "spaghetti-an2dl2627-dataset"
DEFAULT_OFFLINE_DATASET_SLUG = "spaghetti-offline-weights"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"

_KERNEL_SHORT_SLUGS = {
    "convnext_large_320": "convnext320",
    "dinov2_vitl14_336": "dinov2",
    "eva02_large_336": "eva02",
    "swin_large_384": "swin",
    "convnextv2_large_320": "convnextv2",
}


def _log(msg: str, log_path: Path) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _backbone_done_locally(backbone_key: str, out_root: Path = FULLRES_OUT_ROOT) -> bool:
    edir = out_root / f"{backbone_key}__ce__hedged_gamma"
    req = (
        edir / "oof_metrics.json",
        edir / "oof_clean_probs.npy",
        edir / "oof_clean_logits.npy",
        edir / "oof_overexposed_probs.npy",
        edir / "oof_overexposed_restored_probs.npy",
        edir / "test_probs.npy",
        edir / "test_logits.npy",
        edir / "test_probs_condrestore.npy",
        edir / "test_logits_condrestore.npy",
    )
    return all(p.exists() for p in req)


def _fold_done_locally(backbone_key: str, fold: int, out_root: Path = FULLRES_OUT_ROOT) -> bool:
    edir = out_root / f"{backbone_key}__ce__hedged_gamma"
    fdir = edir / f"fold{fold}"
    req = (
        fdir / "metrics.json",
        fdir / "val_clean_probs_tta8.npy",
        fdir / "val_clean_logits_tta8.npy",
        fdir / "val_overexposed_probs_tta8.npy",
        fdir / "val_overexposed_restored_probs_tta8.npy",
        edir / f"fold{fold}_test_probs.npy",
        edir / f"fold{fold}_test_logits.npy",
        edir / f"fold{fold}_test_probs_condrestore.npy",
        edir / f"fold{fold}_test_logits_condrestore.npy",
    )
    return all(p.exists() for p in req)


def _kernel_slug(backbone_key: str, username: str = DEFAULT_KAGGLE_USER) -> tuple[str, str]:
    short = _KERNEL_SHORT_SLUGS.get(backbone_key, re.sub(r"[^a-z0-9]+", "-", backbone_key.lower()).strip("-"))
    title = f"spaghetti-fullres-{short}"
    return f"{username}/{title}", title


def _build_kaggle_bundle(tar_path: Path) -> Path:
    include_paths = [
        REPO_ROOT / "data",
        REPO_ROOT / "eval",
        REPO_ROOT / "model",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "artifacts" / "dataset" / "clean_folds.csv",
        REPO_ROOT / "artifacts" / "dataset" / "dropped_samples.csv",
        REPO_ROOT / "artifacts" / "dataset" / "overexposed_folds.csv",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for src in include_paths:
            if not src.exists():
                raise FileNotFoundError(f"Required Kaggle bundle path missing: {src}")
            if src.is_dir():
                for item in sorted(src.rglob("*")):
                    if not item.is_file():
                        continue
                    if "__pycache__" in item.parts or "gallery" in item.parts or item.suffix in (".pyc", ".pyo"):
                        continue
                    tf.add(item, arcname=str(item.relative_to(REPO_ROOT)), recursive=False)
            else:
                tf.add(src, arcname=str(src.relative_to(REPO_ROOT)), recursive=False)
    return tar_path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_kaggle_main_py(
    backbone_key: str,
    bundle_b64: str,
    competition: str = DEFAULT_COMPETITION,
    infer_batch_size: int = 64,
    num_workers: int = 2,
    expected_clean_sha: str = "",
    expected_ov_sha: str = "",
) -> str:
    """Render a self-contained Kaggle worker script supporting 2xT4 parallel folds."""
    if not expected_clean_sha:
        expected_clean_sha = _sha256_file(REPO_ROOT / "artifacts" / "dataset" / "clean_folds.csv")
    if not expected_ov_sha:
        expected_ov_sha = _sha256_file(REPO_ROOT / "artifacts" / "dataset" / "overexposed_folds.csv")
    return f'''"""Auto-generated Kaggle full-res hedged worker for {backbone_key}."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

BACKBONE_KEY = {backbone_key!r}
COMPETITION = {competition!r}
INFER_BATCH_SIZE = {int(infer_batch_size)}
NUM_WORKERS = {int(num_workers)}
EXPECTED_CLEAN_SHA = {expected_clean_sha!r}
EXPECTED_OV_SHA = {expected_ov_sha!r}
WORK_DIR = Path("/tmp/kg_work")
HF_CACHE_DIR = Path("/tmp/kg_hf_cache")
BUNDLE_B64 = """{bundle_b64}"""


def _extract_code() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(BUNDLE_B64.encode("ascii"))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(WORK_DIR)
    print(f"[setup] Extracted code+splits into {{WORK_DIR}}", flush=True)


def _link_dataset() -> None:
    ds_dir = WORK_DIR / "artifacts" / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    input_root = Path("/kaggle/input")

    comp_dir = None
    if input_root.exists():
        for hit in sorted(input_root.rglob("train_00000.png")):
            if hit.parent.name == "train":
                cand = hit.parent.parent
                if (cand / "test" / "test_00000.png").is_file():
                    comp_dir = cand
                    break

    if comp_dir is not None:
        for name in ("train", "test", "train.csv", "sample_submission.csv"):
            src = comp_dir / name
            dst = ds_dir / name
            if not src.exists():
                raise FileNotFoundError(f"Missing competition input {{src}}")
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            elif dst.is_dir():
                shutil.rmtree(dst)
            dst.symlink_to(src)
        print(f"[setup] Linked competition data from {{comp_dir}}", flush=True)
    else:
        zips = sorted(input_root.rglob("*.zip")) if input_root.exists() else []
        if zips:
            print(f"[setup] Extracting dataset zip {{zips[0]}}...", flush=True)
            with zipfile.ZipFile(zips[0], "r") as zf:
                zf.extractall(WORK_DIR / "artifacts")
            # Re-apply exact clean/overexposed splits on top of zip extraction
            _extract_code()
        else:
            listing = []
            if input_root.exists():
                for p in sorted(input_root.rglob("*")):
                    if len(p.relative_to(input_root).parts) <= 3:
                        listing.append(str(p))
                    if len(listing) >= 60:
                        break
            print("[setup] /kaggle/input listing (depth<=3):", listing, flush=True)
            raise FileNotFoundError(f"Could not locate competition data or zip for {{COMPETITION}} under /kaggle/input")

    assert (ds_dir / "train" / "train_04327.png").exists()
    assert (ds_dir / "test" / "test_14735.png").exists()
    assert (ds_dir / "clean_folds.csv").is_file()
    assert (ds_dir / "overexposed_folds.csv").is_file()


def _verify_splits() -> None:
    ds_dir = WORK_DIR / "artifacts" / "dataset"
    clean_p = ds_dir / "clean_folds.csv"
    ov_p = ds_dir / "overexposed_folds.csv"

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    c0, o0 = sha(clean_p), sha(ov_p)
    assert c0 == EXPECTED_CLEAN_SHA, f"clean_folds.csv hash mismatch before ensure_splits: {{c0}} != {{EXPECTED_CLEAN_SHA}}"
    assert o0 == EXPECTED_OV_SHA, f"overexposed_folds.csv hash mismatch before ensure_splits: {{o0}} != {{EXPECTED_OV_SHA}}"
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))
    os.chdir(WORK_DIR)
    from model.overnight.splits import ensure_splits

    clean_df, ov_df = ensure_splits()
    c1, o1 = sha(clean_p), sha(ov_p)
    assert c1 == EXPECTED_CLEAN_SHA, f"clean_folds.csv mutated by ensure_splits: {{c1}} != {{EXPECTED_CLEAN_SHA}}"
    assert o1 == EXPECTED_OV_SHA, f"overexposed_folds.csv mutated by ensure_splits: {{o1}} != {{EXPECTED_OV_SHA}}"
    clean_counts = {{int(k): int(v) for k, v in sorted(clean_df["fold"].value_counts().to_dict().items())}}
    ov_counts = {{int(k): int(v) for k, v in sorted(ov_df["matched_fold"].value_counts().to_dict().items())}}
    print(f"SPLITS_VERIFIED clean_counts={{clean_counts}} ov_counts={{ov_counts}}", flush=True)


def _setup_offline_cache() -> None:
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    input_root = Path("/kaggle/input")
    hits = sorted(input_root.rglob("offline_bundle.tar.bin")) if input_root.exists() else []
    if not hits:
        raise FileNotFoundError("Could not locate offline_bundle.tar.bin under /kaggle/input")
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(hits[0], "r:") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(HF_CACHE_DIR, filter="fully_trusted")
        else:
            tf.extractall(HF_CACHE_DIR)
    print(f"[setup] Extracted offline cache from {{hits[0]}} into {{HF_CACHE_DIR}}", flush=True)


def _ensure_deps() -> None:
    need_timm = False
    try:
        import timm
        parts = tuple(int(p) for p in timm.__version__.split(".")[:3] if p.isdigit())
        if parts < (1, 0, 31):
            need_timm = True
    except Exception:
        need_timm = True
    if need_timm:
        wheels_dir = HF_CACHE_DIR / "wheels"
        if not wheels_dir.exists():
            raise FileNotFoundError(f"Offline wheels directory missing: {{wheels_dir}}")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-index",
                "--no-deps",
                "--find-links",
                str(wheels_dir),
                "timm",
            ]
        )

    import torch
    import timm
    if shutil.which("nvidia-smi"):
        try:
            print("[env]", subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip(), flush=True)
        except Exception as exc:
            print(f"[env] nvidia-smi skipped: {{exc}}", flush=True)
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(
        f"[env] torch={{torch.__version__}} cuda_avail={{torch.cuda.is_available()}} "
        f"gpus={{n_gpus}} devices={{gpu_names}} timm={{timm.__version__}}",
        flush=True,
    )
    if n_gpus == 0:
        raise RuntimeError(
            "NO_KAGGLE_GPU: Kaggle allocated 0 CUDA devices despite enable_gpu=True "
            "(likely requires Kaggle account phone verification or GPU quota)."
        )


def _base_env(gpu_id: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(WORK_DIR)
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env


def _stream_proc(tag: str, cmd: list[str], env: dict[str, str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        cmd,
        cwd=str(WORK_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )


def _pump(tag: str, proc: subprocess.Popen[str]) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{{tag}}] {{line}}", end="", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _extract_code()
    _link_dataset()
    _verify_splits()
    _setup_offline_cache()
    _ensure_deps()

    import torch

    n_gpus = torch.cuda.device_count()
    subprocess.check_call(
        [sys.executable, "-u", "-m", "model.overnight.run_fullres_hedged", "--cache-models", "--backbones", BACKBONE_KEY],
        cwd=str(WORK_DIR),
        env=_base_env(),
    )

    if n_gpus >= 2:
        p0 = _stream_proc(
            "gpu0",
            [
                sys.executable, "-u", "-m", "model.overnight.run_fullres_hedged",
                "--run-local-backbone", "--backbone", BACKBONE_KEY,
                "--folds", "0", "2", "4",
                "--num-workers", str(NUM_WORKERS),
                "--infer-batch-size", str(INFER_BATCH_SIZE),
            ],
            env=_base_env("0"),
        )
        p1 = _stream_proc(
            "gpu1",
            [
                sys.executable, "-u", "-m", "model.overnight.run_fullres_hedged",
                "--run-local-backbone", "--backbone", BACKBONE_KEY,
                "--folds", "1", "3",
                "--num-workers", str(NUM_WORKERS),
                "--infer-batch-size", str(INFER_BATCH_SIZE),
            ],
            env=_base_env("1"),
        )
        t_a = threading.Thread(target=_pump, args=("gpu0", p0), daemon=True)
        t_b = threading.Thread(target=_pump, args=("gpu1", p1), daemon=True)
        t_a.start()
        t_b.start()
        while True:
            rc0 = p0.poll()
            rc1 = p1.poll()
            if rc0 is not None and rc0 != 0:
                p1.terminate()
                break
            if rc1 is not None and rc1 != 0:
                p0.terminate()
                break
            if rc0 is not None and rc1 is not None:
                break
            time.sleep(2.0)
        rc0 = p0.wait()
        rc1 = p1.wait()
        t_a.join(timeout=5)
        t_b.join(timeout=5)
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Dual-GPU workers failed: rc0={{rc0}}, rc1={{rc1}}")
    else:
        subprocess.check_call(
            [
                sys.executable, "-u", "-m", "model.overnight.run_fullres_hedged",
                "--run-local-backbone", "--backbone", BACKBONE_KEY,
                "--folds", "0", "1", "2", "3", "4",
                "--num-workers", str(NUM_WORKERS),
                "--infer-batch-size", str(INFER_BATCH_SIZE),
            ],
            cwd=str(WORK_DIR),
            env=_base_env("0" if n_gpus == 1 else None),
        )

    subprocess.check_call(
        [sys.executable, "-u", "-m", "model.overnight.run_fullres_hedged", "--stitch-local", "--backbone", BACKBONE_KEY],
        cwd=str(WORK_DIR),
        env=_base_env(),
    )

    exp_dir = WORK_DIR / "artifacts" / "overnight_291126" / f"{{BACKBONE_KEY}}__ce__hedged_gamma"
    assert (exp_dir / "oof_metrics.json").is_file()
    out_tar = Path("/kaggle/working") / f"sync_{{BACKBONE_KEY}}.tar.gz"
    tmp_tar = Path("/kaggle/working") / f"sync_{{BACKBONE_KEY}}.tmp.tar.gz"
    out_base = WORK_DIR / "artifacts" / "overnight_291126"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for fpath in sorted(exp_dir.rglob("*")):
            if not fpath.is_file() or fpath.suffix == ".pt" or ".tmp" in fpath.name:
                continue
            tf.add(fpath, arcname=str(fpath.relative_to(out_base)))
    tmp_tar.replace(out_tar)
    shutil.copy2(exp_dir / "oof_metrics.json", Path("/kaggle/working") / f"oof_metrics_{{BACKBONE_KEY}}.json")

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    shutil.rmtree(HF_CACHE_DIR, ignore_errors=True)
    print(f"[done] Packed {{out_tar}} ({{out_tar.stat().st_size / 1e6:.2f}} MB) in {{(time.perf_counter()-t0)/60:.1f}}m", flush=True)


if __name__ == "__main__":
    main()
'''


def _parse_kernel_status(text: str) -> str:
    upper = text.upper()
    for state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED", "RUNNING", "QUEUED"):
        if state in upper:
            return state
    return "UNKNOWN"


def _run_kaggle(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["kaggle", *args],
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout,
    )


def _is_concurrency_refusal(text: str) -> bool:
    low = text.lower()
    markers = ("maximum", "concurrent", "limit", "active", "already running", "quota")
    return any(m in low for m in markers)


def _push_succeeded(res: subprocess.CompletedProcess[str], combined: str) -> bool:
    return res.returncode == 0 and "kernel push error" not in combined.lower()


def _create_and_wait_kaggle_dataset(
    username: str,
    slug: str,
    stage_payload_fn: Callable[[Path], str],
    log_path: Path | None = None,
) -> str:
    """Ensure a private Kaggle Dataset exists and wait until Kaggle reports it ready."""
    ref = f"{username}/{slug}"
    st = _run_kaggle(["datasets", "status", ref], timeout=60)
    st_text = ((st.stdout or "") + "\n" + (st.stderr or "")).strip()
    if st.returncode == 0 and "ready" in st_text.lower():
        if log_path:
            _log(f"Kaggle dataset {ref} already ready.", log_path)
        return ref

    if "pending" not in st_text.lower():
        with tempfile.TemporaryDirectory(prefix="kg_ds_") as tmp:
            stage = Path(tmp)
            meta = {"title": slug, "id": ref, "licenses": [{"name": "other"}]}
            (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            desc = stage_payload_fn(stage)
            if log_path:
                _log(f"Creating private Kaggle dataset {ref} ({desc})...", log_path)
            res = _run_kaggle(["datasets", "create", "-p", str(stage)], timeout=1800)
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            if log_path:
                _log(f"kaggle datasets create: {combined}", log_path)
            if res.returncode != 0 and "already exists" not in combined.lower() and "409" not in combined:
                raise RuntimeError(f"kaggle datasets create failed for {ref}:\n{combined}")

    t0 = time.perf_counter()
    last_logged = ""
    while time.perf_counter() - t0 < 900:
        cur = _run_kaggle(["datasets", "status", ref], timeout=60)
        cur_text = ((cur.stdout or "") + "\n" + (cur.stderr or "")).strip()
        low = cur_text.lower()
        if cur_text != last_logged:
            last_logged = cur_text
            if log_path:
                _log(f"Dataset {ref} status: {cur_text}", log_path)
        if cur.returncode == 0 and "ready" in low:
            return ref
        if cur.returncode == 0 and "error" in low:
            raise RuntimeError(f"Kaggle dataset {ref} processing failed: {cur_text}")
        time.sleep(15)

    raise TimeoutError(f"Timed out waiting for Kaggle dataset {ref} to become ready (last: {last_logged})")


def ensure_kaggle_dataset(
    username: str = DEFAULT_KAGGLE_USER,
    dataset_slug: str = DEFAULT_DATASET_SLUG,
    log_path: Path | None = None,
) -> str:
    """Create a private Kaggle Dataset from ``artifacts/dataset.zip`` if not already ready."""
    zip_path = REPO_ROOT / "artifacts" / "dataset.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}; cannot verify or create dataset {username}/{dataset_slug}.")

    def _stage(stage: Path) -> str:
        (stage / "dataset.zip").symlink_to(zip_path)
        return f"{zip_path.stat().st_size / 1e9:.2f} GB"

    return _create_and_wait_kaggle_dataset(username, dataset_slug, _stage, log_path=log_path)


def build_offline_bundle(backbones: tuple[str, ...], out_tar: Path) -> Path:
    """Bundle ``timm==1.0.31`` wheel and HF caches for ``backbones``, verify offline, and tar."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kg_offline_") as tmp:
        hf_dir = Path(tmp) / "hf_cache"
        hf_hub = hf_dir / "hub"
        blobs_dir = hf_hub / "blobs"
        wheels_dir = hf_dir / "wheels"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        wheels_dir.mkdir(parents=True, exist_ok=True)

        # 1. Pure-Python timm==1.0.31 wheel
        dl_res = subprocess.run(
            ["uvx", "--from", "pip", "pip", "download", "--no-deps", "--only-binary=:all:", "timm==1.0.31", "-d", str(wheels_dir)],
            text=True,
            capture_output=True,
            check=False,
            timeout=180,
        )
        if dl_res.returncode != 0 or not list(wheels_dir.glob("timm-*.whl")):
            raise RuntimeError(f"Failed downloading timm==1.0.31 wheel:\n{dl_res.stdout}\n{dl_res.stderr}")

        # 2. Reuse local HF cache where present, else download missing backbones
        local_hub = REPO_ROOT / "artifacts" / "hf_cache" / "hub"
        missing_bkeys: list[str] = []
        for bkey in backbones:
            spec = get_backbone_spec(bkey)
            repo_dir_name = f"models--timm--{spec.timm_name}"
            src_model = local_hub / repo_dir_name
            dst_model = hf_hub / repo_dir_name
            if src_model.exists():
                shutil.copytree(src_model, dst_model, symlinks=True)
                copied_blobs = 0
                for item in src_model.rglob("*"):
                    if item.is_symlink():
                        target = item.resolve()
                        if target.is_file():
                            dst_blob = blobs_dir / target.name
                            if not dst_blob.exists():
                                shutil.copy2(target, dst_blob)
                                copied_blobs += 1
                if copied_blobs == 0:
                    missing_bkeys.append(bkey)
            else:
                missing_bkeys.append(bkey)

        if missing_bkeys:
            dl_env = os.environ.copy()
            dl_env["HF_HOME"] = str(hf_dir)
            dl_env.pop("HF_HUB_OFFLINE", None)
            dl_env["PYTHONPATH"] = str(REPO_ROOT)
            dl_script = (
                "from model.overnight.backbones import build_backbone\n"
                f"for k in {missing_bkeys!r}:\n"
                "    print('[offline-dl] fetching', k, flush=True)\n"
                "    m, _, _ = build_backbone(k, pretrained=True, grad_checkpointing=False)\n"
                "    del m\n"
            )
            subprocess.check_call([sys.executable, "-c", dl_script], cwd=str(REPO_ROOT), env=dl_env, timeout=600)

        shutil.rmtree(hf_hub / ".locks", ignore_errors=True)

        # 3. Verify 100% offline loading locally with HF_HUB_OFFLINE=1
        off_env = os.environ.copy()
        off_env["HF_HOME"] = str(hf_dir)
        off_env["HF_HUB_OFFLINE"] = "1"
        off_env["TRANSFORMERS_OFFLINE"] = "1"
        off_env["PYTHONPATH"] = str(REPO_ROOT)
        verify_script = (
            "from model.overnight.backbones import build_backbone\n"
            f"for k in {tuple(backbones)!r}:\n"
            "    m, _, _ = build_backbone(k, pretrained=True, grad_checkpointing=False)\n"
            "    print('[offline-verify] OK:', k, flush=True)\n"
            "    del m\n"
        )
        subprocess.check_call([sys.executable, "-c", verify_script], cwd=str(REPO_ROOT), env=off_env, timeout=300)

        tmp_tar = out_tar.with_suffix(".tmp")
        with tarfile.open(tmp_tar, "w", dereference=False) as tf:
            tf.add(hf_hub, arcname="hub")
            tf.add(wheels_dir, arcname="wheels")
        tmp_tar.replace(out_tar)
    return out_tar


def ensure_kaggle_offline_dataset(
    backbones: tuple[str, ...],
    username: str = DEFAULT_KAGGLE_USER,
    offline_slug: str = DEFAULT_OFFLINE_DATASET_SLUG,
    log_path: Path | None = None,
) -> str:
    """Build, locally verify, and upload a private Kaggle dataset of wheels + HF weights."""

    def _stage(stage: Path) -> str:
        bundle_path = build_offline_bundle(backbones=backbones, out_tar=stage / "offline_bundle.tar.bin")
        return f"{bundle_path.stat().st_size / 1e9:.2f} GB, backbones={list(backbones)}"

    return _create_and_wait_kaggle_dataset(username, offline_slug, _stage, log_path=log_path)


def stage_kaggle_kernel(
    backbone_key: str,
    stage_root: Path,
    dataset_refs: list[str] | tuple[str, ...] = (
        f"{DEFAULT_KAGGLE_USER}/{DEFAULT_DATASET_SLUG}",
        f"{DEFAULT_KAGGLE_USER}/{DEFAULT_OFFLINE_DATASET_SLUG}",
    ),
    username: str = DEFAULT_KAGGLE_USER,
    competition: str = DEFAULT_COMPETITION,
    infer_batch_size: int = 64,
    num_workers: int = 2,
) -> tuple[Path, str]:
    """Create Kaggle kernel script + metadata directory for ``backbone_key``."""
    slug, title = _kernel_slug(backbone_key, username=username)
    kdir = stage_root / title
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kg_bundle_") as tmp:
        tar_path = _build_kaggle_bundle(Path(tmp) / "bundle.tar.gz")
        b64 = base64.b64encode(tar_path.read_bytes()).decode("ascii")

    main_src = generate_kaggle_main_py(
        backbone_key=backbone_key,
        bundle_b64=b64,
        competition=competition,
        infer_batch_size=infer_batch_size,
        num_workers=num_workers,
        expected_clean_sha=_sha256_file(REPO_ROOT / "artifacts" / "dataset" / "clean_folds.csv"),
        expected_ov_sha=_sha256_file(REPO_ROOT / "artifacts" / "dataset" / "overexposed_folds.csv"),
    )
    (kdir / "main.py").write_text(main_src, encoding="utf-8")

    meta = {
        "id": slug,
        "title": title,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": list(dataset_refs),
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return kdir, slug


def run_kaggle_backbones(
    backbones: tuple[str, ...],
    accelerator: str = DEFAULT_ACCELERATOR,
    username: str = DEFAULT_KAGGLE_USER,
    competition: str = DEFAULT_COMPETITION,
    dataset_slug: str = DEFAULT_DATASET_SLUG,
    offline_dataset_slug: str = DEFAULT_OFFLINE_DATASET_SLUG,
    infer_batch_size: int = 64,
    num_workers: int = 2,
    poll_interval: int = 60,
    max_hours: float = 11.5,
    max_concurrent: int = 1,
    force: bool = False,
) -> dict[str, dict]:
    """Push Kaggle GPU kernels for pending backbones, poll status, and sync outputs locally."""
    FULLRES_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = FULLRES_OUT_ROOT / "kaggle_driver.log"
    stage_root = FULLRES_OUT_ROOT / "_kaggle_stage"

    pending: list[str] = []
    for bkey in backbones:
        if not force and _backbone_done_locally(bkey):
            _log(f"[local] {bkey} already complete; skipping.", log_path)
            continue
        if not force and all(_fold_done_locally(bkey, f) for f in range(5)):
            _log(f"[local] {bkey} folds 0..4 complete locally; stitching locally.", log_path)
            stitch_backbone_local(bkey)
            continue
        pending.append(bkey)

    if not pending:
        _log("All requested Kaggle backbones already complete locally.", log_path)
        return {}

    dataset_ref = ensure_kaggle_dataset(username=username, dataset_slug=dataset_slug, log_path=log_path)
    offline_ref = ensure_kaggle_offline_dataset(
        backbones=tuple(pending),
        username=username,
        offline_slug=offline_dataset_slug,
        log_path=log_path,
    )
    dataset_refs = [dataset_ref, offline_ref]

    staged: dict[str, tuple[Path, str]] = {}
    for bkey in pending:
        kdir, slug = stage_kaggle_kernel(
            backbone_key=bkey,
            stage_root=stage_root,
            dataset_refs=dataset_refs,
            username=username,
            competition=competition,
            infer_batch_size=infer_batch_size,
            num_workers=num_workers,
        )
        staged[bkey] = (kdir, slug)
        _log(f"Staged {bkey} -> {slug} ({(kdir / 'main.py').stat().st_size / 1e3:.1f} KB, ds={dataset_refs})", log_path)

    conc_limit = max(1, int(max_concurrent))
    active: dict[str, str] = {}
    deferred: list[str] = []
    for bkey in pending:
        if len(active) >= conc_limit:
            deferred.append(bkey)
            _log(f"Deferred {bkey} (max_concurrent={conc_limit} active slots filled).", log_path)
            continue
        kdir, slug = staged[bkey]
        res = _run_kaggle(["kernels", "push", "-p", str(kdir), "--accelerator", accelerator], timeout=180)
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        if _push_succeeded(res, combined):
            active[bkey] = slug
            _log(f"Pushed {bkey} ({slug}, {accelerator}): {combined}", log_path)
        elif active and _is_concurrency_refusal(combined):
            deferred.append(bkey)
            _log(f"Deferred {bkey} after concurrent kernel refusal: {combined}", log_path)
        else:
            raise RuntimeError(f"kaggle kernels push failed for {bkey} ({slug}):\n{combined}")

    results: dict[str, dict] = {}
    errors: list[str] = []
    t_start = time.perf_counter()
    last_states: dict[str, str] = {}

    while active or deferred:
        while deferred and len(active) < conc_limit:
            bkey = deferred.pop(0)
            kdir, slug = staged[bkey]
            res = _run_kaggle(["kernels", "push", "-p", str(kdir), "--accelerator", accelerator], timeout=180)
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            if not _push_succeeded(res, combined):
                raise RuntimeError(f"Deferred kaggle kernels push failed for {bkey} ({slug}):\n{combined}")
            active[bkey] = slug
            _log(f"Pushed deferred {bkey} ({slug}, {accelerator}): {combined}", log_path)

        elapsed_h = (time.perf_counter() - t_start) / 3600.0
        if elapsed_h >= max_hours:
            raise TimeoutError(f"Kaggle driver exceeded max_hours={max_hours:.1f}h with active={active}")

        finished_now: list[str] = []
        for bkey, slug in list(active.items()):
            st_res = _run_kaggle(["kernels", "status", slug], timeout=60)
            st_text = ((st_res.stdout or "") + "\n" + (st_res.stderr or "")).strip()
            state = _parse_kernel_status(st_text)
            if last_states.get(bkey) != state:
                last_states[bkey] = state
                _log(f"Status {bkey} ({slug}): {state} | {st_text}", log_path)

            if state == "COMPLETE":
                dl_dir = stage_root / f"dl_{bkey}"
                if dl_dir.exists():
                    shutil.rmtree(dl_dir)
                dl_dir.mkdir(parents=True, exist_ok=True)
                dl_res = _run_kaggle(["kernels", "output", slug, "-p", str(dl_dir), "--force"], timeout=600)
                if dl_res.returncode != 0:
                    raise RuntimeError(
                        f"Failed downloading Kaggle output for {bkey} ({slug}):\n{dl_res.stdout}\n{dl_res.stderr}"
                    )
                tar_hits = list(dl_dir.rglob(f"sync_{bkey}.tar.gz"))
                if not tar_hits:
                    raise FileNotFoundError(f"Missing sync_{bkey}.tar.gz in Kaggle output dir {dl_dir}")
                with tarfile.open(tar_hits[0], "r:gz") as tf:
                    tf.extractall(FULLRES_OUT_ROOT)
                if not _backbone_done_locally(bkey):
                    stitch_backbone_local(bkey)
                if not _backbone_done_locally(bkey):
                    raise RuntimeError(f"Extracted Kaggle archive for {bkey} missing required OOF/test arrays.")
                oof = json.loads((FULLRES_OUT_ROOT / f"{bkey}__ce__hedged_gamma" / "oof_metrics.json").read_text())
                results[bkey] = oof
                _log(
                    f"[OOF] {bkey} synced from Kaggle | clean_wf1={oof['clean_oof_weighted_f1']:.4f} "
                    f"macro={oof['clean_oof_macro_f1']:.4f} "
                    f"ov_raw={oof['overexposed_oof_weighted_f1']:.4f} "
                    f"ov_restored={oof['overexposed_restored_oof_weighted_f1']:.4f}",
                    log_path,
                )
                finished_now.append(bkey)

            elif state in ("ERROR", "CANCEL_ACKNOWLEDGED"):
                dl_dir = stage_root / f"err_{bkey}"
                dl_dir.mkdir(parents=True, exist_ok=True)
                _run_kaggle(["kernels", "output", slug, "-p", str(dl_dir), "--file-pattern", r"\.log$", "--force"], timeout=120)
                log_tail = ""
                for lf in sorted(dl_dir.rglob("*.log")):
                    log_tail += f"\n--- {lf.name} ---\n" + lf.read_text(encoding="utf-8", errors="replace")[-3000:]
                msg = f"Kaggle kernel {bkey} ({slug}) ended with {state}: {st_text}{log_tail}"
                _log(msg, log_path)
                errors.append(msg)
                finished_now.append(bkey)

        for bkey in finished_now:
            active.pop(bkey, None)

        if active:
            time.sleep(poll_interval)

    if errors:
        raise RuntimeError("\n".join(errors))
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Kaggle multi-GPU runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=FULLRES_BACKBONE_ORDER, required=True)
    parser.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    parser.add_argument("--username", default=DEFAULT_KAGGLE_USER)
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument("--dataset-slug", default=DEFAULT_DATASET_SLUG)
    parser.add_argument("--offline-dataset-slug", default=DEFAULT_OFFLINE_DATASET_SLUG)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--poll-interval", type=int, default=60)
    parser.add_argument("--max-hours", type=float, default=11.5)
    parser.add_argument("--max-concurrent", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_kaggle_backbones(
        backbones=tuple(args.backbones),
        accelerator=args.accelerator,
        username=args.username,
        competition=args.competition,
        dataset_slug=args.dataset_slug,
        offline_dataset_slug=args.offline_dataset_slug,
        infer_batch_size=args.infer_batch_size,
        num_workers=args.num_workers,
        poll_interval=args.poll_interval,
        max_hours=args.max_hours,
        max_concurrent=args.max_concurrent,
        force=args.force,
    )


if __name__ == "__main__":
    main()
