"""Crash-resumable local orchestrator running full-res hedged 5-fold CV on Google Colab."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from model.overnight import REPO_ROOT
from model.overnight.backbones import FULLRES_BACKBONE_ORDER
from model.overnight.run_fullres_hedged import FULLRES_OUT_ROOT, ensemble_local

DEFAULT_SESSION = "fullres-291126"
REMOTE_WORK = "/content/work"
CHUNK_SIZE_BYTES = 24 * 1024 * 1024


def _log(msg: str, log_path: Path) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _run_cmd(
    args: list[str],
    stdin_text: str | None = None,
    check: bool = True,
    capture: bool = True,
    stream: bool = False,
) -> subprocess.CompletedProcess[str]:
    if stream:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if stdin_text is not None and proc.stdin is not None:
            proc.stdin.write(stdin_text)
            proc.stdin.close()
        out_lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            out_lines.append(line)
        rc = proc.wait()
        combined = "".join(out_lines)
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, args, output=combined)
        return subprocess.CompletedProcess(args, rc, stdout=combined, stderr="")

    return subprocess.run(
        args,
        input=stdin_text if stdin_text is not None else "",
        text=True,
        capture_output=capture,
        check=check,
    )


def get_cu_balance() -> float | None:
    """Query remaining Colab compute units via ``colab usage``."""
    res = _run_cmd(["colab", "usage"], check=False)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text)
    return float(m.group(1)) if m else None


def _session_exists(session: str) -> bool:
    res = _run_cmd(["colab", "sessions"], check=False)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    return re.search(rf"(^|\s){re.escape(session)}(\s|$)", text, flags=re.MULTILINE) is not None


def provision_session(session: str, preferred_gpu: str, log_path: Path) -> str:
    """Reuse an active session or provision A100 (--high-mem -> standard) -> L4."""
    if _session_exists(session):
        _log(f"Reusing existing Colab session '{session}'", log_path)
        return session

    attempts = [
        (["colab", "new", "-s", session, "--gpu", preferred_gpu, "--high-mem"], f"{preferred_gpu} --high-mem"),
        (["colab", "new", "-s", session, "--gpu", preferred_gpu], preferred_gpu),
        (["colab", "new", "-s", session, "--gpu", "L4"], "L4 fallback"),
    ]
    if preferred_gpu.upper() == "L4":
        attempts = [attempts[1]]

    last_err = ""
    for cmd, desc in attempts:
        _log(f"Provisioning Colab session '{session}' ({desc})...", log_path)
        res = _run_cmd(cmd, check=False)
        if res.returncode == 0:
            _log(f"Provisioned '{session}' ({desc}) successfully.", log_path)
            return session
        last_err = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        _log(f"Provision attempt ({desc}) failed: {last_err[-300:]}", log_path)
        # Clean up half-registered session if needed
        _run_cmd(["colab", "stop", "-s", session], check=False)

    raise RuntimeError(f"Failed to provision Colab GPU session '{session}': {last_err}")


def exec_py(
    session: str,
    code: str,
    timeout: int = 600,
    stream: bool = True,
    sentinel: str = "__COLAB_EXEC_OK__",
) -> str:
    """Execute Python on the Colab kernel and assert both rc=0 and sentinel presence."""
    wrapped = code.rstrip() + f"\nprint('{sentinel}', flush=True)\n"
    res = _run_cmd(
        ["colab", "exec", "-s", session, "--timeout", str(timeout)],
        stdin_text=wrapped,
        check=True,
        stream=stream,
    )
    if sentinel not in (res.stdout or ""):
        raise RuntimeError(f"Remote execution did not print completion sentinel '{sentinel}'.")
    return res.stdout


def _build_code_bundle(tar_path: Path) -> None:
    include_paths = [
        REPO_ROOT / "data",
        REPO_ROOT / "eval",
        REPO_ROOT / "model",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "artifacts" / "dataset" / "clean_folds.csv",
        REPO_ROOT / "artifacts" / "dataset" / "overexposed_folds.csv",
        REPO_ROOT / "artifacts" / "dataset" / "sample_submission.csv",
        REPO_ROOT / "artifacts" / "dataset" / "train.csv",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for src in include_paths:
            if not src.exists():
                raise FileNotFoundError(f"Required bundle path missing: {src}")
            if src.is_dir():
                for item in sorted(src.rglob("*")):
                    if "__pycache__" in item.parts or item.suffix in (".pyc", ".pyo"):
                        continue
                    if item.name in ("manifest.json", "annotations.json"):
                        continue
                    tf.add(item, arcname=str(item.relative_to(REPO_ROOT)))
            else:
                tf.add(src, arcname=str(src.relative_to(REPO_ROOT)))


def _upload_with_retry(session: str, local_file: Path, remote_path: str, retries: int = 3) -> None:
    last_err = ""
    for attempt in range(1, retries + 1):
        res = _run_cmd(["colab", "upload", "-s", session, str(local_file), remote_path], check=False)
        if res.returncode == 0:
            return
        last_err = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed uploading {local_file.name} -> {remote_path}: {last_err}")


def _list_remote_dir(session: str, remote_dir: str) -> set[str]:
    res = _run_cmd(["colab", "ls", "-s", session, remote_dir], check=False)
    if res.returncode != 0:
        return set()
    return {line.strip().rstrip("/") for line in (res.stdout or "").splitlines() if line.strip()}


def sync_code_and_dataset(session: str, log_path: Path, skip_dataset_check: bool = False) -> None:
    """Setup VM environment, upload code bundle, and upload/unzip dataset.zip via 24MB chunks."""
    exec_py(
        session,
        f"""
import os, subprocess, sys
os.makedirs('{REMOTE_WORK}', exist_ok=True)
os.makedirs('/content/upload_chunks', exist_ok=True)
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip())
import torch
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
try:
    import timm, scipy, sklearn, pandas
    print('timm:', timm.__version__, 'scipy:', scipy.__version__, 'pandas:', pandas.__version__)
except Exception:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.31', 'scikit-learn', 'scipy', 'pandas', 'tqdm'])
    import timm
    print('installed timm:', timm.__version__)
""",
        timeout=300,
    )

    with tempfile.TemporaryDirectory(prefix="colab_code_") as tmp:
        code_tar = Path(tmp) / "code.tar.gz"
        _build_code_bundle(code_tar)
        _log(f"Uploading code bundle ({code_tar.stat().st_size / 1e6:.2f} MB)...", log_path)
        _upload_with_retry(session, code_tar, "/content/code.tar.gz")

    exec_py(
        session,
        f"""
import tarfile
with tarfile.open('/content/code.tar.gz', 'r:gz') as tf:
    tf.extractall('{REMOTE_WORK}')
print('Extracted code bundle to {REMOTE_WORK}')
""",
        timeout=120,
    )

    # Check if dataset images are already extracted on VM
    if not skip_dataset_check:
        probe = exec_py(
            session,
            f"""
import os
ok = os.path.isfile('{REMOTE_WORK}/artifacts/dataset/train/train_04327.png') and os.path.isfile('{REMOTE_WORK}/artifacts/dataset/test/test_14735.png')
print('DATASET_READY=' + ('1' if ok else '0'))
""",
            timeout=60,
        )
        if "DATASET_READY=1" in probe:
            _log("Dataset already present on VM; skipping dataset.zip upload.", log_path)
            return

    zip_path = REPO_ROOT / "artifacts" / "dataset.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}; cannot upload dataset to Colab.")

    chunk_dir = Path(tempfile.mkdtemp(prefix="ds_chunks_291126_"))
    try:
        chunks: list[Path] = []
        with zip_path.open("rb") as f:
            idx = 0
            while True:
                buf = f.read(CHUNK_SIZE_BYTES)
                if not buf:
                    break
                cpath = chunk_dir / f"dataset.zip.part_{idx:03d}"
                cpath.write_bytes(buf)
                chunks.append(cpath)
                idx += 1

        existing = _list_remote_dir(session, "/content/upload_chunks")
        pending = [c for c in chunks if c.name not in existing]
        _log(
            f"Uploading dataset.zip in {len(chunks)}x24MB chunks ({len(pending)} pending, {len(existing)} already on VM)...",
            log_path,
        )
        t_up = time.perf_counter()
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                pool.submit(_upload_with_retry, session, c, f"/content/upload_chunks/{c.name}"): c.name
                for c in pending
            }
            for fut in as_completed(futs):
                fut.result()
                done_cnt += 1
                if done_cnt % 15 == 0 or done_cnt == len(pending):
                    _log(f"  uploaded chunks: {done_cnt}/{len(pending)} ({time.perf_counter() - t_up:.1f}s)", log_path)

        _log("Reassembling and unzipping dataset on VM...", log_path)
        exec_py(
            session,
            f"""
import glob, os, shutil, subprocess, tarfile, zipfile
parts = sorted(glob.glob('/content/upload_chunks/dataset.zip.part_*'))
assert len(parts) == {len(chunks)}, f'Expected {len(chunks)} chunks, got {{len(parts)}}'
full_zip = '/content/dataset_full.zip'
with open(full_zip, 'wb') as out:
    for p in parts:
        with open(p, 'rb') as inp:
            shutil.copyfileobj(inp, out, length=8 * 1024 * 1024)
shutil.rmtree('/content/upload_chunks', ignore_errors=True)
with zipfile.ZipFile(full_zip, 'r') as zf:
    zf.extractall('{REMOTE_WORK}/artifacts')
os.remove(full_zip)
# Re-apply exact clean/overexposed splits and train.csv on top of zip extraction
with tarfile.open('/content/code.tar.gz', 'r:gz') as tf:
    tf.extractall('{REMOTE_WORK}')
n_train = len(glob.glob('{REMOTE_WORK}/artifacts/dataset/train/*.png'))
n_test = len(glob.glob('{REMOTE_WORK}/artifacts/dataset/test/*.png'))
print(f'Unzipped dataset: train={{n_train}}, test={{n_test}}')
assert n_train == 4328 and n_test == 14736
""",
            timeout=600,
        )
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def _run_remote_cli(session: str, cli_args: list[str], timeout: int = 600) -> str:
    args_repr = repr(["python3", "-u", "-m", "model.overnight.run_fullres_hedged", *cli_args])
    return exec_py(
        session,
        f"""
import os, subprocess, sys
env = os.environ.copy()
env['PYTHONUNBUFFERED'] = '1'
env['PYTHONPATH'] = '{REMOTE_WORK}'
cmd = {args_repr}
cmd[0] = sys.executable
proc = subprocess.Popen(cmd, cwd='{REMOTE_WORK}', env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Remote command exited with code {{rc}}: {{cmd}}')
""",
        timeout=timeout,
        stream=True,
    )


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


def run_colab_overnight(
    session: str = DEFAULT_SESSION,
    preferred_gpu: str = "A100",
    backbones: tuple[str, ...] = FULLRES_BACKBONE_ORDER,
    min_cu_balance: float = 60.0,
    max_hours: float = 8.0,
    num_workers: int = 4,
    infer_batch_size: int = 64,
    force: bool = False,
) -> dict:
    """Orchestrate full-resolution hedged training across Colab folds, sync compact outputs, and ensemble locally."""
    t_start = time.perf_counter()
    FULLRES_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = FULLRES_OUT_ROOT / "colab_driver.log"

    pending_backbones = [b for b in backbones if force or not _backbone_done_locally(b)]
    if not pending_backbones:
        _log("All requested backbones already present locally; running local ensembling.", log_path)
        return ensemble_local()

    cu_now = get_cu_balance()
    _log(f"Colab driver start | pending={pending_backbones} | CU balance={cu_now} | min_cu={min_cu_balance}", log_path)
    if cu_now is not None and cu_now < min_cu_balance:
        raise RuntimeError(f"CU balance {cu_now:.2f} below floor {min_cu_balance:.2f}; aborting before VM creation.")

    provision_session(session, preferred_gpu=preferred_gpu, log_path=log_path)
    try:
        sync_code_and_dataset(session, log_path=log_path)
        _log("Pre-caching pretrained weights on Colab VM...", log_path)
        _run_remote_cli(session, ["--cache-models"], timeout=600)

        for bkey in pending_backbones:
            elapsed_h = (time.perf_counter() - t_start) / 3600.0
            cu_now = get_cu_balance()
            if elapsed_h >= max_hours:
                _log(f"Time cap reached ({elapsed_h:.2f}h >= {max_hours:.1f}h); stopping before {bkey}.", log_path)
                break
            if cu_now is not None and cu_now < min_cu_balance:
                _log(f"CU floor reached ({cu_now:.2f} < {min_cu_balance:.2f}); stopping before {bkey}.", log_path)
                break

            _log(f"=== Remote 5-Fold Hedged Full-Res: {bkey} (CU={cu_now}, elapsed={elapsed_h:.2f}h) ===", log_path)
            for fold in range(5):
                t_f = time.perf_counter()
                cli = ["--train-fold", "--backbone", bkey, "--fold", str(fold), "--num-workers", str(num_workers)]
                if force:
                    cli.append("--force")
                _run_remote_cli(session, cli, timeout=600)
                _log(f"  [VM] {bkey} fold {fold} finished in {(time.perf_counter() - t_f)/60:.1f}m", log_path)

                if fold == 0:
                    check_out = exec_py(
                        session,
                        f"""
import json
m = json.load(open('{REMOTE_WORK}/artifacts/overnight_291126/{bkey}__ce__hedged_gamma/fold0/metrics.json'))
print('FOLD0_WF1=' + str(m['clean_val_wf1_tta8']))
""",
                        timeout=60,
                    )
                    m_wf1 = re.search(r"FOLD0_WF1=([0-9.]+)", check_out)
                    if m_wf1 and float(m_wf1.group(1)) < 0.78:
                        raise RuntimeError(
                            f"Fold 0 Clean Val WF1 collapsed to {m_wf1.group(1)} (< 0.78) on {bkey}; halting to investigate."
                        )

            _log(f"  [VM] Stitching OOF + Dual 8x TTA test inference for {bkey}...", log_path)
            inf_cli = ["--stitch-and-infer", "--backbone", bkey, "--infer-batch-size", str(infer_batch_size)]
            if force:
                inf_cli.append("--force")
            _run_remote_cli(session, inf_cli, timeout=600)

            local_tar = FULLRES_OUT_ROOT / f"sync_{bkey}.tar.gz"
            remote_tar = f"{REMOTE_WORK}/artifacts/overnight_291126/sync_{bkey}.tar.gz"
            _log(f"  Downloading {remote_tar} -> {local_tar}...", log_path)
            _run_cmd(["colab", "download", "-s", session, remote_tar, str(local_tar)], check=True)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(FULLRES_OUT_ROOT)
            if not _backbone_done_locally(bkey):
                raise RuntimeError(f"Downloaded archive for {bkey} missing expected OOF/test arrays.")
            _log(f"  Verified local sync for {bkey}; cleaning VM checkpoints...", log_path)

            exec_py(
                session,
                f"""
import shutil
shutil.rmtree('{REMOTE_WORK}/artifacts/checkpoints/overnight_291126/{bkey}__ce__hedged_gamma', ignore_errors=True)
print('Cleaned checkpoints for {bkey}')
""",
                timeout=60,
            )
    finally:
        _log(f"Stopping Colab session '{session}'...", log_path)
        _run_cmd(["colab", "stop", "-s", session], check=False)
        cu_end = get_cu_balance()
        _log(f"Colab session stopped | remaining CU balance={cu_end}", log_path)

    _log("Running local ensembling and verified submission export...", log_path)
    report = ensemble_local()
    _log(
        f"DONE | Raw Clean OOF={report['ensemble_oof']['weighted_f1']:.4f} "
        f"| Raw OV={report['ensemble_oof']['overexposed_raw_oof_wf1']:.4f} "
        f"| Restored OV={report['ensemble_oof']['overexposed_restored_oof_wf1']:.4f}",
        log_path,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Colab overnight driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--backbones", nargs="+", choices=FULLRES_BACKBONE_ORDER, default=list(FULLRES_BACKBONE_ORDER))
    parser.add_argument("--min-cu-balance", type=float, default=60.0)
    parser.add_argument("--max-hours", type=float, default=8.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_colab_overnight(
        session=args.session,
        preferred_gpu=args.gpu,
        backbones=tuple(args.backbones),
        min_cu_balance=args.min_cu_balance,
        max_hours=args.max_hours,
        num_workers=args.num_workers,
        infer_batch_size=args.infer_batch_size,
        force=args.force,
    )


if __name__ == "__main__":
    main()
