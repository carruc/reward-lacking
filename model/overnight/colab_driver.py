"""Crash-resumable local orchestrator running full-res hedged 5-fold CV on Google Colab."""

from __future__ import annotations

import argparse
import base64
import codecs
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from model.overnight import REPO_ROOT
from model.overnight.backbones import FULLRES_BACKBONE_ORDER
from model.overnight.run_fullres_hedged import FULLRES_OUT_ROOT, ensemble_local, stitch_backbone_local

DEFAULT_SESSION = "fullres-291126"
REMOTE_WORK = "/content/work"
CHUNK_SIZE_BYTES = 24 * 1024 * 1024
_COLAB_CONFIG: str | None = None


def _colab_cmd(*subargs: str) -> list[str]:
    if _COLAB_CONFIG:
        return ["colab", "--config", _COLAB_CONFIG, *subargs]
    return ["colab", *subargs]


def _log(msg: str, log_path: Path) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _kill_proc_tree(proc: subprocess.Popen[str]) -> None:
    """Forcefully terminate a child process and its entire process group."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_cmd(
    args: list[str],
    stdin_text: str | None = None,
    check: bool = True,
    capture: bool = True,
    timeout: int = 180,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a CLI command in its own process group with a hard wall timeout."""
    proc = subprocess.Popen(
        args,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        text=True,
        start_new_session=True,
        env=env,
    )
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_proc_tree(proc)
        try:
            tail_out, _ = proc.communicate(timeout=5)
        except Exception:
            tail_out = ""
        combined = tail_out or (exc.stdout if isinstance(exc.stdout, str) else "") or ""
        if check:
            raise subprocess.TimeoutExpired(args, timeout, output=combined) from exc
        return subprocess.CompletedProcess(args, 124, stdout=combined, stderr="Timed out")

    rc = proc.returncode
    combined = stdout or ""
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, args, output=combined, stderr=stderr or "")
    return subprocess.CompletedProcess(args, rc, stdout=combined, stderr=stderr or "")


def _is_transient_colab_error(output: str) -> bool:
    """Identify local colab-cli transport/websocket failures safe to retry."""
    markers = (
        "Connection was lost",
        "colab_cli/runtime.py",
        "WebSocket",
        "TimeoutExpired",
        "Timed out",
        "Service Unavailable",
        "502 Bad Gateway",
        "503 Service Unavailable",
        "504 Gateway",
        "ConnectionResetError",
        "BrokenPipeError",
    )
    return any(m in output for m in markers)


def get_cu_balance() -> float | None:
    """Query remaining Colab compute units via ``colab usage``."""
    res = _run_cmd(_colab_cmd("usage"), check=False, timeout=45)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text)
    return float(m.group(1)) if m else None


def _session_exists(session: str) -> bool:
    res = _run_cmd(_colab_cmd("sessions"), check=False, timeout=45)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    return re.search(rf"(^|[\s\[]){re.escape(session)}([\s\]]|$)", text, flags=re.MULTILINE) is not None


def provision_session(
    session: str,
    preferred_gpu: str,
    log_path: Path,
    max_rounds: int = 6,
    round_sleep_sec: int = 120,
    allow_t4_after_round: int = 2,
) -> str:
    """Reuse an active session or provision across fast/fallback GPUs over multiple retry rounds."""
    if _session_exists(session):
        _log(f"Reusing existing Colab session '{session}'", log_path)
        return session

    pref = preferred_gpu.upper()
    if pref == "T4":
        fast_order = ["T4"]
    elif pref == "L4":
        fast_order = ["L4"]
    elif pref == "G4":
        fast_order = ["G4", "L4"]
    else:
        fast_order = list(dict.fromkeys([pref, "G4", "L4"]))

    probe_env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "5"}
    rounds = max(1, int(max_rounds))
    last_err = ""
    for round_idx in range(1, rounds + 1):
        round_order = list(fast_order)
        if round_idx > allow_t4_after_round and "T4" not in round_order:
            round_order.append("T4")

        _log(f"Provisioning round {round_idx}/{rounds} for '{session}' (order={round_order})...", log_path)
        for gpu in round_order:
            desc = f"{gpu} fallback" if gpu != round_order[0] else gpu
            _log(f"Provisioning Colab session '{session}' ({desc})...", log_path)
            res = _run_cmd(_colab_cmd("new", "-s", session, "--gpu", gpu), check=False, timeout=180, env=probe_env)
            if res.returncode == 0:
                _log(f"Provisioned '{session}' ({desc}) successfully.", log_path)
                return session
            last_err = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            _log(f"Provision attempt ({desc}) failed: {last_err[-300:]}", log_path)
            _run_cmd(_colab_cmd("stop", "-s", session), check=False, timeout=60)

        if round_idx < rounds:
            _log(
                f"No GPU available in round {round_idx}/{rounds}; sleeping {round_sleep_sec}s before retry...",
                log_path,
            )
            time.sleep(round_sleep_sec)

    raise RuntimeError(f"Failed to provision Colab GPU session '{session}' after {rounds} rounds: {last_err}")


def exec_py(
    session: str,
    code: str,
    timeout: int = 120,
    sentinel: str = "__COLAB_EXEC_OK__",
    max_retries: int = 3,
    allow_kernel_restart: bool = True,
) -> str:
    """Execute short Python on the Colab kernel with hard process-group timeout and reconnect retries."""
    wrapped = code.rstrip() + f"\nprint('{sentinel}', flush=True)\n"
    local_wall_timeout = max(timeout + 25, 45)
    last_out = ""

    for attempt in range(1, max_retries + 1):
        res = _run_cmd(
            _colab_cmd("exec", "-s", session, "--timeout", str(timeout)),
            stdin_text=wrapped,
            check=False,
            capture=True,
            timeout=local_wall_timeout,
        )
        out = res.stdout or ""
        last_out = out
        if res.returncode == 0 and sentinel in out:
            return out

        should_retry = attempt < max_retries and (
            _is_transient_colab_error(out) or (res.returncode == 0 and sentinel not in out)
        )
        if not should_retry:
            raise RuntimeError(
                f"Remote exec failed (rc={res.returncode}, attempt={attempt}/{max_retries}):\n{out[-1500:]}"
            )

        if allow_kernel_restart and attempt >= 2:
            _run_cmd(_colab_cmd("restart-kernel", "-s", session), check=False, timeout=60)
        time.sleep(min(2.0 * attempt, 10.0))

    raise RuntimeError(f"Remote exec exhausted retries:\n{last_out[-1500:]}")


def _build_code_bundle(tar_path: Path) -> None:
    include_paths = [
        REPO_ROOT / "data",
        REPO_ROOT / "eval",
        REPO_ROOT / "model",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "artifacts" / "dataset" / "clean_folds.csv",
        REPO_ROOT / "artifacts" / "dataset" / "dropped_samples.csv",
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


def _upload_with_retry(
    session: str,
    local_file: Path,
    remote_path: str,
    retries: int = 3,
    timeout: int = 180,
) -> None:
    last_err = ""
    for attempt in range(1, retries + 1):
        res = _run_cmd(_colab_cmd("upload", "-s", session, str(local_file), remote_path), check=False, timeout=timeout)
        if res.returncode == 0:
            return
        last_err = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed uploading {local_file.name} -> {remote_path}: {last_err}")


def _download_with_retry(
    session: str,
    remote_path: str,
    local_path: Path,
    retries: int = 3,
    timeout: int = 300,
) -> None:
    last_err = ""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        res = _run_cmd(_colab_cmd("download", "-s", session, remote_path, str(local_path)), check=False, timeout=timeout)
        if res.returncode == 0 and local_path.exists():
            return
        last_err = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed downloading {remote_path} -> {local_path}: {last_err}")


def _list_remote_dir(session: str, remote_dir: str, timeout: int = 60) -> set[str]:
    res = _run_cmd(_colab_cmd("ls", "-s", session, remote_dir), check=False, timeout=timeout)
    if res.returncode != 0:
        return set()
    return {line.strip().rstrip("/") for line in (res.stdout or "").splitlines() if line.strip()}


def exec_detached_py(
    session: str,
    job_name: str,
    code: str,
    max_wall_sec: int = 3600,
    poll_interval: int = 20,
) -> str:
    """Run Python detached in its own VM session and stream logs over short-lived polls."""
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", job_name).strip("_") or "job"
    run_id = f"{safe_name}_{uuid.uuid4().hex[:8]}"
    jobs_dir = f"{REMOTE_WORK}/_jobs"
    job_p = f"{jobs_dir}/{run_id}_job.py"
    run_p = f"{jobs_dir}/{run_id}_run.py"
    log_p = f"{jobs_dir}/{run_id}.log"
    rc_p = f"{jobs_dir}/{run_id}.rc"
    spawn_log_p = f"{jobs_dir}/{run_id}_spawn.log"

    runner_code = f"""import os, subprocess, sys, traceback
log_p = {log_p!r}
rc_p = {rc_p!r}
tmp_rc = rc_p + '.tmp'
rc = 1
try:
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONPATH'] = {REMOTE_WORK!r}
    with open(log_p, 'wb') as lf:
        proc = subprocess.Popen(
            [sys.executable, '-u', {job_p!r}],
            cwd={REMOTE_WORK!r},
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        rc = int(proc.wait())
except BaseException:
    with open(log_p, 'ab') as lf:
        lf.write(traceback.format_exc().encode('utf-8', 'replace'))
    rc = 1
finally:
    with open(tmp_rc, 'w', encoding='utf-8') as rf:
        rf.write(str(rc))
    os.replace(tmp_rc, rc_p)
"""
    job_b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
    runner_b64 = base64.b64encode(runner_code.encode("utf-8")).decode("ascii")

    launch_out = exec_py(
        session,
        f"""
import base64, os, subprocess, sys
os.makedirs({jobs_dir!r}, exist_ok=True)
with open({job_p!r}, 'wb') as f:
    f.write(base64.b64decode({job_b64!r}))
with open({run_p!r}, 'wb') as f:
    f.write(base64.b64decode({runner_b64!r}))
lf = open({spawn_log_p!r}, 'wb')
try:
    p = subprocess.Popen(
        [sys.executable, '-u', {run_p!r}],
        cwd={REMOTE_WORK!r},
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
finally:
    lf.close()
print(f'DETACHED_PID={{p.pid}}', flush=True)
""",
        timeout=60,
        max_retries=3,
        allow_kernel_restart=True,
    )
    m_pid = re.search(r"DETACHED_PID=(\d+)", launch_out)
    if not m_pid:
        raise RuntimeError(f"Failed to parse detached PID for '{job_name}':\n{launch_out[-500:]}")
    remote_pid = int(m_pid.group(1))

    offset = 0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    collected_parts: list[str] = []
    confirmed_dead = False
    t0 = time.perf_counter()

    while True:
        probe_out = exec_py(
            session,
            f"""
import base64, os
log_p = {log_p!r}
rc_p = {rc_p!r}
spawn_p = {spawn_log_p!r}
pid = {remote_pid}
offset = {offset}
chunk = b''
new_off = offset
has_more = False
if os.path.exists(log_p):
    size = os.path.getsize(log_p)
    if size > offset:
        with open(log_p, 'rb') as f:
            f.seek(offset)
            chunk = f.read(65536)
        new_off = offset + len(chunk)
        has_more = size > new_off
done = open(rc_p, encoding='utf-8').read().strip() if os.path.exists(rc_p) else None
alive = False
try:
    os.kill(pid, 0)
    stat_p = f'/proc/{{pid}}/stat'
    if os.path.exists(stat_p):
        state = open(stat_p, encoding='utf-8').read().rsplit(')', 1)[-1].split()[0]
        alive = state != 'Z'
    else:
        alive = True
except OSError:
    alive = False
if done is None and os.path.exists(rc_p):
    done = open(rc_p, encoding='utf-8').read().strip()
print(f'PROBE offset={{new_off}} done={{done}} alive={{1 if alive else 0}} has_more={{1 if has_more else 0}}', flush=True)
if chunk:
    print('B64_BEGIN', flush=True)
    print(base64.b64encode(chunk).decode('ascii'), flush=True)
    print('B64_END', flush=True)
elif done is None and not alive and os.path.exists(spawn_p):
    stext = open(spawn_p, 'rb').read()[-2000:]
    if stext:
        print('SPAWN_B64=' + base64.b64encode(stext).decode('ascii'), flush=True)
""",
            timeout=45,
            max_retries=4,
            allow_kernel_restart=True,
        )
        m_probe = re.search(r"PROBE offset=(\d+) done=(\S+) alive=([01]) has_more=([01])", probe_out)
        if not m_probe:
            raise RuntimeError(f"Malformed detached probe response for '{job_name}':\n{probe_out[-1000:]}")
        offset = int(m_probe.group(1))
        done_str = m_probe.group(2)
        alive = m_probe.group(3) == "1"
        has_more = m_probe.group(4) == "1"

        m_b64 = re.search(r"B64_BEGIN\s+([A-Za-z0-9+/=\s]+?)\s+B64_END", probe_out)
        if m_b64:
            raw_bytes = base64.b64decode("".join(m_b64.group(1).split()))
            decoded = decoder.decode(raw_bytes, final=False)
            if decoded:
                print(decoded, end="", flush=True)
                collected_parts.append(decoded)

        if done_str != "None":
            if has_more:
                continue
            tail_dec = decoder.decode(b"", final=True)
            if tail_dec:
                print(tail_dec, end="", flush=True)
                collected_parts.append(tail_dec)
            rc = int(done_str)
            full_text = "".join(collected_parts)
            if rc != 0:
                raise RuntimeError(
                    f"Detached remote job '{job_name}' failed with exit code {rc}.\nTail:\n{full_text[-2000:]}"
                )
            return full_text

        if not alive:
            if not confirmed_dead:
                confirmed_dead = True
                time.sleep(1.0)
                continue
            spawn_err = ""
            m_spawn = re.search(r"SPAWN_B64=([A-Za-z0-9+/=]+)", probe_out)
            if m_spawn:
                spawn_err = base64.b64decode(m_spawn.group(1)).decode("utf-8", errors="replace")
            full_text = "".join(collected_parts)
            raise RuntimeError(
                f"Detached remote job '{job_name}' died unexpectedly (pid={remote_pid}) without exit code.\n"
                f"Spawn log:\n{spawn_err[-1000:]}\nOutput tail:\n{full_text[-1500:]}"
            )

        confirmed_dead = False
        if time.perf_counter() - t0 > max_wall_sec:
            try:
                exec_py(
                    session,
                    f"import os, signal\ntry:\n    os.killpg({remote_pid}, signal.SIGKILL)\nexcept OSError:\n    pass\n",
                    timeout=30,
                    max_retries=1,
                    allow_kernel_restart=False,
                )
            except Exception:
                pass
            raise TimeoutError(f"Detached remote job '{job_name}' exceeded max_wall_sec={max_wall_sec}s.")

        if not has_more:
            time.sleep(poll_interval)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_remote_splits(session: str, log_path: Path) -> None:
    """Verify remote clean_folds & overexposed_folds match local SHA256 before & after ensure_splits()."""
    local_clean_sha = _sha256_file(REPO_ROOT / "artifacts" / "dataset" / "clean_folds.csv")
    local_ov_sha = _sha256_file(REPO_ROOT / "artifacts" / "dataset" / "overexposed_folds.csv")
    remote_code = f"""
import hashlib, os, sys
from pathlib import Path
if {REMOTE_WORK!r} not in sys.path:
    sys.path.insert(0, {REMOTE_WORK!r})
os.chdir({REMOTE_WORK!r})
expected_clean = {local_clean_sha!r}
expected_ov = {local_ov_sha!r}
clean_p = Path("artifacts/dataset/clean_folds.csv")
ov_p = Path("artifacts/dataset/overexposed_folds.csv")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
c0, o0 = sha(clean_p), sha(ov_p)
assert c0 == expected_clean, f"clean_folds.csv hash mismatch before ensure_splits: {{c0}} != {{expected_clean}}"
assert o0 == expected_ov, f"overexposed_folds.csv hash mismatch before ensure_splits: {{o0}} != {{expected_ov}}"
from model.overnight.splits import ensure_splits
clean_df, ov_df = ensure_splits()
c1, o1 = sha(clean_p), sha(ov_p)
assert c1 == expected_clean, f"clean_folds.csv mutated by ensure_splits: {{c1}} != {{expected_clean}}"
assert o1 == expected_ov, f"overexposed_folds.csv mutated by ensure_splits: {{o1}} != {{expected_ov}}"
clean_counts = {{int(k): int(v) for k, v in sorted(clean_df["fold"].value_counts().to_dict().items())}}
ov_counts = {{int(k): int(v) for k, v in sorted(ov_df["matched_fold"].value_counts().to_dict().items())}}
print(f"SPLITS_VERIFIED clean_counts={{clean_counts}} ov_counts={{ov_counts}}", flush=True)
"""
    out = exec_py(session, remote_code, timeout=90)
    verified_line = next((line.strip() for line in out.splitlines() if "SPLITS_VERIFIED" in line), "")
    if not verified_line:
        raise RuntimeError(f"Remote split verification missing SPLITS_VERIFIED output:\n{out[-1000:]}")
    _log(verified_line, log_path)


def sync_code_and_dataset(
    session: str,
    log_path: Path,
    skip_dataset_check: bool = False,
    upload_workers: int = 4,
) -> None:
    """Setup VM environment, upload code bundle, and upload/unzip dataset.zip via 24MB chunks."""
    env_out = exec_py(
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
    for line in env_out.splitlines():
        clean_line = line.strip()
        if clean_line and clean_line != "__COLAB_EXEC_OK__":
            _log(f"[VM env] {clean_line}", log_path)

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

    dataset_ready = False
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
            dataset_ready = True

    if not dataset_ready:
        zip_path = REPO_ROOT / "artifacts" / "dataset.zip"
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing {zip_path}; cannot upload dataset to Colab.")

        n_chunks = (zip_path.stat().st_size + CHUNK_SIZE_BYTES - 1) // CHUNK_SIZE_BYTES
        expected_names = [f"dataset.zip.part_{idx:03d}" for idx in range(n_chunks)]
        existing = _list_remote_dir(session, "/content/upload_chunks")
        pending_indices = [idx for idx, name in enumerate(expected_names) if name not in existing]
        _log(
            f"Dataset chunks on VM: {len(existing)}/{n_chunks} present ({len(pending_indices)} pending)...",
            log_path,
        )

        chunk_dir = Path(tempfile.mkdtemp(prefix="ds_chunks_291126_")) if pending_indices else None
        try:
            if pending_indices and chunk_dir is not None:
                pending_set = set(pending_indices)
                pending_files: list[Path] = []
                with zip_path.open("rb") as f:
                    for idx in range(n_chunks):
                        buf = f.read(CHUNK_SIZE_BYTES)
                        if idx in pending_set:
                            cpath = chunk_dir / expected_names[idx]
                            cpath.write_bytes(buf)
                            pending_files.append(cpath)

                t_up = time.perf_counter()
                done_cnt = 0
                with ThreadPoolExecutor(max_workers=max(1, int(upload_workers))) as pool:
                    futs = {
                        pool.submit(_upload_with_retry, session, c, f"/content/upload_chunks/{c.name}"): c.name
                        for c in pending_files
                    }
                    for fut in as_completed(futs):
                        fut.result()
                        done_cnt += 1
                        if done_cnt % 15 == 0 or done_cnt == len(pending_files):
                            _log(f"  uploaded chunks: {done_cnt}/{len(pending_files)} ({time.perf_counter() - t_up:.1f}s)", log_path)

            _log("Reassembling and unzipping dataset on VM (detached)...", log_path)
            exec_detached_py(
                session,
                job_name="unzip_dataset",
                code=f"""
import glob, os, shutil, tarfile, zipfile
parts = sorted(glob.glob('/content/upload_chunks/dataset.zip.part_*'))
assert len(parts) == {n_chunks}, f'Expected {n_chunks} chunks, got {{len(parts)}}'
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
print(f'Unzipped dataset: train={{n_train}}, test={{n_test}}', flush=True)
assert n_train == 4328 and n_test == 14736
""",
                max_wall_sec=900,
                poll_interval=10,
            )
        finally:
            if chunk_dir is not None:
                shutil.rmtree(chunk_dir, ignore_errors=True)

    _verify_remote_splits(session, log_path)


def _run_remote_cli(
    session: str,
    cli_args: list[str],
    job_name: str,
    max_wall_sec: int = 5400,
    poll_interval: int = 20,
) -> str:
    args_repr = repr(["-u", "-m", "model.overnight.run_fullres_hedged", *cli_args])
    return exec_detached_py(
        session,
        job_name=job_name,
        code=f"""
import os, subprocess, sys
env = os.environ.copy()
env['PYTHONUNBUFFERED'] = '1'
env['PYTHONPATH'] = '{REMOTE_WORK}'
cmd = [sys.executable, *{args_repr}]
rc = subprocess.call(cmd, cwd='{REMOTE_WORK}', env=env)
if rc != 0:
    raise RuntimeError(f'Remote command exited with code {{rc}}: {{cmd}}')
""",
        max_wall_sec=max_wall_sec,
        poll_interval=poll_interval,
    )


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
    max_hours: float = 12.0,
    num_workers: int = 4,
    infer_batch_size: int = 128,
    force: bool = False,
    colab_config: str | None = None,
    log_file: str | None = None,
    upload_workers: int = 4,
    skip_ensemble: bool = False,
    provision_rounds: int = 6,
) -> dict:
    """Orchestrate full-res hedged 5-fold CV on Colab with per-fold sync, then stitch & ensemble locally."""
    global _COLAB_CONFIG
    _COLAB_CONFIG = colab_config
    if colab_config:
        Path(colab_config).parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    FULLRES_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_file) if log_file else (FULLRES_OUT_ROOT / "colab_driver.log")

    if not force:
        for bkey in backbones:
            if not _backbone_done_locally(bkey) and all(_fold_done_locally(bkey, f) for f in range(5)):
                _log(f"All 5 folds already present locally for {bkey}; stitching locally.", log_path)
                stitch_backbone_local(bkey)

    pending_backbones = [b for b in backbones if force or not _backbone_done_locally(b)]
    if not pending_backbones:
        if skip_ensemble:
            _log("All requested backbones already present locally; skipping ensemble.", log_path)
            return {}
        _log("All requested backbones already present locally; running local ensembling.", log_path)
        return ensemble_local()

    cu_now = get_cu_balance()
    _log(
        f"Colab driver start | session={session} | pending={pending_backbones} | CU balance={cu_now} | "
        f"min_cu={min_cu_balance} | max_hours={max_hours:.1f}h | config={_COLAB_CONFIG or 'default'}",
        log_path,
    )
    if cu_now is not None and cu_now < min_cu_balance:
        raise RuntimeError(f"CU balance {cu_now:.2f} below floor {min_cu_balance:.2f}; aborting before VM creation.")

    provision_session(
        session,
        preferred_gpu=preferred_gpu,
        log_path=log_path,
        max_rounds=provision_rounds,
    )
    stop_requested = False
    try:
        sync_code_and_dataset(session, log_path=log_path, upload_workers=upload_workers)
        _log(f"Pre-caching pretrained weights on Colab VM ({pending_backbones})...", log_path)
        _run_remote_cli(
            session,
            ["--cache-models", "--backbones", *pending_backbones],
            job_name="cache_models",
            max_wall_sec=1200,
            poll_interval=15,
        )

        for bkey in pending_backbones:
            if stop_requested:
                break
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
                if not force and _fold_done_locally(bkey, fold):
                    _log(f"  [local] {bkey} fold {fold} already synced; skipping.", log_path)
                    continue

                elapsed_h = (time.perf_counter() - t_start) / 3600.0
                cu_now = get_cu_balance()
                if elapsed_h >= max_hours:
                    _log(f"Time cap reached ({elapsed_h:.2f}h >= {max_hours:.1f}h); stopping before {bkey} fold {fold}.", log_path)
                    stop_requested = True
                    break
                if cu_now is not None and cu_now < min_cu_balance:
                    _log(f"CU floor reached ({cu_now:.2f} < {min_cu_balance:.2f}); stopping before {bkey} fold {fold}.", log_path)
                    stop_requested = True
                    break

                t_f = time.perf_counter()
                cli = ["--train-fold", "--backbone", bkey, "--fold", str(fold), "--num-workers", str(num_workers)]
                if force:
                    cli.append("--force")
                _run_remote_cli(
                    session,
                    cli,
                    job_name=f"train_{bkey}_f{fold}",
                    max_wall_sec=9000,
                    poll_interval=20,
                )

                check_out = exec_py(
                    session,
                    f"""
import json
m = json.load(open('{REMOTE_WORK}/artifacts/overnight_291126/{bkey}__ce__hedged_gamma/fold{fold}/metrics.json'))
print(
    f"FOLD_METRICS clean={{m['clean_val_wf1_tta8']:.4f}} "
    f"ov_raw={{m.get('overexposed_val_wf1_tta8', float('nan')):.4f}} "
    f"ov_rest={{m.get('overexposed_restored_val_wf1_tta8', float('nan')):.4f}}"
)
""",
                    timeout=60,
                )
                m_metrics = re.search(r"FOLD_METRICS clean=([0-9.]+) ov_raw=(\S+) ov_rest=(\S+)", check_out)
                train_min = (time.perf_counter() - t_f) / 60.0
                if m_metrics:
                    c_wf1, ov_raw, ov_rest = m_metrics.group(1), m_metrics.group(2), m_metrics.group(3)
                    _log(
                        f"  [VM] {bkey} fold {fold} trained in {train_min:.1f}m | "
                        f"clean_wf1={c_wf1} ov_raw={ov_raw} ov_rest={ov_rest}",
                        log_path,
                    )
                    if fold == 0 and float(c_wf1) < 0.78:
                        raise RuntimeError(
                            f"Fold 0 Clean Val WF1 collapsed to {c_wf1} (< 0.78) on {bkey}; halting to investigate."
                        )
                else:
                    _log(f"  [VM] {bkey} fold {fold} trained in {train_min:.1f}m", log_path)

                t_inf = time.perf_counter()
                inf_cli = [
                    "--infer-fold",
                    "--backbone",
                    bkey,
                    "--fold",
                    str(fold),
                    "--infer-batch-size",
                    str(infer_batch_size),
                ]
                if force:
                    inf_cli.append("--force")
                _run_remote_cli(
                    session,
                    inf_cli,
                    job_name=f"infer_{bkey}_f{fold}",
                    max_wall_sec=5400,
                    poll_interval=20,
                )

                local_tar = FULLRES_OUT_ROOT / f"sync_{bkey}_fold{fold}.tar.gz"
                remote_tar = f"{REMOTE_WORK}/artifacts/overnight_291126/sync_{bkey}_fold{fold}.tar.gz"
                _download_with_retry(session, remote_tar, local_tar, retries=3, timeout=300)
                with tarfile.open(local_tar, "r:gz") as tf:
                    tf.extractall(FULLRES_OUT_ROOT)
                local_tar.unlink(missing_ok=True)
                if not _fold_done_locally(bkey, fold):
                    raise RuntimeError(f"Downloaded archive for {bkey} fold {fold} missing expected outputs.")
                exec_py(
                    session,
                    f"import os\nif os.path.exists({remote_tar!r}): os.remove({remote_tar!r})\n",
                    timeout=30,
                    max_retries=2,
                )
                _log(
                    f"  [sync] {bkey} fold {fold} inferred+synced in {(time.perf_counter() - t_inf)/60:.1f}m",
                    log_path,
                )

            if all(_fold_done_locally(bkey, f) for f in range(5)):
                oof = stitch_backbone_local(bkey)
                if not _backbone_done_locally(bkey):
                    raise RuntimeError(f"Local stitching failed to produce complete artifacts for {bkey}.")
                _log(
                    f"  [OOF] {bkey} complete | clean_wf1={oof['clean_oof_weighted_f1']:.4f} "
                    f"macro={oof['clean_oof_macro_f1']:.4f} "
                    f"ov_raw={oof['overexposed_oof_weighted_f1']:.4f} "
                    f"ov_restored={oof['overexposed_restored_oof_weighted_f1']:.4f}",
                    log_path,
                )
    finally:
        _log(f"Stopping Colab session '{session}'...", log_path)
        for attempt in range(1, 3):
            stop_res = _run_cmd(_colab_cmd("stop", "-s", session), check=False, timeout=60)
            if stop_res.returncode == 0 or not _session_exists(session):
                break
            time.sleep(2.0 * attempt)
        cu_end = get_cu_balance()
        _log(f"Colab session stopped | remaining CU balance={cu_end}", log_path)

    for bkey in backbones:
        if not _backbone_done_locally(bkey) and all(_fold_done_locally(bkey, f) for f in range(5)):
            stitch_backbone_local(bkey)

    completed_backbones = [b for b in backbones if _backbone_done_locally(b)]
    if not completed_backbones:
        _log("No completed backbones available locally; skipping ensemble_local().", log_path)
        return {}
    if skip_ensemble:
        _log(f"Worker completed {completed_backbones}; skipping ensemble_local() (--skip-ensemble).", log_path)
        return {}

    _log(f"Running local ensembling across {completed_backbones} and exporting verified submissions...", log_path)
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
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--infer-batch-size", type=int, default=128)
    parser.add_argument("--colab-config", default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--upload-workers", type=int, default=4)
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--provision-rounds", type=int, default=6)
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
        colab_config=args.colab_config,
        log_file=args.log_file,
        upload_workers=args.upload_workers,
        skip_ensemble=args.skip_ensemble,
        provision_rounds=args.provision_rounds,
    )


if __name__ == "__main__":
    main()
