"""Development HTTP server for the DL Diagnostics & Empirics dashboard."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import torch

from diagnostics import (
    CATALOG_PATH,
    LEDGER_PATH,
    PROBES_DIR,
    REPO_ROOT,
    read_jsonl,
    sanitize_json,
)
from diagnostics.external import (
    compute_external_diagnostics,
    compute_shift_diagnostics,
    filter_confusion_cell_samples,
    parse_history_csv,
)
from diagnostics.index import (
    discover_catalog,
    load_leaderboard,
    load_run_predictions,
    load_test_predictions,
    upsert_leaderboard_entry,
)
from diagnostics.probe import probe_checkpoint

TRAIN_IMAGE_URL_PREFIX = "/artifacts/dataset/train"
TEST_IMAGE_URL_PREFIX = "/artifacts/dataset/test"

_PROBE_LOCK = threading.Lock()


def _abs(rel_or_abs: str | Path | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _encode_strict_json(payload: Any) -> bytes:
    cleaned = sanitize_json(payload)
    return json.dumps(cleaned, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _attach_train_urls(entries: list[dict[str, Any]]) -> None:
    for item in entries:
        item["image_url"] = f"{TRAIN_IMAGE_URL_PREFIX}/{item['id']}.png"


def _attach_test_urls(entries: list[dict[str, Any]]) -> None:
    for item in entries:
        item["image_url"] = f"{TEST_IMAGE_URL_PREFIX}/{item['id']}.png"


class _DiagnosticsStore:
    """Thread-safe lazy cache for the discovered catalog and external diagnostics payloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._catalog: dict[str, Any] | None = None
        self._catalog_bytes: bytes | None = None
        self._external_cache: dict[tuple[str, str], bytes] = {}
        self._test_cache: dict[tuple[str, str, str, str], bytes] = {}

    def get_catalog(self, refresh: bool = False) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            if refresh or self._catalog is None or self._catalog_bytes is None:
                cat = discover_catalog(save=True, catalog_path=CATALOG_PATH)
                self._catalog = cat
                self._catalog_bytes = _encode_strict_json(cat)
                if refresh:
                    self._external_cache.clear()
                    self._test_cache.clear()
            return self._catalog, self._catalog_bytes

    def invalidate_catalog(self) -> None:
        with self._lock:
            self._catalog = None
            self._catalog_bytes = None
            self._external_cache.clear()
            self._test_cache.clear()

    def get_external_bytes(self, run_id: str, split: str) -> bytes:
        key = (run_id, split)
        with self._lock:
            cached = self._external_cache.get(key)
        if cached is not None:
            return cached

        cat, _ = self.get_catalog(refresh=False)
        pack = load_run_predictions(cat, run_id, split=split)
        ext = compute_external_diagnostics(
            probs=pack["probs"],
            y_true=pack["y_true"],
            logits=pack["logits"],
            sample_ids=pack["ids"],
            sky_med=pack["sky_med"],
            std_gray=pack["std_gray"],
        )
        pc = ext["per_class"]
        _attach_train_urls(pc["worst_overconfident_errors"])
        _attach_train_urls(pc["highest_entropy_samples"])
        _attach_train_urls(pc["near_miss_errors"])

        payload = {
            "run_id": run_id,
            "label": pack["run"]["label"],
            "split": split,
            **ext,
        }
        raw = _encode_strict_json(payload)
        with self._lock:
            self._external_cache[key] = raw
        return raw

    def get_test_compare_bytes(
        self,
        model_a: str,
        model_b: str,
        variant_a: str,
        variant_b: str,
    ) -> bytes:
        key = (model_a, model_b, variant_a, variant_b)
        with self._lock:
            cached = self._test_cache.get(key)
        if cached is not None:
            return cached

        cat, _ = self.get_catalog(refresh=False)
        test_a = load_test_predictions(cat, model_a, variant=variant_a)
        test_b = load_test_predictions(cat, model_b, variant=variant_b) if model_b else None

        # Find matching clean/overexposed OOF reference for model_a
        ref_run_id = model_a
        run_lookup = {r["id"]: r for r in cat["runs"]}
        if ref_run_id not in run_lookup:
            for lb in cat.get("leaderboard", []):
                if lb.get("linked_run_id") in run_lookup and (
                    lb.get("id") == model_a or f"submission/{Path(lb.get('submission_csv', '')).stem}" == model_a
                ):
                    ref_run_id = lb["linked_run_id"]
                    break
        if ref_run_id not in run_lookup or not run_lookup[ref_run_id].get("has_clean_eval"):
            eval_runs = [r for r in cat["runs"] if r.get("has_clean_eval")]
            eval_runs.sort(key=lambda r: float(r.get("clean_wf1") or 0.0), reverse=True)
            ref_run_id = eval_runs[0]["id"] if eval_runs else ""

        clean_pack = load_run_predictions(cat, ref_run_id, split="clean") if ref_run_id else None
        ov_pack = None
        if ref_run_id and run_lookup.get(ref_run_id, {}).get("has_ov_eval"):
            try:
                ov_pack = load_run_predictions(cat, ref_run_id, split="overexposed")
            except Exception:
                ov_pack = None

        shift = compute_shift_diagnostics(
            clean_probs=clean_pack["probs"] if clean_pack else test_a["probs"],
            test_probs=test_a["probs"],
            clean_y=clean_pack["y_true"] if clean_pack else None,
            ov_probs=ov_pack["probs"] if ov_pack else None,
            ov_y=ov_pack["y_true"] if ov_pack else None,
            test_probs_b=test_b["probs"] if test_b else None,
            test_ids=test_a["ids"],
        )
        if shift.get("comparison") and shift["comparison"].get("top_disagreements"):
            _attach_test_urls(shift["comparison"]["top_disagreements"])

        payload = {
            "model_a": {"id": test_a["id"], "label": test_a["label"], "variant": test_a["variant"]},
            "model_b": (
                {"id": test_b["id"], "label": test_b["label"], "variant": test_b["variant"]}
                if test_b
                else None
            ),
            "clean_reference_id": ref_run_id,
            **shift,
        }
        raw = _encode_strict_json(payload)
        with self._lock:
            self._test_cache[key] = raw
        return raw


_STORE = _DiagnosticsStore()


class DiagnosticsHandler(SimpleHTTPRequestHandler):
    """Serve repo root statically plus ``/api/*`` diagnostic endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(REPO_ROOT), **kwargs)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path

        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/diagnostics/web/")
            self.end_headers()
            return
        if path == "/api/health":
            self._handle_health()
        elif path == "/api/catalog":
            self._handle_catalog(parsed.query)
        elif path == "/api/run/history":
            self._handle_run_history(parsed.query)
        elif path == "/api/run/external":
            self._handle_run_external(parsed.query)
        elif path == "/api/run/cell":
            self._handle_run_cell(parsed.query)
        elif path == "/api/compare/test":
            self._handle_compare_test(parsed.query)
        elif path == "/api/leaderboard":
            self._handle_get_leaderboard()
        elif path == "/api/probes":
            self._handle_list_probes()
        elif path == "/api/probe":
            self._handle_get_probe(parsed.query)
        elif path == "/api/probes/compare":
            self._handle_compare_probes(parsed.query)
        else:
            super().do_GET()

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else b"{}"
        if path == "/api/leaderboard":
            self._handle_post_leaderboard(body)
        elif path == "/api/probe/run":
            self._handle_post_probe_run(body)
        else:
            self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)

    def _handle_health(self) -> None:
        cuda_ok = torch.cuda.is_available()
        free_mb = None
        total_mb = None
        if cuda_ok:
            try:
                fb, tb = torch.cuda.mem_get_info()
                free_mb = round(fb / (1024**2), 1)
                total_mb = round(tb / (1024**2), 1)
            except Exception:
                pass
        self._send_json(
            {
                "ok": True,
                "cuda_available": cuda_ok,
                "gpu_free_mb": free_mb,
                "gpu_total_mb": total_mb,
                "probe_busy": _PROBE_LOCK.locked(),
            }
        )

    def _handle_catalog(self, query: str) -> None:
        params = parse_qs(query)
        refresh = (params.get("refresh") or ["0"])[0] in ("1", "true", "yes")
        _, raw = _STORE.get_catalog(refresh=refresh)
        self._send_raw_json(raw)

    def _handle_run_history(self, query: str) -> None:
        params = parse_qs(query)
        raw_ids = (params.get("ids") or [""])[0]
        run_ids = [s.strip() for s in raw_ids.split(",") if s.strip()]
        if not run_ids:
            self._send_json({"error": "Missing 'ids' query parameter"}, status=400)
            return

        cat, _ = _STORE.get_catalog(refresh=False)
        by_id = {r["id"]: r for r in cat["runs"]}
        items: list[dict[str, Any]] = []
        for rid in run_ids:
            run = by_id.get(rid)
            if not run:
                continue
            paths = run.get("paths") or {}
            hist_path = _abs(paths.get("history"))
            parsed_hist = parse_history_csv(hist_path) if hist_path and hist_path.exists() else {"epochs": [], "summary": {}}
            jsonl_path = _abs(paths.get("diagnostics_jsonl"))
            live_internal = read_jsonl(jsonl_path) if jsonl_path and jsonl_path.exists() else []
            items.append(
                {
                    "id": rid,
                    "label": run["label"],
                    "suite": run["suite"],
                    "arch": run["arch"],
                    "stage": run["stage"],
                    "fold": run["fold"],
                    "epochs": parsed_hist["epochs"],
                    "summary": parsed_hist["summary"],
                    "live_internal": live_internal,
                }
            )
        self._send_json({"runs": items})

    def _handle_run_external(self, query: str) -> None:
        params = parse_qs(query)
        run_id = (params.get("id") or [""])[0].strip()
        split = (params.get("split") or ["clean"])[0].strip()
        if not run_id:
            self._send_json({"error": "Missing 'id' query parameter"}, status=400)
            return
        if split not in ("clean", "overexposed"):
            self._send_json({"error": "split must be 'clean' or 'overexposed'"}, status=400)
            return
        try:
            raw = _STORE.get_external_bytes(run_id, split)
        except KeyError as err:
            self._send_json({"error": str(err)}, status=404)
            return
        except (FileNotFoundError, ValueError) as err:
            self._send_json({"error": str(err)}, status=400)
            return
        self._send_raw_json(raw)

    def _handle_run_cell(self, query: str) -> None:
        params = parse_qs(query)
        run_id = (params.get("id") or [""])[0].strip()
        split = (params.get("split") or ["clean"])[0].strip()
        try:
            true_cls = int((params.get("true") or [""])[0])
            pred_cls = int((params.get("pred") or [""])[0])
            limit = max(1, min(120, int((params.get("limit") or ["48"])[0])))
        except ValueError:
            self._send_json({"error": "Invalid integer 'true', 'pred', or 'limit'"}, status=400)
            return
        if not run_id:
            self._send_json({"error": "Missing 'id' query parameter"}, status=400)
            return

        cat, _ = _STORE.get_catalog(refresh=False)
        try:
            pack = load_run_predictions(cat, run_id, split=split)
        except KeyError as err:
            self._send_json({"error": str(err)}, status=404)
            return
        except (FileNotFoundError, ValueError) as err:
            self._send_json({"error": str(err)}, status=400)
            return

        samples = filter_confusion_cell_samples(
            probs=pack["probs"],
            y_true=pack["y_true"],
            sample_ids=pack["ids"],
            true_cls=true_cls,
            pred_cls=pred_cls,
            limit=limit,
        )
        _attach_train_urls(samples)
        self._send_json(
            {
                "run_id": run_id,
                "split": split,
                "true": true_cls,
                "pred": pred_cls,
                "count": len(samples),
                "samples": samples,
            }
        )

    def _handle_compare_test(self, query: str) -> None:
        params = parse_qs(query)
        model_a = (params.get("a") or [""])[0].strip()
        model_b = (params.get("b") or [""])[0].strip()
        variant_a = (params.get("variant_a") or ["raw"])[0].strip()
        variant_b = (params.get("variant_b") or ["raw"])[0].strip()
        if not model_a:
            self._send_json({"error": "Missing 'a' query parameter"}, status=400)
            return
        try:
            raw = _STORE.get_test_compare_bytes(model_a, model_b, variant_a, variant_b)
        except KeyError as err:
            self._send_json({"error": str(err)}, status=404)
            return
        except (FileNotFoundError, ValueError) as err:
            self._send_json({"error": str(err)}, status=400)
            return
        self._send_raw_json(raw)

    def _handle_get_leaderboard(self) -> None:
        entries = load_leaderboard(LEDGER_PATH)
        self._send_json({"entries": entries})

    def _handle_post_leaderboard(self, body: bytes) -> None:
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return
        try:
            entries = upsert_leaderboard_entry(payload, path=LEDGER_PATH)
        except ValueError as err:
            self._send_json({"error": str(err)}, status=400)
            return
        _STORE.invalidate_catalog()
        self._send_json({"ok": True, "entries": entries})

    def _handle_list_probes(self) -> None:
        cat, _ = _STORE.get_catalog(refresh=False)
        probeable = [
            {
                "run_id": r["id"],
                "label": r["label"],
                "suite": r["suite"],
                "arch": r["arch"],
                "stage": r["stage"],
                "fold": r["fold"],
                "clean_wf1": r["clean_wf1"],
                "probe_id": r.get("probe_id"),
            }
            for r in cat["runs"]
            if r.get("has_checkpoint")
        ]
        self._send_json({"probes": cat["probes"], "probeable_checkpoints": probeable})

    def _load_probe_file(self, probe_id: str) -> dict[str, Any] | None:
        safe_id = Path(probe_id).name
        if safe_id != probe_id or not safe_id:
            return None
        p = PROBES_DIR / f"{safe_id}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def _handle_get_probe(self, query: str) -> None:
        params = parse_qs(query)
        probe_id = (params.get("id") or [""])[0].strip()
        if not probe_id:
            self._send_json({"error": "Missing 'id' query parameter"}, status=400)
            return
        data = self._load_probe_file(probe_id)
        if data is None:
            self._send_json({"error": f"Probe '{probe_id}' not found"}, status=404)
            return
        self._send_json(data)

    def _handle_compare_probes(self, query: str) -> None:
        params = parse_qs(query)
        raw_ids = (params.get("ids") or [""])[0]
        probe_ids = [s.strip() for s in raw_ids.split(",") if s.strip()]
        loaded = []
        for pid in probe_ids:
            d = self._load_probe_file(pid)
            if d is not None:
                loaded.append(d)
        self._send_json({"probes": loaded})

    def _handle_post_probe_run(self, body: bytes) -> None:
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=400)
            return

        target = str(payload.get("run_id") or "").strip()
        if not target:
            self._send_json({"error": "Missing 'run_id' in request body"}, status=400)
            return
        device = str(payload.get("device") or "auto")
        per_class = max(1, min(5, int(payload.get("per_class", 2))))
        compare_ov = bool(payload.get("compare_overexposed", True))

        if not _PROBE_LOCK.acquire(blocking=False):
            self._send_json({"error": "Another checkpoint probe is currently running. Please wait."}, status=409)
            return
        try:
            res = probe_checkpoint(
                target=target,
                device=device,
                per_class=per_class,
                compare_overexposed=compare_ov,
                out_dir=PROBES_DIR,
            )
            _STORE.invalidate_catalog()
            self._send_json({"ok": True, "probe": res})
        except (FileNotFoundError, ValueError, RuntimeError) as err:
            self._send_json({"error": str(err)}, status=400)
        finally:
            _PROBE_LOCK.release()

    def _send_json(self, payload: Any, status: int = 200) -> None:
        self._send_raw_json(_encode_strict_json(payload), status=status)

    def _send_raw_json(self, data: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[diagnostics] {self.address_string()} {format % args}", flush=True)


def serve(host: str = "127.0.0.1", port: int = 8050) -> None:
    """Start the local diagnostics HTTP dashboard server until interrupted."""
    _STORE.get_catalog(refresh=True)
    server = ThreadingHTTPServer((host, port), DiagnosticsHandler)
    print(f"Serving DL Diagnostics dashboard at http://{host}:{port}/diagnostics/web/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
        print("\nstopped", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the diagnostics server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", type=int, default=8050, help="port to listen on (default: 8050)")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``uv run serve-diagnostics``."""
    args = parse_args(argv)
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
