"""Comprehensive unit and integration tests for the diagnostics package."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diagnostics import REPO_ROOT, read_jsonl
from diagnostics.external import (
    compute_calibration_metrics,
    compute_external_diagnostics,
    compute_shift_diagnostics,
    fit_temperature_scaling,
    parse_history_csv,
    softmax_np,
)
from diagnostics.index import discover_catalog, load_leaderboard, load_run_predictions
from diagnostics.internal import InternalDiagnosticsMonitor
from diagnostics.plots import (
    plot_calibration_and_entropy,
    plot_internal_profile,
    plot_per_class_diagnostics,
    plot_test_shift_and_lb,
    plot_training_curves,
)
from diagnostics.probe import probe_checkpoint
from diagnostics.serve import DiagnosticsHandler


class TestExternalDiagnostics(unittest.TestCase):
    def test_external_calibration_and_temp_scaling(self) -> None:
        rng = np.random.default_rng(123)
        n, c = 800, 10

        # Sample y_true directly from calibrated T=1.0 softmax probabilities, then over-sharpen by 2.0x
        true_logits = rng.normal(0.0, 1.5, size=(n, c))
        true_probs = softmax_np(true_logits, temperature=1.0)
        y_true = np.array([rng.choice(c, p=row) for row in true_probs], dtype=np.int64)

        overconf_logits = true_logits * 2.0
        overconf_probs = softmax_np(overconf_logits, temperature=1.0)

        t_res = fit_temperature_scaling(overconf_logits, y_true)
        self.assertGreater(t_res["optimal_temperature"], 1.6)
        self.assertLess(t_res["optimal_temperature"], 2.5)
        self.assertLess(t_res["nll_after"], t_res["nll_before"])
        self.assertLessEqual(t_res["ece_after"], t_res["ece_before"] + 1e-4)

        cal = compute_calibration_metrics(overconf_probs, y_true, logits=overconf_logits)
        self.assertGreaterEqual(cal["ece"], 0.0)
        self.assertLessEqual(cal["ece"], 1.0)
        self.assertGreaterEqual(cal["brier_score"], 0.0)
        self.assertLessEqual(cal["brier_score"], 2.0)
        rc = cal["risk_coverage"]
        self.assertEqual(len(rc["by_confidence"]), 10)
        self.assertGreater(rc["by_confidence"][0]["accuracy"], rc["by_confidence"][-1]["accuracy"])
        self.assertGreaterEqual(rc["aurc_confidence"], 0.0)
        self.assertLessEqual(rc["aurc_confidence"], 1.0)

        # Shift diagnostics & flip matrix
        clean_probs = true_probs
        test_logits = true_logits * 0.9
        test_probs = softmax_np(test_logits)
        test_probs_b = softmax_np(test_logits + rng.normal(0.0, 0.35, size=(n, c)))
        shift = compute_shift_diagnostics(
            clean_probs=clean_probs,
            test_probs=test_probs,
            clean_y=y_true,
            test_probs_b=test_probs_b,
        )
        self.assertGreaterEqual(shift["divergences_vs_oof"]["tv_distance"], 0.0)
        self.assertLessEqual(shift["divergences_vs_oof"]["tv_distance"], 1.0)
        self.assertGreaterEqual(shift["divergences_vs_oof"]["js_divergence"], 0.0)
        self.assertIsNotNone(shift["comparison"])
        self.assertEqual(sum(sum(r) for r in shift["comparison"]["flip_matrix"]), n)

    def test_parse_real_history_csvs(self) -> None:
        legacy_csv = (
            REPO_ROOT
            / "artifacts"
            / "ablations"
            / "fold0_screen"
            / "convnext_tiny__pretrained__stage0_clean__fold0"
            / "history.csv"
        )
        overnight_csv = (
            REPO_ROOT
            / "artifacts"
            / "overnight_281126"
            / "convnext_large__ce__hedged_gamma"
            / "fold0"
            / "history.csv"
        )
        h_leg = parse_history_csv(legacy_csv)
        h_ov = parse_history_csv(overnight_csv)

        self.assertEqual(h_leg["summary"]["epochs_ran"], 25)
        self.assertEqual(h_leg["summary"]["best_wf1_epoch"], 21)
        self.assertEqual(h_leg["summary"]["best_ckpt_epoch"], 15)
        self.assertEqual(h_ov["summary"]["epochs_ran"], 18)
        self.assertEqual(h_ov["summary"]["stage_transitions"], [4])
        self.assertIsNotNone(h_ov["epochs"][0]["ov_val_wf1"])

    def test_trainer_opt_in_defaults_safe(self) -> None:
        from model.overnight.trainer import OvernightTrainConfig
        from model.train import TrainConfig

        ocfg = OvernightTrainConfig(experiment_name="exp", backbone_key="convnext_large")
        tcfg = TrainConfig(arch="convnext_tiny", init="pretrained", stage="stage0_clean")
        self.assertFalse(ocfg.enable_internal_diagnostics)
        self.assertFalse(tcfg.enable_internal_diagnostics)


class TestInternalDiagnostics(unittest.TestCase):
    def test_internal_monitor_lifecycle_and_math(self) -> None:
        torch.manual_seed(7)
        model = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(12, 10),
        )
        # Force negative bias on first conv so ReLU produces dead activations
        with torch.no_grad():
            model[0].bias.fill_(-5.0)
            model[0].weight.mul_(0.05)

        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        x = torch.randn(6, 3, 16, 16)
        y = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "diagnostics.jsonl"
            with InternalDiagnosticsMonitor(model, out_path=jsonl_path, track_update_ratio=True) as mon:
                for ep in (1, 2):
                    mon.begin_epoch(ep, stage=1)
                    opt.zero_grad()
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0))
                    mon.record_backward_step(grad_norm_pre_clip=gnorm, clip_max_norm=1.0, capture_layer_grads=True)
                    opt.step()
                    rec = mon.end_epoch(
                        epoch=ep,
                        stage=1,
                        optimizer=opt,
                        train_loss=float(loss.item()),
                        val_summary={"clean_val_wf1": 0.5},
                    )
                    self.assertGreater(len(rec["activations"]), 0)

            # Verify every forward hook was removed cleanly
            for mod in model.modules():
                self.assertEqual(len(mod._forward_hooks), 0)

            records = read_jsonl(jsonl_path)
            self.assertEqual(len(records), 2)
            # Re-serialize strictly without NaN
            json.dumps(records, allow_nan=False)

            first_relu_acts = [a for a in records[0]["activations"] if a["name"] == "1"]
            self.assertEqual(len(first_relu_acts), 1)
            self.assertGreater(first_relu_acts[0]["dead_frac"], 0.9)

            upd_layers = [lyr for lyr in records[0]["layers"] if lyr.get("update_ratio") is not None]
            self.assertGreater(len(upd_layers), 0)
            self.assertTrue(any(lyr["update_ratio"] > 0.0 for lyr in upd_layers))
            self.assertTrue(all(math.isfinite(lyr["log10_update_ratio"]) for lyr in upd_layers))
            self.assertGreater(len(records[0]["health_findings"]), 0)

    def test_checkpoint_probe_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = probe_checkpoint(
                target="fold0_screen/convnext_tiny__pretrained__stage0_clean__fold0",
                device="cpu",
                per_class=1,
                compare_overexposed=True,
                out_dir=Path(tmp),
            )
            self.assertEqual(res["device"], "cpu")
            self.assertGreater(len(res["activations"]), 5)
            self.assertGreater(len(res["layers"]), 5)
            self.assertTrue(any(lyr.get("spectral_norm") is not None for lyr in res["layers"]))
            self.assertGreater(res["representation"]["effective_rank"], 1.0)
            self.assertIsNotNone(res["overexposed_probe"])
            self.assertEqual(len(res["overexposed_drift"]), len(res["activations"]))
            out_file = Path(tmp) / f"{res['probe_id']}.json"
            self.assertTrue(out_file.exists())
            parsed = json.loads(out_file.read_text(encoding="utf-8"))
            json.dumps(parsed, allow_nan=False)


class TestCatalogServerAndPlots(unittest.TestCase):
    def test_catalog_and_ensemble_reconstruction(self) -> None:
        cat = discover_catalog(save=False)
        self.assertGreaterEqual(len(cat["runs"]), 50)
        ens_ids = {r["id"] for r in cat["runs"] if r["kind"] == "ensemble"}
        self.assertIn("ensemble/overnight_281126__clean_opt_logit", ens_ids)
        self.assertIn("ensemble/overnight_281126__hedged_050", ens_ids)
        self.assertGreaterEqual(len(cat["leaderboard"]), 3)

        hedged_pack = load_run_predictions(cat, "ensemble/overnight_281126__hedged_050", split="clean")
        ext = compute_external_diagnostics(
            probs=hedged_pack["probs"],
            y_true=hedged_pack["y_true"],
            sample_ids=hedged_pack["ids"],
        )
        # ensemble_report.json reports clean_oof_wf1 = 0.865942
        self.assertAlmostEqual(ext["per_class"]["weighted_f1"], 0.865942, places=4)

    def test_server_http_endpoints(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), DiagnosticsHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoints = [
                "/api/health",
                "/api/catalog",
                "/api/run/history?ids=overnight_281126/convnext_large__ce__hedged_gamma/fold0",
                "/api/run/external?id=ensemble/overnight_281126__hedged_050&split=clean",
                "/api/run/cell?id=ensemble/overnight_281126__hedged_050&split=clean&true=0&pred=7&limit=10",
                "/api/compare/test?a=ensemble/overnight_281126__hedged_050&b=ensemble/overnight_281126__clean_opt_logit",
                "/api/leaderboard",
                "/api/probes",
            ]
            for ep in endpoints:
                with urlopen(f"http://127.0.0.1:{port}{ep}", timeout=20) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertIsInstance(data, dict)

            with urlopen(f"http://127.0.0.1:{port}/diagnostics/web/index.html", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("DL Empirics", html)
        finally:
            server.shutdown()
            server.server_close()

    def test_static_plots(self) -> None:
        import matplotlib.pyplot as plt

        cat = discover_catalog(save=False)
        h_path = REPO_ROOT / "artifacts" / "overnight_281126" / "convnext_large__ce__hedged_gamma" / "fold0" / "history.csv"
        h_data = parse_history_csv(h_path)
        pack = load_run_predictions(cat, "ensemble/overnight_281126__hedged_050", split="clean")
        ext = compute_external_diagnostics(pack["probs"], pack["y_true"], sample_ids=pack["ids"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fig1, _ = plot_training_curves({"ConvNeXt-L Hedged": h_data}, save_path=tmp_dir / "fig1")
            plt.close(fig1)
            fig2, _ = plot_calibration_and_entropy(ext, save_path=tmp_dir / "fig2")
            plt.close(fig2)
            fig3, _ = plot_per_class_diagnostics(ext, save_path=tmp_dir / "fig3")
            plt.close(fig3)
            shift = compute_shift_diagnostics(pack["probs"], pack["probs"], clean_y=pack["y_true"])
            fig4, _ = plot_test_shift_and_lb(shift, load_leaderboard(), save_path=tmp_dir / "fig4")
            plt.close(fig4)
            probe_res = probe_checkpoint(
                "fold0_screen/convnext_tiny__pretrained__stage0_clean__fold0",
                device="cpu",
                per_class=1,
                compare_overexposed=False,
                out_dir=tmp_dir,
            )
            fig5, _ = plot_internal_profile([probe_res], save_path=tmp_dir / "fig5")
            plt.close(fig5)

            for stem in ("fig1", "fig2", "fig3", "fig4", "fig5"):
                self.assertTrue((tmp_dir / f"{stem}.png").stat().st_size > 1000)
                self.assertTrue((tmp_dir / f"{stem}.pdf").stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
