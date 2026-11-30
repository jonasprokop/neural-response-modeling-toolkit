"""CPU-only checks for frozen Optuna checkpoint test evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import optuna_test_batch as batch


class OptunaTestBatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.study = Path(tmp.name) / "optuna" / "study"
        self.study.mkdir(parents=True)
        (self.study / "experiment.json").write_text('{}')
        self.add_trial(0, "completed", 0.31)
        self.add_trial(1, "failed", None)
        self.add_trial(2, "completed", 0.33, scored=True)
        self.add_trial(3, "completed", 0.34)

    def add_trial(self, index, status, objective, scored=False):
        trial = self.study / "trials" / f"trial-{index:05d}"
        trial.mkdir(parents=True)
        rid = f"run-{index}"
        (trial / "result.json").write_text(json.dumps(dict(
            status=status, objective=objective, trial_number=index, run_id=rid)))
        if status != "completed":
            return
        ckpt = trial / "runs" / rid / "checkpoints" / "best.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"checkpoint")
        if scored:
            ev = ckpt.parent.parent / "evaluation_recheck"
            ev.mkdir()
            for name in ("predictions.npz", "protocol_scores_v1.npz",
                         "protocol_scores_v1.json"):
                (ev / name).write_bytes(b"data")

    def test_prepare_freezes_only_unscored_successful_trials(self):
        batch.prepare(self.study)
        path, manifest = batch._manifest(self.study)
        self.assertTrue(path.is_file())
        self.assertEqual([r["trial"] for r in manifest["records"]], [0, 3])
        self.assertEqual([r["index"] for r in manifest["records"]], [1, 2])
        self.assertEqual(manifest["initial"], dict(completed=3, already_scored=1,
                                                   failed=1, pending=2))
        self.assertEqual(batch.verify_record(path, 2)["run_id"], "run-3")
        with self.assertRaises(FileExistsError):
            batch.prepare(self.study)

    def test_tampered_result_never_enters_gpu_evaluation(self):
        batch.prepare(self.study)
        path, _ = batch._manifest(self.study)
        result_path = self.study / "trials" / "trial-00003" / "result.json"
        result_path.write_text(result_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            batch.verify_record(path, 2)

    def test_submit_is_dry_run_unless_explicit_execute(self):
        batch.prepare(self.study)
        with patch.object(batch.subprocess, "run") as mock_run:
            batch.submit(self.study, concurrency=5, execute=False)
            mock_run.assert_not_called()
        with patch.object(batch.subprocess, "run") as mock_run:
            mock_run.return_value.stdout = "999999[].pbs-m1.metacentrum.cz\n"
            batch.submit(self.study, concurrency=5, execute=True)
            self.assertEqual(mock_run.call_args.args[0][2], "1-2%2")
        _, manifest = batch._manifest(self.study)
        self.assertEqual(manifest["array_job_id"], "999999[].pbs-m1.metacentrum.cz")
        with self.assertRaisesRegex(RuntimeError, "Already submitted"):
            batch.submit(self.study, concurrency=5, execute=True)

    def test_summary_joins_validation_and_saved_test_scores(self):
        trial = self.study / "trials/trial-00002/runs/run-2/evaluation_recheck"
        (trial / "metrics.json").write_text(json.dumps(
            {"corr_to_average": {"mean": 0.46, "median": 0.45}}))
        (trial / "protocol_scores_v1.json").write_text(json.dumps({
            "cadena2024_tracked": {"cc_avg_mean": 0.59, "feve_mean": 0.46,
                                    "n_neurons": 683},
            "bbscore_zwm": {"ceiled_median": 1.02, "n_neurons": 1173,
                            "n_clipped_ceiling": 79},
        }))
        output = self.study / "scores.csv"
        batch.summary(self.study, output)
        rows = output.read_text().splitlines()
        self.assertEqual(len(rows), 4)  # header + three completed trials
        self.assertIn("0.46", rows[2])
        self.assertIn("1.02", rows[2])


if __name__ == "__main__":
    unittest.main()
