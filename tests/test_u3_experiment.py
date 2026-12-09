"""Проверки командной строки отчета U3."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_experiment(*args: str | Path) -> subprocess.CompletedProcess[str]:
    """Запускает модуль в отдельном процессе из корня проекта."""
    result = subprocess.run(
        [sys.executable, "-m", "experiments.u3_s2", *map(str, args)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    return result


class U3ExperimentTest(unittest.TestCase):
    def test_synthetic_run_writes_consistent_report(self) -> None:
        """Синтетический прогон сохраняет полный отчет по нескольким сессиям."""
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "report"
            result = _run_experiment("--output-dir", output_dir)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {"summary.md", "metrics.json", "plot_1.png"},
            )
            summary = (output_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("синтетическ", summary.casefold())
            self.assertLessEqual(len(summary.split()), 250)
            self.assertTrue((output_dir / "plot_1.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(all(type(value) is int and value >= 0 for value in metrics.values()))
            self.assertGreater(metrics["sessions"], 1)
            for block in ("draft", "explore"):
                with self.subTest(block=block):
                    reason_total = sum(
                        value for key, value in metrics.items() if key.startswith(f"{block}_reason_")
                    )
                    self.assertGreater(reason_total, 0)
                    self.assertEqual(metrics[f"{block}_total"], reason_total)
            self.assertEqual(metrics["candidates"], metrics["draft_total"] + metrics["explore_total"])

    def test_parquet_run_counts_each_session_user_pair(self) -> None:
        """Сессии с общим идентификатором учитываются отдельно для каждого пользователя."""
        with TemporaryDirectory() as temp_dir:
            input_dir = Path(temp_dir)
            output_dir = input_dir / "report"
            keys = pd.DataFrame(
                {
                    "session_id": [9_823_001] * 4,
                    "user_client_id": [7_010_081, 7_010_081, 7_010_082, 7_010_082],
                    "sku": [8_013_181, 8_013_182, 8_013_182, 8_013_181],
                }
            )
            ranked = keys.assign(
                pred_prob=[0.8, 0.3, 0.7, 0.1],
                rank=[1, 2, 1, 2],
                is_new_item=[0, 1, 0, 1],
                selected_for_draft=[1, 0, 1, 0],
            )
            features = keys.iloc[:2].assign(
                source_search=[1, 0],
                source_habit=0,
                source_cold=[0, 1],
                source_collab=0,
                candidate_raw_score=ranked["pred_prob"].iloc[:2],
                is_new_item=ranked["is_new_item"].iloc[:2],
            )
            catalog = pd.DataFrame(
                {
                    "sku": [8_013_181, 8_013_182],
                    "sku_name": ["Проба А", "Проба Б"],
                    "category": ["Фрукты", "Овощи"],
                }
            )
            ranked.set_index("user_client_id", drop=False).to_parquet(input_dir / "ranked.parquet")
            features.set_index("session_id", drop=False).to_parquet(input_dir / "features.parquet")
            catalog.to_parquet(input_dir / "catalog.parquet", index=False)

            result = _run_experiment(
                "--ranked-predictions", input_dir / "ranked.parquet",
                "--features", input_dir / "features.parquet",
                "--catalog", input_dir / "catalog.parquet",
                "--output-dir", output_dir,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
            summary = (output_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Parquet", summary)
            metrics_text = (output_dir / "metrics.json").read_text(encoding="utf-8")
            metrics = json.loads(metrics_text)
            expected = {
                "sessions": 2,
                "candidates": 4,
                "draft_total": 2,
                "explore_total": 2,
                "draft_reason_search": 1,
                "draft_reason_model_score": 1,
                "explore_reason_popular": 1,
                "explore_reason_model_score": 1,
            }
            self.assertEqual({key: metrics[key] for key in expected}, expected)
            for private_value in ("9823001", "7010081", "8013181", "Проба А"):
                self.assertNotIn(private_value, summary + metrics_text)

    def test_partial_parquet_arguments_fail_without_writing_report(self) -> None:
        """Неполный комплект файлов отклоняется до записи отчета."""
        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "report"
            result = _run_experiment(
                "--ranked-predictions", Path(temp_dir) / "ranked.parquet",
                "--output-dir", output_dir,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertFalse(output_dir.exists())
