"""一键重生成数据清洗表、五方案比较、共形评估、bundle、演示与系统指标。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
import scipy

from src import config
from src.data_loader import load_clean
from src.pipeline import build_artifacts
from src.predict import bundle_summary, load_bundle
from src.system_eval import benchmark_prediction, build_demo_outputs, run_robustness_suite


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tests", action="store_true", help="只生成结果，不执行 pytest")
    parser.add_argument("--benchmark-runs", type=int, default=3000)
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    df = load_clean()
    artifacts = build_artifacts(df)
    bundle = load_bundle()
    oof_df = pd.read_csv(config.RESULTS_DIR / "oof_predictions.csv", encoding="utf-8-sig", keep_default_na=False)

    robustness = run_robustness_suite(bundle)
    (config.RESULTS_DIR / "robustness_tests.json").write_text(
        json.dumps(robustness, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    measurements = benchmark_prediction(bundle, df, n_runs=args.benchmark_runs)
    (config.RESULTS_DIR / "measurements.json").write_text(
        json.dumps(measurements, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    demos = build_demo_outputs(bundle, df, oof_df)
    (config.RESULTS_DIR / "demo_outputs.json").write_text(
        json.dumps(demos, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 可复现的示例 JSONL（供 CLI 直接运行）。
    demo_input = [
        demos["success"]["input"],
        demos["uncertain"]["input"],
        demos["unseen_category"]["input"],
        demos["missing_field"]["input"],
    ]
    (ROOT / "data" / "demo_records.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in demo_input) + "\nNot-JSON",
        encoding="utf-8",
    )

    # 把系统级结果汇总到一份文件。
    system_summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundle": bundle_summary(bundle),
        "robustness": robustness,
        "measurements": measurements,
        "demos": demos,
        "data": {
            "rows": int(len(df)),
            "positives": int(df["target"].sum()),
            "negatives": int((df["target"] == 0).sum()),
            "company_counts": df["Company"].value_counts().to_dict(),
            "company_relief_rates": df.groupby("Company")["target"].mean().round(6).to_dict(),
        },
    }
    (config.RESULTS_DIR / "system_evaluation.json").write_text(
        json.dumps(system_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 运行测试；失败则整个一键脚本返回非零。
    test_info = {"ran": False, "returncode": None}
    if not args.skip_tests:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
        )
        (config.RESULTS_DIR / "pytest_output.txt").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        test_info = {"ran": True, "returncode": int(proc.returncode)}
        system_summary["tests"] = test_info
        (config.RESULTS_DIR / "system_evaluation.json").write_text(
            json.dumps(system_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            return int(proc.returncode)

    manifest = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "files": {},
    }
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.name != "run_manifest.json" and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and ".mplconfig" not in p.parts:
            manifest["files"][str(p.relative_to(ROOT))] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (config.RESULTS_DIR / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("DONE")
    print(json.dumps({"bundle": bundle_summary(bundle), "robustness_all_abstain": robustness["all_abstain"], "tests": test_info}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
