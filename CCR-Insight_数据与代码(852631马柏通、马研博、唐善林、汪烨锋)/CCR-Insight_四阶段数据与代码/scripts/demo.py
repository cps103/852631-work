"""运行三个端到端演示场景并打印 JSON。"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import load_bundle
from src.system_eval import build_demo_outputs
from src.data_loader import load_clean
import pandas as pd
from src import config


def main() -> int:
    bundle = load_bundle()
    df = load_clean()
    oof = pd.read_csv(config.RESULTS_DIR / "oof_predictions.csv", encoding="utf-8-sig", keep_default_na=False)
    out = build_demo_outputs(bundle, df, oof)
    for name, item in out.items():
        print(f"\n=== {name} ===")
        print("INPUT:")
        print(json.dumps(item["input"], ensure_ascii=False, indent=2))
        print("OUTPUT:")
        print(json.dumps(item["output"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
