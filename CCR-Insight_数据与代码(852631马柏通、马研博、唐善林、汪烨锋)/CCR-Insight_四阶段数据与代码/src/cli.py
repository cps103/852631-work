"""命令行入口：读取 JSONL、批量预测并输出结构化 JSONL。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import sys as _sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

try:
    from . import config
    from .errors import BundleLoadError
    from .predict import load_bundle, predict
except ImportError:
    import config
    from errors import BundleLoadError
    from predict import load_bundle, predict


def run_cli(input_path: str | Path, output_path: str | Path | None = None, bundle_path: str | Path | None = None) -> list[dict]:
    bundle = load_bundle(bundle_path or config.BUNDLE_PATH)
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    results: list[dict] = []
    lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    for idx, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        request_id = f"cli-{idx:04d}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            results.append({
                "request_id": request_id,
                "decision": "ABSTAIN",
                "label": None,
                "label_name": None,
                "probability": None,
                "predictive_set": [0, 1],
                "reason": f"MALFORMED_JSON: {exc.msg}",
                "error_code": "MALFORMED_JSON",
                "defaults_used": [],
                "unseen_levels": [],
                "model_name": bundle.get("model_name"),
                "model_version": bundle.get("model_version"),
                "feature_version": bundle.get("feature_version"),
            })
            continue
        results.append(predict(record, bundle, request_id=request_id))
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CCR-Insight 单条/批量预测 CLI")
    parser.add_argument("--input", required=True, help="JSONL 输入文件")
    parser.add_argument("--output", help="输出 JSONL 文件；不填则打印到 stdout")
    parser.add_argument("--bundle", default=str(config.BUNDLE_PATH), help="模型 bundle 路径")
    args = parser.parse_args(argv)
    try:
        results = run_cli(args.input, args.output, args.bundle)
    except (BundleLoadError, FileNotFoundError) as exc:
        print(json.dumps({"decision": "ERROR", "reason": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if not args.output:
        for row in results:
            print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
