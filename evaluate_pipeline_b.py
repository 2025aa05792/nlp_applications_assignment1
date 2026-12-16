"""Run M4 LLM-as-a-Judge metrics over Pipeline B prediction JSON."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.llm_client import OllamaClient
from src.rag_evaluation import evaluate_pipeline_b


def load_predictions(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("predictions") or data.get("records") or data.get("data")
    if not isinstance(data, list):
        raise ValueError("Predictions must be a JSON list (or contain predictions/records/data).")
    return data


def main():
    parser = argparse.ArgumentParser(description="Evaluate Pipeline B with an Ollama LLM judge.")
    parser.add_argument("--input", default="outputs/pipeline_b_predictions.json")
    parser.add_argument("--details-output", default="outputs/pipeline_b_judge_results.json")
    parser.add_argument("--summary-output", default="outputs/pipeline_b_judge_metrics.json")
    parser.add_argument("--limit", type=int, default=None, help="Optional small smoke-test limit.")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--judge-model", default="llama3.1:8b")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds to wait for each local judge response.")
    parser.add_argument("--retries", type=int, default=2, help="Retries for a timed-out judge response.")
    parser.add_argument("--resume", action="store_true", help="Continue from compatible rows already saved in the details output.")
    args = parser.parse_args()

    records = load_predictions(Path(args.input))
    if args.limit is not None:
        records = records[:args.limit]
    details_path = Path(args.details_output)
    summary_path = Path(args.summary_output)
    initial_rows = []
    if args.resume and details_path.exists():
        saved = json.loads(details_path.read_text(encoding="utf-8"))
        initial_rows = saved.get("per_example") or []
        completed_ids = {row.get("example_id") for row in initial_rows}
        records = [record for record in records if record.get("example_id") not in completed_ids]
        print(f"Resuming: keeping {len(initial_rows)} completed rows; {len(records)} records remain.")
    client = OllamaClient(
        base_url=args.ollama_url,
        chat_model=args.judge_model,
        timeout=args.timeout,
    )
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "judge_model": args.judge_model,
        "ollama_url": args.ollama_url,
        "input": args.input,
        "rubric": "Faithfulness is judged against retrieved evidence; relevance is judged from question and answer only.",
    }
    details_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    def checkpoint(partial_result):
        partial_result["metadata"] = metadata
        details_path.write_text(
            json.dumps(partial_result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    result = evaluate_pipeline_b(
        records,
        client,
        retries=args.retries,
        progress_callback=checkpoint,
        initial_rows=initial_rows,
    )
    result["metadata"] = metadata
    details_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_payload = {"metadata": result["metadata"], **result["summary"]}
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
