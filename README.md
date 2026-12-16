# Advanced NLP Assignment 1 - Group 101

This repository implements and evaluates two Question Answering approaches on a reproducible QuAC subset:

| Part | Pipeline | Deliverable |
| --- | --- | --- |
| A | Extractive QA (RoBERTa) | Top-K spans, confidence scores, no-answer flag, Recall@K/MRR/MAP |
| B | Generative RAG (Ollama) | Retrieval, grounded answer generation, Unanswerable handling, LLM-as-a-Judge metrics |

## Repository guide

- `Part_A_Pipeline_M1.ipynb`, `part_a_extractive_qa.py`: Pipeline A and data preparation.
- `Part_A_Evaluation.py`, `src/evaluation.py`: Pipeline A metrics and Recall@K chart.
- `Part_B_Pipeline.ipynb`, `part_b_rag_qa.py`: Pipeline B execution.
- `evaluate_pipeline_b.py`, `src/rag_evaluation.py`: M4 faithfulness and answer-relevance evaluation.
- `outputs/`: evaluation subset and generated artifacts. Pipeline B outputs are created only after an Ollama-backed run.

## Setup

Use Python 3.10+ and install dependencies:

```bash
pip install -r requirements.txt
```

Pipeline B uses a local or lab-hosted Ollama server. Install/pull an embedding model and a chat model compatible with your machine, for example:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
ollama serve
```

The code defaults to `http://localhost:11434`. The judge may use the same chat model as the RAG pipeline, but the model name must be recorded in the report.

## Run Pipeline B and M4 evaluation

First perform a small smoke test, then run the full selected evaluation set:

```bash
python part_b_rag_qa.py --limit 3 --output outputs/pipeline_b_predictions.json --log outputs/pipeline_b_execution_log.txt
python evaluate_pipeline_b.py --input outputs/pipeline_b_predictions.json --limit 3
```

For the agreed final set, save predictions and M4 results under the final-run filenames:

```bash
python part_b_rag_qa.py --output outputs/pipeline_b_100_rerun.json --log outputs/pipeline_b_100_rerun.log
python evaluate_pipeline_b.py --input outputs/pipeline_b_100_rerun.json --details-output outputs/pipeline_b_final_judge_results.json --summary-output outputs/pipeline_b_final_judge_metrics.json --judge-model llama3.1:8b
```

The final evaluator writes:

- `outputs/pipeline_b_final_judge_metrics.json`: final mean Faithfulness and Answer Relevance scores on 1-5 and normalized 0-1 scales.
- `outputs/pipeline_b_final_judge_results.json`: per-example scores, reasons, raw judge responses, and skipped records for auditability.

Faithfulness is judged strictly against the retrieved chunks passed to answer generation. Answer Relevance sees only the question and generated answer, so it cannot award relevance merely because an answer matches related context. Both prompts use temperature 0 and require 1-5 JSON scores.

The generic `outputs/pipeline_b_judge_metrics.json` and `outputs/pipeline_b_judge_results.json` are three-record smoke-test artifacts, not final results. The older `outputs/pipeline_b_predictions.json` and `outputs/pipeline_b_execution_log.txt` are a partial run that stopped at record 83. These legacy files are left in the workspace but excluded from `101.zip`; use the 100-record rerun and `pipeline_b_final_judge_*` files for the submitted scores.

## Reviewed final M4 run

The final 100-record rerun is `outputs/pipeline_b_100_rerun.json`: 99 RAG executions succeeded and one Ollama request timed out. The final M4 evaluation in `outputs/pipeline_b_final_judge_results.json` judged all 99 successful records and skipped that upstream execution failure (there was no failed judge call). Mean Faithfulness was 4.9899/5 (0.9975 normalized) and mean Answer Relevance was 3.5758/5 (0.6439 normalized). The corresponding metrics are in `outputs/pipeline_b_final_judge_metrics.json`; `part_b_judge_results.json` and `.csv` mirror these 99 successful judgments.

Treat the near-perfect Faithfulness mean cautiously: qualitative review found an answerable question (“What was the first film he did in the US?”) answered as `Unanswerable` even though the retrieved evidence identifies *Flesh and Blood (1985)*. The judge still awarded Faithfulness 5/5. See section 4.3 of `Group_101_Assignment_1_Report_Final.docx` for the qualitative audit and unanswerable analysis.

An earlier legacy notebook export recorded one Ollama HTTP 500 while judging a different record; that record succeeded in the final M4 evaluation. The 500 response does not include a deeper server-side cause. The older screenshot in `outputs/PartC_Screenshots.docx` is labeled as superseded.

Build the Word report with `python build_final_report.py`. It uses the assignment template at `report_work/Assignment_1_Report_PS23_101.docx`.

## Final submission checklist

- Run Pipeline B on the agreed evaluation set with Ollama/LM Studio available; do not treat an error-only output as a result.
- Copy the actual aggregate judge scores and representative failure cases from the two judge JSON files into the Group 101 report.
- Add screenshots of answerable and Unanswerable Pipeline B examples, plus BITS CSIS/PRAYOGSHALA usage (or the required blocker evidence).
- Fill the missing member names/IDs/contributions in the report and verify the report's Part B text matches the model and sample size actually used.
- Include this repository, report, screenshots, logs, and output JSONs in `101.zip`. Do not include local virtual environments, caches, secrets, or model files.

## Tests

```bash
python -m unittest discover -s tests -v
```
