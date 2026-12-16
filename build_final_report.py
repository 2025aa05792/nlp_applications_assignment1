"""Create the Group 101 submission report from the supplied Word template."""

from copy import deepcopy
from pathlib import Path
from shutil import copy2

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "report_work" / "Assignment_1_Report_PS23_101.docx"
EVIDENCE = ROOT / "report_work" / "evidence"
OUTPUT = ROOT / "Group_101_Assignment_1_Report_Final.docx"


def replace_paragraph(paragraph, text):
    paragraph.clear()
    paragraph.add_run(text)


def replace_heading(paragraph, text):
    run_properties = None
    if paragraph.runs and paragraph.runs[0]._element.rPr is not None:
        run_properties = deepcopy(paragraph.runs[0]._element.rPr)

    paragraph.clear()
    run = paragraph.add_run(text)
    if run_properties is not None:
        run._element.insert(0, run_properties)


def remove_paragraph(paragraph):
    paragraph._element.getparent().remove(paragraph._element)


def add_figure(doc, image_path, caption):
    if not image_path.is_file():
        raise FileNotFoundError(f"Report evidence image not found: {image_path}")

    caption_paragraph = doc.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.keep_with_next = True
    caption_run = caption_paragraph.add_run(caption)
    caption_run.bold = True
    caption_run.font.size = Pt(9)

    image_paragraph = doc.add_paragraph()
    image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.add_run().add_picture(str(image_path), width=Inches(6.4))


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(f"Report template not found: {TEMPLATE}")

    copy2(TEMPLATE, OUTPUT)
    doc = Document(OUTPUT)

    roadmap_statuses = [
        "Completed",
        "Completed",
        "Completed",
        "Completed",
        "Completed",
        "Completed",
        "Completed, pending portal upload",
    ]
    for row_index, status in enumerate(roadmap_statuses, start=1):
        doc.tables[2].cell(row_index, 4).text = status

    # Fill the supplied Group 101 member details.
    member_two = doc.tables[0].rows[2].cells
    replace_paragraph(member_two[1].paragraphs[0], "MEENAKSHI VASHISTHA")
    replace_paragraph(member_two[2].paragraphs[0], "2025aa05129@wilp.bits-pilani.ac.in")

    member_four = doc.tables[0].rows[4].cells
    replace_paragraph(member_four[1].paragraphs[0], "Mrudhula Raya")
    replace_paragraph(member_four[2].paragraphs[0], "2025aa05839@wilp.bits-pilani.ac.in")
    replace_paragraph(
        member_four[3].paragraphs[0],
        "Pipeline B Judge Metrics, Report & Packaging: Implemented the LLM-as-a-Judge "
        "Faithfulness and Answer Relevance evaluation for RAG; finalized the evaluation "
        "notebook/script and metrics outputs; compiled the report evidence, README, and "
        "submission package guidance.",
    )

    paragraphs = doc.paragraphs
    replace_heading(paragraphs[7], "2. Objective and Dataset")
    replace_paragraph(
        paragraphs[9],
        "This work compares extractive question answering with conversational retrieval-augmented "
        "generation, evaluating ranking, answerability, evidence grounding, and responsiveness.",
    )
    replace_heading(paragraphs[23], "3. Project Workflow")
    replace_heading(paragraphs[25], "4. Implementation and Evaluation")
    replace_paragraph(
        paragraphs[27],
        "Pipeline B was executed in the BITS PRAYOGSHALA virtual lab using Ollama at "
        "http://localhost:11434, llama3.1:8b for generation and judging, and nomic-embed-text "
        "for retrieval embeddings. Representative execution evidence appears in section 4.4. "
        "Hardware/GPU specifications were not recorded in the supplied logs.",
    )
    replace_paragraph(
        paragraphs[29],
        "Metrics Summary (100 queries; token-F1 relevance threshold 0.5): Recall@K for K=1..10 "
        "was 0.17, 0.23, 0.26, 0.28, 0.33, 0.35, 0.38, 0.41, 0.45, and 0.46. "
        "MRR was 0.2418 and MAP was 0.2441. The Recall@K plot is included as "
        "outputs/recall_at_k_curve.png.",
    )
    replace_paragraph(
        paragraphs[30],
        "Critical Analysis 1 - Diminishing Returns: Recall continued to improve through K=10, "
        "but gains were generally small after K=5. The final increment from K=9 to K=10 was "
        "only 0.01, so a larger candidate pool has limited practical value beyond this point "
        "for this evaluation set.",
    )
    replace_paragraph(
        paragraphs[31],
        "Critical Analysis 2 - Confidence Calibration: Nine examples placed a gold answer at "
        "rank 2 or 3. The average top-1 confidence was 0.6798 when incorrect versus 0.6009 "
        "when correct, showing that high top-rank confidence was not reliably calibrated. "
        "The rank-aware metrics therefore reveal useful candidates that top-1 confidence alone misses.",
    )
    replace_paragraph(
        paragraphs[33],
        "Each QuAC example is handled against its own passage: overlapping chunks are embedded "
        "with nomic-embed-text and the top three cosine-similarity matches are passed to "
        "llama3.1:8b. A second verifier requires a direct answer supported by cited retrieved "
        "evidence; unsupported or uncited candidates become Unanswerable. In the 100-example "
        "rerun, 99 records completed and one failed during generation: Ollama timed out after "
        "180 seconds for C_207b6af621e445289ae79262dfc3f3cb_0_t1. This was an upstream RAG "
        "execution failure, not a failed judge call. Answerability accuracy on the 99 completed "
        "records was 81.82% (TN=68, FP=11, FN=7, TP=13; Unanswerable is the positive class).",
    )
    replace_paragraph(
        paragraphs[34],
        "M4 used llama3.1:8b at temperature 0. for two separate 1-5 JSON judgments. Faithfulness "
        "receives the question, answer, and retrieved chunks; Answer Relevance receives only the "
        "question and answer. The final set has 99 evaluated records and one skipped upstream "
        "generation failure. Mean Faithfulness was 4.9899/5 (0.9975 normalized); mean Answer "
        "Relevance was 3.5758/5 (0.6439 normalized). An earlier legacy notebook export recorded "
        "an Ollama HTTP 500 during judging for C_4815dacd72a145519e1abb7e2c90ca7d_0_t10; the "
        "final M4 output later judged that record successfully. The logged 500 does not expose a "
        "deeper server-side cause. These are automated judge scores, not proof of correctness: "
        "qualitative review found a false abstention that received full Faithfulness credit.",
    )
    paragraphs[35].insert_paragraph_before(
        "Faithfulness methodology and prompt: src/rag_evaluation.py uses retrieved_context when "
        "present (and falls back to the original passage only when retrieved chunks are absent). "
        "All 99 evaluated records had retrieved chunks, so the full original passage was not used "
        "for any final Faithfulness judgment. The system prompt says to judge only whether claims "
        "are supported by supplied evidence, use no outside knowledge, penalize invented or "
        "unsupported inferences, and give Unanswerable a high score only when the evidence lacks "
        "a direct answer. It requests JSON with an integer score from 1 to 5 and a brief reason."
    )
    paragraphs[35].insert_paragraph_before(
        "Answer Relevance methodology and prompt: the judge sees only the question and generated "
        "answer, not the evidence. It penalizes off-topic, evasive, redundant, and circular "
        "answers; it accepts concise direct facts and says a clear Unanswerable abstention should "
        "receive 4/5. Thus relevance assesses responsiveness, while evidence-based abstention "
        "quality belongs to Faithfulness."
    )
    paragraphs[35].insert_paragraph_before(
        "The difference between Faithfulness (4.9899/5) and Answer Relevance (3.5758/5) highlights "
        "that factual grounding does not necessarily guarantee responsiveness. The generated "
        "answers were generally supported by the retrieved evidence, but some failed to adequately "
        "address broad or context-dependent follow-up questions. This indicates that retrieval and "
        "grounding quality alone are insufficient to ensure a satisfactory QA system. The system "
        "must also interpret conversational intent and generate answers that directly satisfy the "
        "information need. Furthermore, the near-perfect Faithfulness score should be interpreted "
        "cautiously because the judge incorrectly awarded full credit to at least one false "
        "abstention despite supporting evidence being available."
    )
    paragraphs[35].insert_paragraph_before(
        'Qualitative audit: a high-scoring example asks "When was The Naked Truth released?"; '
        '"September 27, 2005" received 5/5 for both measures and is directly stated in retrieved '
        'evidence. A low-Relevance example asks "Are there any other interesting aspects about '
        'this article?"; the answer gives supported details about Diane Schuur and Stan Getz but '
        "received 1/5 for relevance. This points to difficulty with broad/context-dependent "
        "follow-ups (and possibly judge inconsistency). A borderline Faithfulness example says "
        "Dian Belmont is Sandy's aunt; the evidence calls Sandy Dian's nephew, while the judge "
        "deducted one point because the relation was not stated in that exact form."
    )
    paragraphs[35].insert_paragraph_before(
        "Unanswerable audit: 24 of 99 generated answers were Unanswerable; all 24 received "
        "Faithfulness 5/5 and Relevance 4/5, consistent with the prompt's clear-abstention rule "
        "but not proof that each abstention was warranted. There were 20 gold-unanswerable "
        "examples: 13 correct abstentions and 7 missed abstentions; 11 answerable examples were "
        'also incorrectly abstained upon. In one clear failure, "What was the first film he did '
        'in the US?" has "Flesh and Blood (1985)" explicitly in retrieved evidence, but the system '
        "answered Unanswerable. The judge nevertheless gave Faithfulness 5/5 and Relevance 4/5. "
        "This false abstention shows that the near-perfect Faithfulness mean is over-optimistic "
        "and must be read alongside these failures."
    )
    replace_paragraph(
        paragraphs[36],
        "Figures 1-5 show the lab execution, representative answerable and unanswerable cases, "
        "the final M4 evaluation summary, and saved evaluation outputs.",
    )
    replace_heading(paragraphs[35], "4.4 Representative Execution Evidence")

    for index in (3, 5, *range(12, 23), *range(37, 43)):
        remove_paragraph(paragraphs[index])

    figures = [
        ("lab_execution.png", "Figure 1. Pipeline B execution in the BITS PRAYOGSHALA lab."),
        ("answerable_example.png", "Figure 2. Answerable Pipeline B example with retrieved evidence."),
        ("unanswerable_example.png", "Figure 3. Unanswerable Pipeline B example."),
        ("final_m4_summary.png", "Figure 4. Final M4 evaluation summary: 99 evaluated, 1 skipped."),
        ("output_files.png", "Figure 5. Evaluation output files saved for the assignment."),
    ]
    for image_name, caption in figures:
        add_figure(doc, EVIDENCE / image_name, caption)

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
