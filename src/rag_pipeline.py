"""
Part B: Two-stage generative RAG question-answering pipeline.

Stage 1 generates an answer from retrieved evidence.
Stage 2 checks that the answer is relevant and supported by that evidence.

The public RAGPipeline interface and existing result keys are preserved so
this file can be tested as an alternative to src/rag_pipeline.py.
"""

from src.llm_client import OllamaClient
from src.retriever import ContextRetriever


ANSWER_SYSTEM_PROMPT = """You are an evidence-grounded question-answering assistant.
Your task is to generate the best possible answer to the question
using only the supplied evidence.

Do not decide whether the question is answerable.
Do not output Unanswerable or NO_RELEVANT_EVIDENCE.
Do not use outside knowledge or invent facts.

For specific questions, extract the exact relevant fact.
For broad questions, summarize the relevant facts available.
Consider conversation history to understand the question.
Give a concise, direct answer.
If the evidence is limited, state only what it supports.
Give only the answer, without reasoning."""


VERIFICATION_SYSTEM_PROMPT = """You are a strict evidence-grounded answer verifier.

Your task is to determine whether the proposed answer directly and
accurately answers the exact question using only the supplied evidence.

IMPORTANT DISTINCTION:
Evidence that discusses the same person, place, event, or topic does
not necessarily support the proposed answer.

Apply the following checks:

1. EXACT QUESTION MATCH
Identify the specific fact requested by the question.
Do not accept an answer merely because it discusses the same topic.
The answer must address what was actually asked.

2. DIRECT EVIDENCE SUPPORT
Every factual claim in the proposed answer must be established by
the cited evidence.
The evidence must support the answer itself, not merely provide
background information related to it.

3. NO UNSUPPORTED INFERENCE
Do not infer that something happened merely because it was possible,
intended, preferred, considered, attempted, or discussed.
Do not convert an intention into an accomplished event.
Do not convert an association or circumstance into proof of a fact.

4. RESIDENCE
A preference for a location, employment opportunity, or professional
activity in a city does not establish residence there.
Require evidence that the person actually lived there.

5. DURATION
A start date alone does not establish a duration.
A related event, such as the birth of a child, does not establish
the end date of a marriage.
Require evidence sufficient to establish the requested duration.

6. CAUSE AND REASON
Questions asking why, what made, or what caused require evidence
that establishes the stated reason or causal relationship.
Related political events, circumstances, or opinions are not
sufficient by themselves.

7. HISTORICAL EVENTS
Distinguish clearly between willingness to return, plans to return,
attempts to return, invitations to return, and an actual return.
Do not claim that someone ended an exile unless the evidence
establishes that event.

8. BROAD QUESTIONS
For broad questions, a concise summary of relevant facts is acceptable.
Each factual statement in the summary must still be supported.

9. COMPLETE ANSWER REQUIREMENT
The proposed answer must provide the essential information requested
by the question.

If the question asks for a duration, a start date alone is insufficient.
If the question asks whether an event happened, related intentions,
plans, or preferences do not establish that it happened.
If the question asks for a person's residence, regional origin or
employment preferences do not establish actual residence.

10. ABSENCE OF EVIDENCE
Do not mark an answer SUPPORTED merely because it correctly describes
what is missing from the retrieved evidence.

For example:
- Question: Did X make an impression on the president?
- Proposed answer: The evidence does not mention this event.
- Decision: NOT_SUPPORTED.

The proposed answer is NOT_SUPPORTED because it does not establish
whether the event actually happened.

Only when the question explicitly asks what the retrieved evidence
mentions or does not mention may such an answer be considered.

11. EXPLICIT NEGATIVE EXAMPLES
Apply these decisions consistently:

Example A:
Question: Did the person live elsewhere before moving to Minneapolis?
Evidence: He hoped for a position on his native East Coast.
Answer: Yes, he lived elsewhere.
Decision: NOT_SUPPORTED.
Reason: Native region and job preference do not establish actual residence.

Example B:
Question: How long did the marriage last?
Evidence: The couple married in summer 1998.
Answer: They married in summer 1998.
Decision: NOT_SUPPORTED.
Reason: The evidence does not establish when the marriage ended.

Example C:
Question: Did the person make an impression on the president?
Evidence: No information about this event.
Answer: The evidence does not mention the event.
Decision: NOT_SUPPORTED.
Reason: The answer does not establish whether the event happened.

FINAL DECISION:
Ask yourself:
- Does the answer address the exact question?
- Does the cited evidence directly establish the answer?
- Have I confused a related circumstance with proof?
- Have I accepted an assumption that the evidence does not establish?
- Are all factual claims supported?

If an essential fact is missing, return NOT_SUPPORTED.
When uncertain, return NOT_SUPPORTED.

If supported, cite only evidence chunks that directly support
the answer. Do not cite merely related evidence.

Return exactly one of these formats:
SUPPORTED: [Evidence 1]
SUPPORTED: [Evidence 1], [Evidence 3]
NOT_SUPPORTED

Use only evidence numbers actually supplied.
Do not invent evidence numbers.
"""


class RAGPipeline:
    """Retrieve evidence, generate a candidate answer, and verify its grounding."""

    def __init__(self, ollama_client=None, retriever=None, top_k=3, temperature=0):
        self.client = ollama_client or OllamaClient(chat_model="llama3.1:8b")
        self.retriever = retriever or ContextRetriever(
            ollama_client=self.client,
            top_k=top_k,
        )
        self.top_k = top_k
        self.temperature = temperature

    @staticmethod
    def _format_evidence(retrieved):
        return "\n\n".join(
            f"[Evidence {index + 1}]\n{item['text']}"
            for index, item in enumerate(retrieved)
        )

    def answer_question(self, question, context, question_with_history=None):
        """Return an answer, retrieved chunks, scores, and verification status."""
        if not question or not str(question).strip():
            raise ValueError("question must be a non-empty string.")

        if not context or not str(context).strip():
            return {
                "answer": "Unanswerable",
                "retrieved_context": [],
                "retrieval_scores": [],
                "is_unanswerable": True,
                "verification": "NOT_SUPPORTED",
            }

        retrieval_query = question_with_history or question
        retrieved = self.retriever.retrieve(
            context=context,
            question=retrieval_query,
            top_k=self.top_k,
        )

        if not retrieved:
            return {
                "answer": "Unanswerable",
                "retrieved_context": [],
                "retrieval_scores": [],
                "is_unanswerable": True,
                "verification": "NOT_SUPPORTED",
            }

        evidence = self._format_evidence(retrieved)

        # Stage 1: Generate an answer using the question and conversation history.
        answer_prompt = f"""Conversation history:
{question_with_history or "No previous conversation."}

Retrieved evidence:
{evidence}

Current question:
{question}

Instructions:
1. Consider the conversation history to understand what has already
   been discussed.
2. Identify additional relevant facts in the retrieved evidence.
3. For broad questions such as "What else is interesting?",
   summarize important facts that have not already been covered.
4. Do not repeat only the previous answer.
5. Use only the retrieved evidence. Do not invent facts.
6. Provide the best answer supported by the retrieved evidence.
7. Do not make an answerability decision. A separate verification stage
   will check whether your answer is supported.

Answer:"""

        generated = self.client.chat(
            prompt=answer_prompt,
            system_prompt=ANSWER_SYSTEM_PROMPT,
            temperature=self.temperature,
        )
        candidate_answer = (generated or "").strip().strip('"').strip("'")
        print("\n[DEBUG] STAGE 1 CANDIDATE:", candidate_answer)

        if not candidate_answer or candidate_answer.upper().rstrip(".") in {
            "NO_RELEVANT_EVIDENCE",
            "UNANSWERABLE",
        }:
            final_answer = "Unanswerable"
            verification = "NOT_SUPPORTED"
        else:
            # Stage 2: Verify both relevance to the exact question and grounding.
            verification_prompt = f"""Evidence:
{evidence}

Question:
{question}

Proposed answer:
{candidate_answer}

Does the proposed answer directly answer the question?
Are its factual claims supported by the evidence?

For broad questions, a relevant summary is acceptable.

If supported, identify the evidence chunks that directly support it.

Return exactly:
SUPPORTED: [Evidence 1]
or:
SUPPORTED: [Evidence 1], [Evidence 3]
or:
NOT_SUPPORTED

Do not invent evidence numbers."""

            verification_response = self.client.chat(
                prompt=verification_prompt,
                system_prompt=VERIFICATION_SYSTEM_PROMPT,
                temperature=0,
            )

            print("\n[DEBUG] STAGE 2 VERIFIER RESPONSE:", repr(verification_response))

            import re

            verification_text = (verification_response or "").strip()

            # Find the final standalone decision, even if Llama
            # provides an explanation before it.
            decision_matches = re.findall(
                r"^\s*(SUPPORTED\s*:\s*.+|NOT_SUPPORTED)\s*$",
                verification_text,
                flags=re.IGNORECASE | re.MULTILINE,
            )

            final_decision = (
                decision_matches[-1].strip()
                if decision_matches else ""
            )

            supported_match = re.fullmatch(
                r"SUPPORTED\s*:\s*(.+)",
                final_decision,
                flags=re.IGNORECASE,
            )

            cited_numbers = (
                [
                    int(number)
                    for number in re.findall(
                        r"\[Evidence\s+(\d+)\]",
                        supported_match.group(1),
                        flags=re.IGNORECASE,
                    )
                ]
                if supported_match else []
            )

            valid_references = (
                bool(cited_numbers)
                and all(1 <= number <= len(retrieved) for number in cited_numbers)
            )

            verification = (
                "SUPPORTED" if valid_references else "NOT_SUPPORTED"
            )

            # Additional deterministic safeguards
            if verification == "SUPPORTED":
                question_lower = question.lower()
                answer_lower = candidate_answer.lower()

                # Rule 1: A duration question requires duration information.
                duration_question = (
                    "how long" in question_lower
                    and any(term in question_lower for term in [
                        "married", "relationship", "marriage", "last"
                    ])
                )

                duration_indicators = [
                    r"\bfor\s+\d+\s+(?:years?|months?|weeks?|days?)\b",
                    r"\b\d+\s+(?:years?|months?|weeks?|days?)\b",
                    r"\bfrom\s+.{1,50}\s+to\s+.{1,50}",
                    r"\bbetween\s+.{1,50}\s+and\s+.{1,50}",
                    r"\buntil\s+\w+",
                ]

                has_duration = any(
                    re.search(pattern, answer_lower)
                    for pattern in duration_indicators
                )

                if duration_question and not has_duration:
                    verification = "NOT_SUPPORTED"
                    print(
                        "[DEBUG] DURATION CHECK: Rejected incomplete duration answer."
                    )

                # Rule 2: Do not accept absence-of-evidence statements
                # as answers to factual questions.
                absence_patterns = [
                    r"there is no mention of",
                    r"there is no evidence of",
                    r"the evidence does not mention",
                    r"not mentioned in the retrieved evidence",
                    r"no information about .* in the evidence",
                ]

                is_absence_statement = any(
                    re.search(pattern, answer_lower)
                    for pattern in absence_patterns
                )

                if is_absence_statement:
                    verification = "NOT_SUPPORTED"
                    print(
                        "[DEBUG] ABSENCE CHECK: Rejected absence-of-evidence answer."
                    )

                # Rule 3: A family question requires an actual family relationship.
                family_question = any(
                    term in question_lower
                    for term in ["family", "relatives", "parents"]
                )

                family_relationship_terms = [
                    "father", "mother", "parent", "son", "daughter",
                    "child", "children", "wife", "husband", "spouse",
                    "brother", "sister", "sibling", "grandfather",
                    "grandmother", "uncle", "aunt"
                ]

                has_family_relationship = any(
                    term in answer_lower
                    for term in family_relationship_terms
                )

                if family_question and not has_family_relationship:
                    verification = "NOT_SUPPORTED"
                    print(
                        "[DEBUG] FAMILY CHECK: No family relationship identified."
                    )

            print("[DEBUG] CITED EVIDENCE NUMBERS:", cited_numbers)
            print("[DEBUG] VALID EVIDENCE REFERENCES:", valid_references)

            final_answer = (
                candidate_answer if verification == "SUPPORTED" else "Unanswerable"
            )

        return {
            "answer": final_answer,
            "retrieved_context": [item["text"] for item in retrieved],
            "retrieval_scores": [float(item["score"]) for item in retrieved],
            "is_unanswerable": final_answer == "Unanswerable",
            "verification": verification,
        }

    def __call__(self, question, context, question_with_history=None):
        return self.answer_question(
            question=question,
            context=context,
            question_with_history=question_with_history,
        )


if __name__ == "__main__":
    # Smoke test: Ollama must be running and both models must be downloaded.
    pipeline = RAGPipeline()
    sample_context = (
        "The University of Oxford is a collegiate research university in Oxford, "
        "England. It is the oldest university in the English-speaking world."
    )
    result = pipeline.answer_question(
        question="Where is the University of Oxford located?",
        context=sample_context,
    )
    print("Answer:", result["answer"])
    print("Verification:", result["verification"])
    print("Retrieved chunks:", len(result["retrieved_context"]))
