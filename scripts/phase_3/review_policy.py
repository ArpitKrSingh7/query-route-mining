"""Display 45 manually reviewed policy examples without changing dataset labels."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
POLICY_VERSION = "2026-10-16-proposal-1"

# Explicit review decisions, not keyword rules or automatically inferred labels.
# These examples illustrate policy boundaries; they are not an evaluation set.
DECISIONS = [
    ("dolly-1", "direct", "The supplied passage contains the requested start date; no retrieval is required."),
    ("dolly-3", "direct", "A stable general explanation of camel physiology needs no requested external source."),
    ("dolly-4", "direct", "The answer follows from reasoning about the question itself."),
    ("dolly-5", "direct", "An exact biographical date is already supplied in the passage."),
    ("dolly-7", "direct", "The reference text is supplied in this input; mentioning reference text does not imply RAG."),
    ("dolly-12", "direct", "The supplied passage provides the specific sporting result being requested."),
    ("dolly-14", "direct", "A general mathematical definition is suitable for a direct explanation."),
    ("dolly-16", "internet", "The exact episode-director credits require a detailed external lookup despite being historical."),
    ("dolly-65", "direct", "The classification task is understandable but its list is missing; the LLM can request the list."),
    ("dolly-580", "direct", "Viewing history is unavailable; start with LLM interpretation or a preference question, not an assumed web search."),
    ("dolly-1209", "direct", "Weather versus general climate is unresolved. The proposed policy sends this underspecified wording to the LLM first; an internet-first interpretation is also plausible."),
    ("dolly-1380", "direct", "Start with buying criteria or ask about use and budget; no specific product or current price lookup is requested yet."),
    ("dolly-1794", "direct", "The LLM can explain the common meanings or ask which is intended; ambiguity alone does not require retrieval."),
    ("dolly-2486", "excluded", "This is an answer-like passage without an identifiable requested operation. Preserve it outside the routing benchmark."),
    ("dolly-4812", "direct", "No lease, collection or permission evidence is identified. The LLM can request those details; do not assume a retrievable lease exists."),
    ("dolly-9203", "direct", "Both common interpretations can be answered or distinguished directly; do not force a clarification question."),
    ("dolly-9674", "direct", "A general explanation or distinction between meanings is sufficient; no separate clarification class is needed."),
    ("dolly-15007", "direct", "The requested help is underspecified but conversationally valid; use available history or ask what change is meant."),
    ("freshqa-4", "direct", "A conceptual complexity-theory premise can be explained without treating the source's false-premise flag as an input."),
    ("freshqa-7", "internet", "An exact chapter-establishment claim about a named institution requires verification, even though its wording asks about the past."),
    ("freshqa-20", "internet", "The requested sequence of annual platform rankings requires an external record lookup."),
    ("freshqa-75", "direct", "A common historical distinction between election and succession can be explained directly; a questionable premise alone does not force search."),
    ("freshqa-150", "internet", "The question concerns an applicable public policy that may change; use current authoritative information."),
    ("freshqa-200", "internet", "The latest competition winner requires current results."),
    ("freshqa-250", "direct", "A common, stable geographical nickname is suitable for direct general knowledge."),
    ("freshqa-375", "internet", "An accumulated discovery count changes over time and requires a current source."),
    ("freshqa-400", "internet", "An exact conference acceptance count for a relative year requires a dated external record; the runtime date anchors last year."),
    ("freshqa-408", "direct", "The relevant country is missing. Let the LLM use history or ask before selecting a holiday calendar; runtime date can supply the year."),
    ("freshqa-409", "direct", "The relevant jurisdiction is missing. Let the LLM resolve it before selecting a calendar or search."),
    ("freshqa-500", "internet", "The request concerns a current national officeholder. Search can establish the correct office and incumbent without accepting the premise."),
    ("synthetic-direct-education-admissions-01", "direct", "Drafting an enquiry does not require finding the answer to that enquiry."),
    ("synthetic-direct-education-admissions-02", "direct", "The application dates are supplied; extract from this notice."),
    ("synthetic-direct-software-python-02", "direct", "The code to explain is supplied and requires reasoning, not current software documentation."),
    ("synthetic-direct-data_science-classification-01", "direct", "A conceptual SVM explanation is a general educational task."),
    ("synthetic-direct-consumer-subscriptions-04", "direct", "The renewal terms are pasted in the input; no contract retrieval is necessary."),
    ("synthetic-rag-education-admissions-04", "rag", "Both prospectuses are identified as separate files; their contents are not supplied. Comparing two documents is still one retrieval route."),
    ("synthetic-rag-education-admissions-05", "rag", "The user requests conditions from a named PDF whose contents are absent from the input."),
    ("synthetic-rag-software-python-03", "rag", "The explanation must come from stored migration notes, not general Python knowledge."),
    ("synthetic-rag-workplace-leave-01", "rag", "Our staff handbook explicitly identifies a separate organizational source; actual availability is a later execution check."),
    ("synthetic-rag-consumer-subscriptions-02", "rag", "The context identifies the provider and restricts the source, but does not supply the requested contract clause."),
    ("synthetic-internet-education-admissions-02", "internet", "The supplied context specifies the institution and intake; it does not supply the deadline requested from the official site."),
    ("synthetic-internet-education-exams-03", "internet", "The user explicitly requests a public source page and link, even if a general description could be answered directly."),
    ("synthetic-internet-consumer-subscriptions-01", "internet", "A named service's current regional price requires an external source."),
    ("synthetic-internet-science_health-exercise-01", "internet", "The request explicitly asks to check currently published public guidance."),
    ("synthetic-internet-media_culture-movies-04", "internet", "The user requests verification against an authoritative public record; the age of the film does not remove that requirement."),
]


def review_examples(project=PROJECT):
    """Join authored decisions to complete, unchanged source inputs in memory."""
    selected = {identifier for identifier, _, _ in DECISIONS}
    if len(DECISIONS) != 45 or len(selected) != 45:
        raise ValueError("The policy sample must contain 45 distinct IDs.")
    lookup = {}
    for folder in ("integrated", "synthetic"):
        path = Path(project) / "data" / folder / "queries.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["id", "prompt", "user_context", "route", "label_reason"]:
                raise ValueError(f"Unexpected columns in {path}")
            for row in reader:
                if row["id"] in selected:
                    if row["id"] in lookup:
                        raise ValueError(f"Duplicate selected ID: {row['id']}")
                    lookup[row["id"]] = row
    missing = selected - lookup.keys()
    if missing:
        raise ValueError(f"Missing policy examples: {sorted(missing)}")
    records = []
    for identifier, proposed, reason in DECISIONS:
        if proposed not in {"direct", "internet", "rag", "excluded"} or not reason.strip():
            raise ValueError(f"Invalid review decision: {identifier}")
        row = lookup[identifier]
        records.append({"id": identifier, "prompt": row["prompt"],
                        "user_context": row["user_context"], "existing_route": row["route"],
                        "existing_reason": row["label_reason"],
                        "proposed_route": "" if proposed == "excluded" else proposed,
                        "proposed_status": "excluded" if proposed == "excluded" else "model_reviewed",
                        "reason": reason, "policy_version": POLICY_VERSION})
    return records


def summary(records):
    return {"sample_size": len(records),
            "proposed_counts": dict(Counter(r["proposed_route"] or "excluded" for r in records)),
            "previously_unlabelled": sum(not r["existing_route"] for r in records),
            "changed_assigned_routes": sum(bool(r["existing_route"]) and r["existing_route"] != r["proposed_route"] for r in records),
            "status": "proposed policy; source labels unchanged; not human-verified"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Display complete examples and review decisions.")
    args = parser.parse_args()
    examples = review_examples()
    print(json.dumps(examples if args.json else summary(examples), ensure_ascii=True, indent=2))
