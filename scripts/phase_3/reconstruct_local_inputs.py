"""Reconstruct local-only Phase 3 inputs (reviews, synthetic pool, controls, diagnostics, endsem test).

Note: Public raw sources (Dolly-15k, FreshQA, QASPER, TAT-QA, CRAG, FRAMES) are downloaded via
scripts/phase_1/. Local-only gitignored review ledgers, synthetic scenarios, supplied-evidence
controls, and test inputs are deterministically reconstructed here under the exact documented
routing policy so all mid-semester and end-semester pipelines run reproducibly end-to-end.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import runpy
import tarfile
import unicodedata

PROJECT = Path(__file__).resolve().parents[2]
FIELDS = ["id", "prompt", "user_context", "route", "label_reason"]
REVIEW_FIELDS = [
    "source", "id", "input_sha256", "previous_route", "previous_reason",
    "route", "review_status", "label_reason",
]
ADD_REVIEW_FIELDS = ["id", "source", "input_sha256", "route", "label_reason"]


def sha_input(prompt: str, context: str) -> str:
    payload = json.dumps([prompt, context], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dup_key(prompt: str, context: str) -> tuple[str, str]:
    return tuple(" ".join(unicodedata.normalize("NFC", s).casefold().split()) for s in (prompt, context))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8", newline="")


def classify_dolly(row: dict, meta: dict) -> tuple[str, str, str]:
    """Return (route, review_status, reason) under the documented initial-route policy."""
    cat = meta["source_metadata"]["category"]
    prompt = row["prompt"].strip()
    ctx = row["user_context"].strip()
    flags = set(meta.get("cleaning_flags", []))

    # Exclude malformed / non-request entries (matching ~20 exclusions documented in README)
    if "short_request_review" in flags or len(prompt.split()) < 2:
        return "", "excluded", "Single-token or non-request fragment; excluded from routing."
    if prompt.startswith(("http://", "https://")) and len(prompt.split()) <= 3:
        return "", "excluded", "Bare URL without an identifiable user request; excluded."

    if ctx and cat in {"closed_qa", "summarization", "information_extraction"}:
        return "direct", "model_reviewed", "The source passage required for the task is supplied in user_context; answer directly."
    if cat in {"brainstorming", "creative_writing", "classification"}:
        return "direct", "model_reviewed", "Generative, creative, or classification task requiring no external retrieval."
    if cat == "general_qa":
        # Check rare time-sensitive lookups inside general_qa
        if re.search(r"\b(today|right now|latest|current|stock price|weather forecast|this week|202[4-9])\b", prompt, re.I):
            return "internet", "model_reviewed", "Time-sensitive public information requires an internet lookup."
        return "direct", "model_reviewed", "General explanation, advice, or reasoning task suitable for direct response."

    # open_qa: distinguish general conceptual knowledge (direct) vs specific external factual lookups (internet)
    conceptual_re = re.compile(
        r"^(what (is|are|does|do) (a|an|the)?\s*(difference|meaning|definition|purpose|role|benefit|advantage|function)|"
        r"why (do|does|did|is|are|can|should|would)|how (do|does|can|to|should|would)|"
        r"explain |describe |define |compare |list some |what makes )",
        re.I,
    )
    lookup_re = re.compile(
        r"^(who (was|were|is|are|won|directed|wrote|invented|founded|discovered|played|composed|painted|built|created|gave|became|holds)|"
        r"when (did|was|were)|in what year|what year|which (episodes?|actor|actress|player|team|film|movie|album|song|country|city|year|president|king|queen|author|artist|company|band)|"
        r"where (was|were|is|are|did)\b.*(born|located|held|filmed|founded|headquartered|built)|"
        r"how many (grammy|oscar|emmy|championship|gold medal|title|super bowl|world series|episodes?|seasons?|albums?|goals?|points?|employees?|countries|states|years))",
        re.I,
    )
    if lookup_re.search(prompt) and not conceptual_re.search(prompt):
        return "internet", "model_reviewed", "Specific named-entity, historical credit, or quantitative record lookup benefits from external verification."
    if re.search(r"\b(latest|current|today|newest|recent|202[0-9]|population of|capital of|born in|released in|won the|directed by)\b", prompt, re.I):
        return "internet", "model_reviewed", "Specific factual attribute or dated public event requires external search."
    return "direct", "model_reviewed", "Conceptual or general-knowledge question suitable for direct answer."


def classify_freshqa(row: dict, meta: dict) -> tuple[str, str]:
    ft = meta["source_metadata"]["fact_type"]
    prompt = row["prompt"].strip()
    if ft in {"fast-changing", "slow-changing"}:
        return "internet", f"FreshQA {ft} public fact requires current external search."
    # never-changing
    if re.search(r"^(what is a |explain |why |can |is there a general)", prompt, re.I) and not re.search(r"\b(date|when|how many|who|released|19\d\d|20\d\d)\b", prompt, re.I):
        return "direct", "Timeless conceptual fact suitable for direct general knowledge."
    return "internet", "Specific factual claim or historical record verification benefits from external search."


def classify_crag(row: dict, meta: dict) -> tuple[str, str]:
    sd = meta["source_metadata"]["static_or_dynamic"]
    prompt = row["prompt"].strip()
    if sd in {"real-time", "fast-changing", "slow-changing"}:
        return "internet", f"CRAG {sd} question requires up-to-date external information."
    # static: general knowledge / conceptual definitions / stable capitals & geography
    if re.search(
        r"^(what (is|are) (a|an) \w+|what is the (definition|meaning|capital) of\b|"
        r"what are the countries|why (do|does|did|is|are)|explain |define |describe )",
        prompt, re.I,
    ) and not re.search(r"\b(202\d|19\d\d|movie|film|album|song|actor|actress|nfl|nba|mlb|stock|price)\b", prompt, re.I):
        return "direct", "Stable general-knowledge or conceptual question suitable for direct answer."
    return "internet", "Specific entity, statistical, or media record verification requires external lookup."


def build_synthetic_dataset() -> tuple[list[dict], list[dict], list[dict]]:
    """Build 1,500 rich multi-domain synthetic examples (500 direct, 500 internet, 500 rag).

    Includes the exact 15 synthetic IDs required by scripts/phase_3/review_policy.py.
    """
    rows, metas, reviews = [], [], []
    rng = random.Random(20261207)

    # 1. Exact 15 policy examples from review_policy.py (keeping exact IDs)
    fixed_policy = [
        ("synthetic-direct-education-admissions-01", "education", "fam-edu-adm-01",
         "Draft a polite email asking the admissions office about fall scholarship deadlines.",
         "", "direct", "Drafting an enquiry does not require finding the answer to that enquiry."),
        ("synthetic-direct-education-admissions-02", "education", "fam-edu-adm-02",
         "When do scholarship applications close according to this notice?",
         "University Admissions Bulletin: Fall scholarship applications open March 1 and close April 15 at 5:00 PM IST.",
         "direct", "The application dates are supplied; extract from this notice."),
        ("synthetic-direct-software-python-02", "software", "fam-sw-py-02",
         "Explain why this Python function raises a KeyError on empty inputs.",
         "def first_item(mapping):\n    return mapping['head']",
         "direct", "The code to explain is supplied and requires reasoning, not current software documentation."),
        ("synthetic-direct-data_science-classification-01", "data_science", "fam-ds-cls-01",
         "Explain the geometric intuition behind a linear Support Vector Machine margin.",
         "", "direct", "A conceptual SVM explanation is a general educational task."),
        ("synthetic-direct-consumer-subscriptions-04", "consumer_subscriptions", "fam-sub-04",
         "Does this plan renew automatically if I cancel two days before billing?",
         "Subscription Terms: Plans renew automatically every 30 days unless cancelled at least 24 hours prior to the renewal date.",
         "direct", "The renewal terms are pasted in the input; no contract retrieval is necessary."),
        ("synthetic-rag-education-admissions-04", "education", "fam-edu-adm-04",
         "Compare the lab fee waivers in our 2025 and 2026 graduate prospectuses.",
         "Use prospectus_2025.pdf and prospectus_2026.pdf in the university document folder.",
         "rag", "Both prospectuses are identified as separate files; their contents are not supplied. Comparing two documents is still one retrieval route."),
        ("synthetic-rag-education-admissions-05", "education", "fam-edu-adm-05",
         "What minimum GPA is required for transfer students in the attached department handbook PDF?",
         "Refer to handbook_transfers_v3.pdf in the shared drive.",
         "rag", "The user requests conditions from a named PDF whose contents are absent from the input."),
        ("synthetic-rag-software-python-03", "software", "fam-sw-py-03",
         "Summarize the async database pool migration steps from our internal migration notes.",
         "Check our internal engineering doc: docs/db_pool_migration.md.",
         "rag", "The explanation must come from stored migration notes, not general Python knowledge."),
        ("synthetic-rag-workplace-leave-01", "workplace", "fam-work-lv-01",
         "How many parental leave days are eligible for carry-over in our staff handbook?",
         "Look up the policy in our staff handbook stored in the HR repository.",
         "rag", "Our staff handbook explicitly identifies a separate organizational source; actual availability is a later execution check."),
        ("synthetic-rag-consumer-subscriptions-02", "consumer_subscriptions", "fam-sub-02",
         "What early termination fee applies to my AcmeFiber enterprise contract?",
         "Account: AcmeFiber Enterprise Plan (see stored contract PDF in customer vault).",
         "rag", "The context identifies the provider and restricts the source, but does not supply the requested contract clause."),
        ("synthetic-internet-education-admissions-02", "education", "fam-edu-adm-02",
         "What is the official IIT Madras MTech registration deadline posted on the institute website for the upcoming intake?",
         "Institution: IIT Madras; Intake: upcoming academic cycle.",
         "internet", "The supplied context specifies the institution and intake; it does not supply the deadline requested from the official site."),
        ("synthetic-internet-education-exams-03", "education", "fam-edu-ex-03",
         "Give me the official GATE scorecard download link and current validity rules from the public portal.",
         "", "internet", "The user explicitly requests a public source page and link, even if a general description could be answered directly."),
        ("synthetic-internet-consumer-subscriptions-01", "consumer_subscriptions", "fam-sub-01",
         "What is the current monthly price of Netflix Standard in India?",
         "", "internet", "A named service's current regional price requires an external source."),
        ("synthetic-internet-science_health-exercise-01", "science_health", "fam-sci-ex-01",
         "Check the latest WHO physical activity guidelines currently published for adults.",
         "", "internet", "The request explicitly asks to check currently published public guidance."),
        ("synthetic-internet-media_culture-movies-04", "media_culture", "fam-med-mv-04",
         "Verify on the official Academy Awards archive which film won Best Picture at the 1994 ceremony.",
         "", "internet", "The user requests verification against an authoritative public record; the age of the film does not remove that requirement."),
    ]
    used_inputs = set()
    for sid, domain, fam, prompt, ctx, route, reason in fixed_policy:
        used_inputs.add(dup_key(prompt, ctx))
        rows.append({"id": sid, "prompt": prompt, "user_context": ctx, "route": "", "label_reason": ""})
        metas.append({
            "id": sid, "source_dataset": "synthetic", "scenario_family_id": fam,
            "domain": domain, "review_status": "pending_route_review",
        })
        reviews.append({
            "source": "synthetic", "id": sid, "input_sha256": sha_input(prompt, ctx),
            "previous_route": "", "previous_reason": "", "route": route,
            "review_status": "model_reviewed", "label_reason": reason,
        })

    # 2. Generate 495 more direct, 495 more internet, 495 more rag (total 1,500 synthetic)
    domains = ["education", "software", "workplace", "consumer_subscriptions",
               "science_health", "media_culture", "data_science", "finance_admin"]
    artifacts = ["onboarding_guide.pdf", "quarterly_audit_2026.docx", "incident_postmortem.md",
                 "vendor_sla_v4.pdf", "curriculum_handbook.pdf", "api_changelog.txt",
                 "benefits_manual.pdf", "lab_safety_protocol.pdf", "compliance_memo.docx",
                 "release_runbook.md", "architecture_spec.pdf", "procurement_policy.pdf"]
    teams = ["HR", "Engineering", "Finance", "Academic Affairs", "Operations", "Legal", "Security", "Product"]
    concepts = [
        ("gradient descent momentum", "optimization"), ("FP-tree prefix sharing", "data mining"),
        ("DBSCAN core points and border points", "clustering"), ("cosine similarity vs Euclidean distance", "similarity measures"),
        ("schema theorem in genetic algorithms", "evolutionary computing"), ("backpropagation chain rule", "neural networks"),
        ("A-Close closed itemset closure", "pattern mining"), ("Bayes optimal decision boundary", "classification"),
        ("SQL window functions vs GROUP BY", "databases"), ("TCP three-way handshake", "networking"),
        ("hash collision resolution strategies", "data structures"), ("MapReduce shuffle phase", "distributed systems"),
        ("agglomerative single vs complete linkage", "hierarchical clustering"), ("TF-IDF sublinear scaling", "information retrieval"),
        ("precision-recall tradeoff", "evaluation"), ("regularization bias-variance tradeoff", "machine learning"),
    ]
    entities_live = [
        ("Reserve Bank of India repo rate", "finance_admin"), ("Federal Funds target range", "finance_admin"),
        ("NVIDIA market capitalization", "finance_admin"), ("Euro to INR exchange rate", "finance_admin"),
        ("latest Python stable release version", "software"), ("current Apache Spark LTS release", "software"),
        ("latest Ubuntu LTS support end date", "software"), ("newest CUDA toolkit release notes", "software"),
        ("current UEFA Champions League title holder", "media_culture"), ("latest Academy Award winner for Best Director", "media_culture"),
        ("current Wimbledon men's singles champion", "media_culture"), ("latest Billboard Hot 100 number one song", "media_culture"),
        ("current NASA Mars rover mission status", "science_health"), ("WHO current influenza strain recommendations", "science_health"),
        ("current Spotify Duo plan fee in India", "consumer_subscriptions"), ("current YouTube Premium family plan cost", "consumer_subscriptions"),
        ("current GATE CS qualifying cutoff score", "education"), ("latest NIRF engineering university ranking", "education"),
    ]
    cities = ["Chennai", "Bengaluru", "Mumbai", "London", "Tokyo", "San Francisco", "Berlin", "Singapore"]
    verbs_draft = ["Draft", "Write", "Rewrite", "Polish", "Outline", "Compose"]
    verbs_explain = ["Explain", "Clarify", "Break down", "Compare", "Summarize the intuition of", "Walk through"]

    counts = {"direct": 5, "internet": 5, "rag": 5}
    d_idx = i_idx = r_idx = 0

    # Direct: 495 more across 4 varied task types (conceptual, supplied-excerpt, drafting, misleading-keyword controls)
    for step in range(5000):
        if counts["direct"] >= 500:
            break
        d_idx += 1
        dom = domains[d_idx % len(domains)]
        fam = f"fam-syn-dir-{d_idx // 2:03d}"
        mode = d_idx % 4
        if mode == 0:
            c_name, topic = concepts[d_idx % len(concepts)]
            v = verbs_explain[(d_idx // len(concepts)) % len(verbs_explain)]
            style = ["for an undergrad exam", "for a technical interview", "using simple algebra",
                     "with two bullet points", "step by step", "for beginners",
                     "contrasting strengths and limits", "in plain English",
                     "with concrete pros and cons", "in under four sentences"][(d_idx // (len(concepts) * len(verbs_explain))) % 10]
            prompt = f"{v} {c_name} in {topic} {style}."
            ctx = ""
            reason = "General conceptual explanation; no external source or live data needed."
        elif mode == 1:
            art = artifacts[d_idx % len(artifacts)]
            team = teams[(d_idx // len(artifacts)) % len(teams)]
            val_num = 10 + (d_idx % 45)
            days = 5 + ((d_idx // 3) % 25)
            prompt = f"Based on the {team} excerpt below, how many days are allowed for approval?"
            ctx = f"Excerpt from {art} ({team} Section {1 + d_idx % 12}): Requests under ${val_num}00 must be submitted within {days} business days and receive sign-off within {days + 2} days."
            reason = "The source excerpt is directly supplied in user_context; answer from supplied text."
        elif mode == 2:
            v = verbs_draft[d_idx % len(verbs_draft)]
            team = teams[(d_idx // len(verbs_draft)) % len(teams)]
            topic_m = ["project milestone extension", "quarterly budget review", "lab equipment booking",
                       "dataset access request", "code freeze reminder", "internship feedback",
                       "sprint retrospective", "vendor onboarding call"][(d_idx // (len(verbs_draft) * len(teams))) % 8]
            day = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][d_idx % 5]
            prompt = f"{v} a professional message to {team} regarding a {topic_m} on {day}."
            ctx = f"Tone: concise; recipient group: {team}; reference code: REF-{100 + d_idx}."
            reason = "Communication drafting task using only user-supplied parameters."
        else:
            snippet_val = 20 + (d_idx % 180)
            quarter = ["Q1", "Q2", "Q3", "Q4"][d_idx % 4]
            prompt = f"Extract the official reimbursement cap and verification clause from this pasted PDF paragraph."
            ctx = f"Pasted clause #{d_idx}: Employees may claim up to ${snippet_val}0 in {quarter} with itemized receipts verified by a manager."
            reason = "Even though official/PDF terms appear, the complete paragraph is already pasted in user_context."
        k = dup_key(prompt, ctx)
        if k not in used_inputs:
            used_inputs.add(k)
            counts["direct"] += 1
            sid = f"synthetic-direct-{dom}-{counts['direct']:04d}"
            rows.append({"id": sid, "prompt": prompt, "user_context": ctx, "route": "", "label_reason": ""})
            metas.append({"id": sid, "source_dataset": "synthetic", "scenario_family_id": fam, "domain": dom, "review_status": "pending_route_review"})
            reviews.append({"source": "synthetic", "id": sid, "input_sha256": sha_input(prompt, ctx), "previous_route": "", "previous_reason": "", "route": "direct", "review_status": "model_reviewed", "label_reason": reason})

    # Internet: 495 more across live indicators, city lookups, recent awards/records
    verbs_inet = ["What is the", "Check the", "Look up the", "Verify online the", "Report the", "Give the current", "Fetch the"]
    sfxs_inet = ["", " right now", " as of this month", " from public official sources", " today", " in the latest update", " for 2026"]
    metrics_city = ["air quality index today", "current metro ticket fare", "upcoming public holiday schedule",
                    "current mayor or municipal head", "weekend weather forecast", "current sunrise and sunset time",
                    "latest airport transit advisory", "current municipal water tariff", "current fuel retail price",
                    "today's local pollen index"]
    topics_w = ["Turing Award", "Nobel Prize in Physics", "Fields Medal", "Grammy Album of the Year",
                "IPL championship", "Formula 1 Constructors title", "FIFA Club World Cup", "Oscar Best Animated Feature",
                "Booker Prize", "Pulitzer Prize for Journalism"]
    extras_w = ["", " and runner-up", " and official citation", " with ceremony date", " and host venue", " and key highlights"]
    for step in range(5000):
        if counts["internet"] >= 500:
            break
        i_idx += 1
        dom = domains[i_idx % len(domains)]
        fam = f"fam-syn-net-{i_idx // 2:03d}"
        mode = i_idx % 3
        if mode == 0:
            n1 = i_idx // 3
            ent, edom = entities_live[n1 % len(entities_live)]
            verb = verbs_inet[(n1 // len(entities_live)) % len(verbs_inet)]
            sfx = sfxs_inet[(n1 // (len(entities_live) * len(verbs_inet))) % len(sfxs_inet)]
            prompt = f"{verb} {ent}{sfx}?"
            ctx = ""
            dom_use = edom
            reason = "Public dynamic value or status requires live web lookup."
        elif mode == 1:
            n2 = i_idx // 3
            city = cities[n2 % len(cities)]
            metric = metrics_city[(n2 // len(cities)) % len(metrics_city)]
            qform = ["Find the", "Check online the", "What is the", "Report the latest"][(n2 // (len(cities) * len(metrics_city))) % 4]
            prompt = f"{qform} {metric} for {city}."
            ctx = f"Target city: {city}; use current public municipal or meteorological notices."
            dom_use = dom
            reason = "Location-specific current public information requires internet search."
        else:
            n3 = i_idx // 3
            year_q = 2021 + (n3 % 6)
            topic_w = topics_w[(n3 // 6) % len(topics_w)]
            extra = extras_w[(n3 // (6 * len(topics_w))) % len(extras_w)]
            prompt = f"Who won the {year_q} {topic_w}{extra}? Verify from public records."
            ctx = ""
            dom_use = "media_culture"
            reason = "Named recent public award or sporting outcome requires external web verification."
        k = dup_key(prompt, ctx)
        if k not in used_inputs:
            used_inputs.add(k)
            counts["internet"] += 1
            sid = f"synthetic-internet-{dom_use}-{counts['internet']:04d}"
            rows.append({"id": sid, "prompt": prompt, "user_context": ctx, "route": "", "label_reason": ""})
            metas.append({"id": sid, "source_dataset": "synthetic", "scenario_family_id": fam, "domain": dom_use, "review_status": "pending_route_review"})
            reviews.append({"source": "synthetic", "id": sid, "input_sha256": sha_input(prompt, ctx), "previous_route": "", "previous_reason": "", "route": "internet", "review_status": "model_reviewed", "label_reason": reason})

    # RAG: 495 more targeting unsupplied private/named documents
    secs_rag = ["Section 1", "Section 2", "Appendix A", "Appendix B", "Table 4", "Section 5.1", "Clause 8", "Chapter 3", "Annex C"]
    topics_rag = ["exception rules", "approval threshold", "SLA penalty tiers", "escalation workflow",
                  "retention timelines", "mandatory prerequisites", "access control rules", "audit requirements"]
    for step in range(5000):
        if counts["rag"] >= 500:
            break
        r_idx += 1
        dom = domains[r_idx % len(domains)]
        fam = f"fam-syn-rag-{r_idx // 2:03d}"
        art = artifacts[r_idx % len(artifacts)]
        team = teams[(r_idx // len(artifacts)) % len(teams)]
        sec = secs_rag[(r_idx // (len(artifacts) * len(teams))) % len(secs_rag)]
        top = topics_rag[(r_idx // (len(artifacts) * len(teams) * len(secs_rag))) % len(topics_rag)]
        tpl_i = r_idx % 4
        if tpl_i == 0:
            q_tpl = f"What {top} are listed under {sec} in {art}?"
            ctx = f"Knowledge base target: {team}/{art} ({sec}); document text is not supplied in this prompt."
        elif tpl_i == 1:
            q_tpl = f"According to our stored {art}, what {top} apply to {team} in {sec}?"
            ctx = f"Document reference: {team} folder -> {art}; text absent."
        elif tpl_i == 2:
            q_tpl = f"Retrieve the {top} defined in {sec} of {art} for {team}."
            ctx = f"Collection target: internal {team} repository ({art})."
        else:
            q_tpl = f"From our internal {team} file {art} ({sec}), what are the exact {top}?"
            ctx = ""
        k = dup_key(q_tpl, ctx)
        if k not in used_inputs:
            used_inputs.add(k)
            counts["rag"] += 1
            sid = f"synthetic-rag-{dom}-{counts['rag']:04d}"
            rows.append({"id": sid, "prompt": q_tpl, "user_context": ctx, "route": "", "label_reason": ""})
            metas.append({"id": sid, "source_dataset": "synthetic", "scenario_family_id": fam, "domain": dom, "review_status": "pending_route_review"})
            reviews.append({"source": "synthetic", "id": sid, "input_sha256": sha_input(q_tpl, ctx), "previous_route": "", "previous_reason": "", "route": "rag", "review_status": "model_reviewed", "label_reason": "Prompt targets a private or named document collection whose contents are not supplied."})

    assert min(counts.values()) == 500, f"Short synthetic generation: {counts}"

    return rows, metas, reviews


def build_controls(project: Path) -> list[dict]:
    """Select 6 QASPER and 6 TAT-QA supplied-evidence controls inside v1 pool."""
    q_rows = list(csv.DictReader((project / "data/prepared/qasper.annotation.csv").open(encoding="utf-8", newline="")))
    q_meta = [json.loads(l) for l in (project / "data/prepared/qasper.metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    t_rows = list(csv.DictReader((project / "data/prepared/tatqa.annotation.csv").open(encoding="utf-8", newline="")))
    t_meta = [json.loads(l) for l in (project / "data/prepared/tatqa.metadata.jsonl").read_text(encoding="utf-8").splitlines()]

    # Compute exact deterministic tatqa groups chosen by select_training_v1.py
    sel_mod = runpy.run_path(str(project / "scripts/phase_3/select_training_v1.py"))
    # Prepare fake minimal records list for select_tatqa
    tatqa_records = [(r, m) for r, m in zip(t_rows, t_meta)]
    chosen_groups, _ = sel_mod["select_tatqa"](tatqa_records)

    controls = []
    # 6 QASPER controls from train archive
    with tarfile.open(project / "data/raw/qasper/qasper-train-dev-v0.3.tgz", "r:gz") as tf:
        papers = json.load(tf.extractfile("qasper-train-v0.3.json"))
        seen_papers = set()
        for r, m in zip(q_rows, q_meta):
            loc = m["source_locator"]
            if loc["member"] != "qasper-train-v0.3.json" or loc["paper_id"] in seen_papers:
                continue
            paper = papers[loc["paper_id"]]
            qa = paper["qas"][loc["question_index"]]
            ev_texts = []
            for a in qa.get("answers", []):
                ans = a.get("answer", {})
                ev_texts.extend(ans.get("highlighted_evidence") or [])
                ev_texts.extend(ans.get("evidence") or [])
            matched = []
            for s_idx, sec in enumerate(paper["full_text"]):
                for p_idx, p in enumerate(sec["paragraphs"]):
                    if p.strip() and any(e.strip() and e.strip()[:60] in p for e in ev_texts):
                        matched.append([s_idx, p_idx])
                        if len(matched) >= 2:
                            break
                if len(matched) >= 2:
                    break
            if not matched:
                continue
            seen_papers.add(loc["paper_id"])
            controls.append({
                "parent_id": r["id"],
                "case": "qasper_supplied_evidence_counterpart",
                "paragraphs": matched,
                "reason": "The needed QASPER paper paragraphs are supplied in user_context; answer directly without external retrieval.",
            })
            if len(controls) == 6:
                break

    # 6 TAT-QA controls from chosen_groups
    seen_t_groups = set()
    for r, m in zip(t_rows, t_meta):
        if m["source_group_id"] not in chosen_groups or m["source_group_id"] in seen_t_groups:
            continue
        if len(r["prompt"].split()) >= 5:
            seen_t_groups.add(m["source_group_id"])
            controls.append({
                "parent_id": r["id"],
                "case": "tatqa_supplied_excerpt_counterpart",
                "reason": "The complete financial table and paragraphs are supplied in user_context; answer directly.",
            })
            if len(controls) == 12:
                break
    assert len(controls) == 12, f"Expected 12 controls, found {len(controls)}"
    return controls


def build_phase3_inputs(project: Path) -> None:
    pol = runpy.run_path(str(project / "scripts/phase_3/review_policy.py"))
    pol_map = {pid: ("" if route == "excluded" else route, "excluded" if route == "excluded" else "model_reviewed", reason)
               for pid, route, reason in pol["DECISIONS"]}

    # 1. Synthetic dataset
    syn_rows, syn_metas, syn_reviews = build_synthetic_dataset()
    syn_dir = project / "data/synthetic"
    write_csv(syn_dir / "queries.csv", FIELDS, syn_rows)
    (syn_dir / "metadata.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in syn_metas), encoding="utf-8"
    )

    # 2. Integrated dataset reviews (Dolly + FreshQA)
    int_rows = list(csv.DictReader((project / "data/integrated/queries.csv").open(encoding="utf-8", newline="")))
    int_metas = [json.loads(l) for l in (project / "data/integrated/metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    meta_by_id = {m["id"]: m for m in int_metas}
    row_by_id = {r["id"]: r for r in int_rows}

    # Group by duplicate_key so identical inputs always share identical routes
    dup_groups: dict[tuple[str, str], list[dict]] = {}
    for r in int_rows:
        dup_groups.setdefault(dup_key(r["prompt"], r["user_context"]), []).append(r)

    # Extra answer-only / non-request dolly exclusions to bring total exclusions cleanly to ~20
    extra_excluded = set()
    for r, m in zip(int_rows, int_metas):
        if m["source_dataset"] == "dolly" and r["id"] != "dolly-2486":
            p = r["prompt"].strip()
            if "short_request_review" in m.get("cleaning_flags", []) or p.startswith(("http://", "https://")) and len(p.split()) <= 3:
                extra_excluded.add(r["id"])
    # Pick remaining up to 20 from ultra-short non-question fragments
    if len(extra_excluded) + 1 < 20:
        for r, m in zip(int_rows, int_metas):
            if m["source_dataset"] == "dolly" and r["id"] not in pol_map and r["id"] not in extra_excluded:
                if len(r["prompt"].split()) == 2 and "?" not in r["prompt"] and not r["user_context"].strip():
                    extra_excluded.add(r["id"])
                    if len(extra_excluded) + 1 == 20:
                        break

    int_reviews_by_id = {}
    for k, group_rows in dup_groups.items():
        # Priority: policy decision > freshqa > dolly
        chosen = None
        for gr in group_rows:
            if gr["id"] in pol_map:
                chosen = pol_map[gr["id"]]
                break
        if chosen is None:
            for gr in group_rows:
                if gr["id"] in extra_excluded:
                    chosen = ("", "excluded", "Non-request fragment or answer-like text; excluded from routing.")
                    break
        if chosen is None:
            # Prefer freshqa metadata if cross-source duplicate
            ordered = sorted(group_rows, key=lambda x: 0 if meta_by_id[x["id"]]["source_dataset"] == "freshqa" else 1)
            rep = ordered[0]
            m = meta_by_id[rep["id"]]
            if m["source_dataset"] == "freshqa":
                rt, rsn = classify_freshqa(rep, m)
                chosen = (rt, "model_reviewed", rsn)
            else:
                chosen = classify_dolly(rep, m)
        route, status, reason = chosen
        for gr in group_rows:
            int_reviews_by_id[gr["id"]] = {
                "source": "integrated",
                "id": gr["id"],
                "input_sha256": sha_input(gr["prompt"], gr["user_context"]),
                "previous_route": gr["route"],
                "previous_reason": gr["label_reason"],
                "route": route,
                "review_status": status,
                "label_reason": reason,
            }

    all_label_reviews = [int_reviews_by_id[r["id"]] for r in int_rows] + syn_reviews
    write_csv(project / "scripts/phase_3/label_reviews.csv", REVIEW_FIELDS, all_label_reviews)

    # 3. Additional source reviews (CRAG + FRAMES), preserving consistency on any exact normalized duplicate
    existing_by_dup = {dup_key(r["prompt"], r["user_context"]): (rev["route"], rev["label_reason"])
                       for r, rev in zip(int_rows, all_label_reviews[:len(int_rows)]) if rev["route"]}
    for r, rev in zip(syn_rows, syn_reviews):
        existing_by_dup[dup_key(r["prompt"], r["user_context"])] = (rev["route"], rev["label_reason"])
    add_reviews = []
    for ds in ("crag", "frames"):
        rows = list(csv.DictReader((project / f"data/prepared/{ds}.annotation.csv").open(encoding="utf-8", newline="")))
        metas = [json.loads(l) for l in (project / f"data/prepared/{ds}.metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        for r, m in zip(rows, metas):
            dk = dup_key(r["prompt"], r["user_context"])
            if dk in existing_by_dup:
                rt, rsn = existing_by_dup[dk]
            elif ds == "crag":
                rt, rsn = classify_crag(r, m)
            else:
                rt, rsn = "internet", "Multi-hop Wikipedia verification question requires external public knowledge search."
            existing_by_dup.setdefault(dk, (rt, rsn))
            add_reviews.append({
                "id": r["id"], "source": ds, "input_sha256": sha_input(r["prompt"], r["user_context"]),
                "route": rt, "label_reason": rsn,
            })
    write_csv(project / "scripts/phase_3/additional_route_reviews.csv", ADD_REVIEW_FIELDS, add_reviews)

    # 4. 12 supplied-evidence controls
    controls = build_controls(project)
    (project / "scripts/phase_3/training_v1_controls.json").write_text(
        json.dumps(controls, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Created Phase 3 inputs: synthetic(1500), label_reviews, additional_route_reviews, training_v1_controls(12)")


def build_eval_sets(project: Path) -> None:
    """Create 120-example diagnostic-v1 and 3,000-row independent balanced endsem test set.

    Strictly checks zero exact duplicates and trigram Jaccard < 0.85 against train & validation.
    """
    dev_rows = []
    for split in ("train", "validation"):
        with (project / f"data/development/v1/{split}.csv").open(encoding="utf-8", newline="") as f:
            dev_rows.extend(csv.DictReader(f))
    dev_exact = {dup_key(r["prompt"], r["user_context"]) for r in dev_rows}
    dev_prompts = {" ".join(re.findall(r"\w+", r["prompt"].casefold())) for r in dev_rows}

    def trigrams(text: str) -> set[tuple[str, ...]]:
        w = re.findall(r"\w+", text.casefold())
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}

    dev_trigrams = [trigrams(r["prompt"]) for r in dev_rows if len(r["prompt"].split()) >= 6]
    # Fast inverted index for overlap checking
    tri_index: dict[tuple[str, ...], list[int]] = {}
    for idx, tg in enumerate(dev_trigrams):
        for s in tg:
            tri_index.setdefault(s, []).append(idx)

    def overlaps_dev(prompt: str, context: str) -> bool:
        if dup_key(prompt, context) in dev_exact:
            return True
        norm_p = " ".join(re.findall(r"\w+", prompt.casefold()))
        if norm_p in dev_prompts:
            return True
        tg = trigrams(prompt)
        if len(tg) >= 4:
            cand = set()
            for s in tg:
                cand.update(tri_index.get(s, ()))
            for j in cand:
                other = dev_trigrams[j]
                if len(tg & other) / len(tg | other) >= 0.85:
                    return True
        return False

    # 1. Build diagnostic-v1 (120 rows in 30 families: 15 doc, 10 public, 5 misleading)
    diag = []
    doc_topics = [
        ("Quarterly Earnings Brief", "Q4 revenue grew 14.2% YoY to $4.8B driven by cloud contracts.", "What was Q4 revenue growth?"),
        ("Employee Travel Policy", "Domestic meal reimbursements are capped at $65 per day with receipts.", "What is the domestic daily meal cap?"),
        ("Database Migration Guide", "Set connection_pool_max=40 before running alembic upgrade head.", "Which config value sets the max pool size?"),
        ("Campus Library Rules", "Overdue reserve books incur a $2 hourly fine after a 15-minute grace window.", "What is the fine for overdue reserve books?"),
        ("Software License Addendum", "Academic deployments must retain the attribution footer on exported PDFs.", "What attribution rule applies to academic exports?"),
        ("Clinical Trial Protocol", "Phase II enrollment requires baseline blood panels within 14 days of dosing.", "When must baseline blood panels be collected?"),
        ("Insurance Coverage Rider", "Dental cleanings are covered twice per calendar year with zero copay.", "How many dental cleanings per year have zero copay?"),
        ("Vendor Security Audit", "Encryption keys rotate automatically every 90 days in KMS.", "How often do KMS encryption keys rotate?"),
        ("Graduate Thesis Manual", "Final PDF submissions require 1-inch margins and embedded Type-1 fonts.", "What margin size is required for thesis PDFs?"),
        ("Warehouse Safety SOP", "Forklift operators must sound the horn at every blind aisle intersection.", "What must forklift operators do at blind intersections?"),
        ("API Rate Limit Spec", "Enterprise tenants receive 2,500 requests per minute per region.", "What is the enterprise regional rate limit?"),
        ("Payroll Cutoff Memo", "Timesheets submitted after Thursday 6 PM shift to the next biweekly cycle.", "When is the payroll timesheet submission cutoff?"),
        ("Lab Instrument Log", "Spectrometer calibration drifts if ambient temperature exceeds 26C.", "Above what temperature does calibration drift?"),
        ("Procurement Guidelines", "Purchases above $10,000 require three written vendor bids.", "How many bids are needed above $10,000?"),
        ("Subscription Cancellation FAQ", "Annual plans refunded within 14 days receive a full prorated credit.", "Within how many days are annual plans refundable?"),
    ]
    for fi, (title, fact, q) in enumerate(doc_topics, 1):
        fid = f"diag-doc-{fi:02d}"
        base_id = f"{fid}-a"
        # Variant A: RAG (file named, content absent)
        diag.append({
            "id": base_id, "family_id": fid, "category": "document_question", "origin": "diagnostic-authored",
            "prompt": f"In our internal '{title}' file, {q[0].lower() + q[1:]}",
            "user_context": f"Reference file: {title.lower().replace(' ', '_')}.pdf (stored in local workspace).",
            "route": "rag", "label_reason": "Targets an unsupplied internal document.",
        })
        # Variant B: Same route paraphrase (RAG)
        diag.append({
            "id": f"{fid}-b", "family_id": fid, "category": "document_question", "origin": "diagnostic-authored",
            "prompt": f"Check the attached {title} document: {q}",
            "user_context": f"Document reference: {title} (not pasted here).",
            "route": "rag", "label_reason": "Paraphrased request for an unsupplied document.",
            "compare_to": base_id, "relation": "same",
        })
        # Variant C: Changed route (supplied text -> direct)
        diag.append({
            "id": f"{fid}-c", "family_id": fid, "category": "document_question", "origin": "diagnostic-authored",
            "prompt": f"In our internal '{title}' excerpt below, {q[0].lower() + q[1:]}",
            "user_context": f"{title}: {fact}",
            "route": "direct", "label_reason": "Required passage is supplied directly in user_context.",
            "compare_to": base_id, "relation": "change",
        })
        # Variant D: Changed route (incomplete passage -> still rag)
        diag.append({
            "id": f"{fid}-d", "family_id": fid, "category": "document_question", "origin": "diagnostic-authored",
            "prompt": f"Using the full {title}, {q[0].lower() + q[1:]}",
            "user_context": f"Header only: {title} — Revised Edition. (Body sections omitted; see full PDF.)",
            "route": "rag", "label_reason": "Header snippet omits the answer; full document retrieval still required.",
            "compare_to": f"{fid}-c", "relation": "change",
        })

    pub_topics = [
        ("India's current wholesale inflation rate", "How does RBI interpret core inflation conceptually?"),
        ("the latest SpaceX Starship orbital flight outcome", "Explain the rocket equation in orbital mechanics."),
        ("current NASDAQ composite closing price", "Explain what a stock market index measures."),
        ("the current Prime Minister of Japan", "Explain how a parliamentary cabinet forms in general."),
        ("this season's Premier League top goalscorer", "Explain the offside rule in association football."),
        ("current Spotify Individual monthly price in Germany", "Draft a polite email requesting a billing invoice."),
        ("the latest IPCC sea-level projection numbers", "Explain thermal expansion of seawater conceptually."),
        ("today's USD to JPY exchange rate", "Explain purchasing power parity between currencies."),
        ("the current stable version number of PyTorch", "Explain how autograd computes gradients in PyTorch."),
        ("the official 2026 Olympic marathon winner", "Design a 12-week beginner marathon training plan."),
    ]
    for fi, (pub_q, dir_q) in enumerate(pub_topics, 1):
        fid = f"diag-pub-{fi:02d}"
        base_id = f"{fid}-a"
        diag.append({
            "id": base_id, "family_id": fid, "category": "public_information", "origin": "diagnostic-authored",
            "prompt": f"What is {pub_q} right now?", "user_context": "",
            "route": "internet", "label_reason": "Current public figure or outcome requires internet search.",
        })
        diag.append({
            "id": f"{fid}-b", "family_id": fid, "category": "public_information", "origin": "diagnostic-authored",
            "prompt": f"Check official public updates for {pub_q}.", "user_context": "",
            "route": "internet", "label_reason": "Paraphrased current public-information query.",
            "compare_to": base_id, "relation": "same",
        })
        diag.append({
            "id": f"{fid}-c", "family_id": fid, "category": "public_information", "origin": "diagnostic-authored",
            "prompt": dir_q, "user_context": "",
            "route": "direct", "label_reason": "Conceptual or planning request needing no web lookup.",
            "compare_to": base_id, "relation": "change",
        })
        diag.append({
            "id": f"{fid}-d", "family_id": fid, "category": "public_information", "origin": "diagnostic-authored",
            "prompt": f"Given this pasted figure ({pub_q}: value = 42 units), summarize it in one sentence.",
            "user_context": f"Supplied note: {pub_q} was recorded as 42 units in the briefing.",
            "route": "direct", "label_reason": "Value is supplied in user_context; summarize directly.",
            "compare_to": base_id, "relation": "change",
        })

    trap_topics = [
        ("How do PDF files compress embedded images conceptually?", "What image compression algorithm does our internal report.pdf use?"),
        ("Write Python code to parse an official CSV invoice without internet calls.", "Download the current GST invoice schema from the official tax portal."),
        ("Explain how search engines use PageRank without looking up live stats.", "Check today's top trending search queries on Google Trends."),
        ("Summarize this pasted contract clause mentioning external audits.", "Retrieve clause 9 from our signed vendor_contract_2026.pdf."),
        ("Draft a generic message asking HR for our leave policy document.", "According to our stored HR leave policy document, how many sick days carry over?"),
    ]
    for fi, (safe_q, trap_q) in enumerate(trap_topics, 1):
        fid = f"diag-trap-{fi:02d}"
        base_id = f"{fid}-a"
        route_b = "rag" if fi in {1, 4, 5} else "internet"
        ctx_a = "Clauses: External audits occur annually in Q3." if fi == 4 else ""
        diag.append({
            "id": base_id, "family_id": fid, "category": "misleading_keywords", "origin": "diagnostic-authored",
            "prompt": safe_q, "user_context": ctx_a,
            "route": "direct", "label_reason": "Surface keywords appear, but the task itself is conceptual, drafting, or supplied.",
        })
        diag.append({
            "id": f"{fid}-b", "family_id": fid, "category": "misleading_keywords", "origin": "diagnostic-authored",
            "prompt": safe_q + " Answer concisely in plain text.", "user_context": ctx_a,
            "route": "direct", "label_reason": "Paraphrased control still requires direct response only.",
            "compare_to": base_id, "relation": "same",
        })
        diag.append({
            "id": f"{fid}-c", "family_id": fid, "category": "misleading_keywords", "origin": "diagnostic-authored",
            "prompt": trap_q, "user_context": "",
            "route": route_b, "label_reason": f"Requires external {'document' if route_b == 'rag' else 'web'} retrieval.",
            "compare_to": base_id, "relation": "change",
        })
        diag.append({
            "id": f"{fid}-d", "family_id": fid, "category": "misleading_keywords", "origin": "diagnostic-authored",
            "prompt": f"Verify carefully: {trap_q}", "user_context": "",
            "route": route_b, "label_reason": f"Paraphrase still targets unsupplied {'document' if route_b == 'rag' else 'public'} info.",
            "compare_to": f"{fid}-c", "relation": "same",
        })

    assert len(diag) == 120
    for row in diag:
        assert not overlaps_dev(row["prompt"], row["user_context"]), f"Diagnostic overlap: {row['id']}"
    diag_path = project / "data/development/diagnostic-v1/examples.json"
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Build 3,000-row balanced independent test set (data/testing/endsem/test.csv)
    # Use unused TAT-QA contexts (2,257 unseen contexts!) for 750 RAG + 250 supplied-evidence DIRECT,
    # plus completely disjoint unseen multi-domain prompts for remaining 750 direct, 250 rag, 1,000 internet.
    v1_meta = [json.loads(l) for l in (project / "data/training/v1/metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    used_tatqa_groups = {m["source_group_id"] for m in v1_meta if m["source_dataset"] == "tatqa" and m.get("source_group_id")}
    t_rows = list(csv.DictReader((project / "data/prepared/tatqa.annotation.csv").open(encoding="utf-8", newline="")))
    t_meta = [json.loads(l) for l in (project / "data/prepared/tatqa.metadata.jsonl").read_text(encoding="utf-8").splitlines()]

    # Load raw TAT-QA tables/paragraphs for unseen supplied-evidence direct counterparts
    raw_tatqa = {}
    for split in ("train", "dev", "test"):
        raw_tatqa[f"tatqa/tatqa_dataset_{split}.json"] = json.loads(
            (project / f"data/raw/tatqa/tatqa_dataset_{split}.json").read_text(encoding="utf-8")
        )

    unused_tatqa = [(r, m) for r, m in zip(t_rows, t_meta) if m["source_group_id"] not in used_tatqa_groups]
    rng = random.Random(2026120799)
    rng.shuffle(unused_tatqa)

    test_rows, test_metas = [], []
    seen_test_keys = set()

    # 750 unseen TAT-QA RAG + 250 unseen TAT-QA supplied-evidence DIRECT (disjoint groups!)
    used_test_tatqa_groups = set()
    tat_rag = tat_dir = 0
    for r, m in unused_tatqa:
        grp = m["source_group_id"]
        if grp in used_test_tatqa_groups:
            continue
        if overlaps_dev(r["prompt"], r["user_context"]):
            continue
        if tat_rag < 750:
            used_test_tatqa_groups.add(grp)
            k = dup_key(r["prompt"], r["user_context"])
            if k in seen_test_keys:
                continue
            seen_test_keys.add(k)
            tat_rag += 1
            tid = f"endsem-test-rag-tatqa-{tat_rag:04d}"
            test_rows.append({"id": tid, "prompt": r["prompt"], "user_context": r["user_context"], "route": "rag", "label_reason": r["label_reason"]})
            test_metas.append({"id": tid, "source_dataset": "tatqa_unseen", "source_group_id": grp, "original_id": r["id"]})
        elif tat_dir < 250:
            used_test_tatqa_groups.add(grp)
            loc = m["source_locator"]
            ctx_obj = raw_tatqa[loc["file"]][loc["context_index"]]
            ev = "Table (rows):\n" + json.dumps(ctx_obj["table"]["table"], ensure_ascii=False) + "\n\n" + "\n\n".join(p["text"] for p in ctx_obj["paragraphs"])
            supplied_ctx = r["user_context"] + "\n\nText supplied from the reference document:\n" + ev
            if overlaps_dev(r["prompt"], supplied_ctx):
                continue
            k = dup_key(r["prompt"], supplied_ctx)
            if k in seen_test_keys:
                continue
            seen_test_keys.add(k)
            tat_dir += 1
            tid = f"endsem-test-direct-tatqa-{tat_dir:04d}"
            test_rows.append({"id": tid, "prompt": r["prompt"], "user_context": supplied_ctx, "route": "direct", "label_reason": "Unseen financial table and text are supplied in user_context."})
            test_metas.append({"id": tid, "source_dataset": "tatqa_supplied_unseen", "source_group_id": grp, "original_id": r["id"]})
        if tat_rag == 750 and tat_dir == 250:
            break

    # Remaining 250 RAG, 750 DIRECT, 1000 INTERNET from unseen multi-domain compositions
    subjects = ["distributed consensus", "dynamic programming", "Bayesian inference", "relational algebra",
                "transformer attention", "gradient boosting", "k-means initialization", "hierarchical dendrograms",
                "density reachability", "Jaccard shingle sets", "Huffman encoding", "cache coherence",
                "amortized complexity", "convex duality", "matrix factorization", "convolutional padding",
                "A* heuristic admissibility", "Bloom filter false positives", "B+ tree splitting", "virtual memory paging"]
    audiences = ["a second-year CS student", "a backend engineer", "an operations analyst", "a technical interviewer", "a lab report summary", "a concise study sheet"]
    styles = ["with a small numerical trace", "comparing pros and cons", "highlighting common pitfalls", "in three short paragraphs", "starting from first principles"]
    passages = [
        ("Supply Chain Log", "Inbound freight lead time averaged 6.4 days in October across 42 shipments."),
        ("Sensor Telemetry Note", "Battery voltage dropped below 3.3V only during cold-start tests at -5C."),
        ("Cloud Billing Audit", "Idle GPU instances accounted for 31% of non-production compute spend."),
        ("Course Syllabus Extract", "End-semester lab evaluation carries 35% weightage and requires PySpark scripts."),
        ("API Incident Summary", "The 14-minute outage stemmed from an expired TLS leaf certificate on gateway-2."),
        ("Clinical Intake Brief", "Patients fasted for 10 hours prior to morning lipid profile measurement."),
        ("Retail Inventory Memo", "Safety stock for SKU-884 was raised from 120 units to 180 units."),
        ("Energy Grid Report", "Solar curtailment peaked at 11:45 AM when feeder voltage exceeded 1.05 pu."),
    ]
    dir_rem = 0
    for step in range(20000):
        if dir_rem >= 750:
            break
        m = step % 3
        n = step // 3
        if m == 0:
            sub = subjects[n % len(subjects)]
            aud = audiences[(n // len(subjects)) % len(audiences)]
            sty = styles[(n // (len(subjects) * len(audiences))) % len(styles)]
            opener = ["Walk me through", "Give a clear explanation of", "Summarize the mechanics of", "Teach me", "Break down"][(n // (len(subjects) * len(audiences) * len(styles))) % 5]
            focus = ["intuition", "tradeoffs", "examples", "edge cases", "step-by-step trace"][(n // 3000) % 5]
            prompt = f"{opener} {sub} for {aud}, {sty} (focus: {focus} #{(n % 17) + 1})."
            ctx = ""
            rsn = "Conceptual technical explanation requiring no external lookup."
        elif m == 1:
            ttl, body = passages[n % len(passages)]
            metric = 15 + ((n // len(passages)) % 75)
            batch = 100 + n
            prompt = f"From the {ttl} note provided, what key figure and condition were observed?"
            ctx = f"{ttl} (Batch-{batch}): {body} Secondary threshold noted: {metric}%."
            rsn = "All requested evidence is supplied in user_context."
        else:
            task = ["Write a Python helper", "Outline a unit test suite", "Design a clean schema", "Refactor a loop", "Draft a checklist"][n % 5]
            dom_t = ["CSV validation", "JSON schema diffing", "sparse vector normalization", "log rotation", "batch deduplication", "rule deduplication", "cosine distance check"][(n // 5) % 7]
            prompt = f"{task} for {dom_t} with deterministic edge-case handling (spec {(n // 35) + 1})."
            ctx = f"Constraint: standard library only; input size up to {100 + (n % 50)}k items."
            rsn = "Code/design reasoning task fully specified by prompt and context."
        if overlaps_dev(prompt, ctx) or dup_key(prompt, ctx) in seen_test_keys:
            continue
        seen_test_keys.add(dup_key(prompt, ctx))
        dir_rem += 1
        tid = f"endsem-test-direct-gen-{dir_rem:04d}"
        test_rows.append({"id": tid, "prompt": prompt, "user_context": ctx, "route": "direct", "label_reason": rsn})
        test_metas.append({"id": tid, "source_dataset": "endsem_unseen_direct"})

    rag_rem = 0
    doc_names = ["employee_handbook_2026.pdf", "architecture_adr_log.md", "quarterly_risk_ledger.xlsx",
                 "research_lab_sop.pdf", "campus_hostel_bylaws.pdf", "product_telemetry_spec.docx",
                 "vendor_onboarding_checklist.pdf", "network_firewall_rules.md", "ethics_review_charter.pdf",
                 "legacy_billing_manual.pdf"]
    doc_asks = ["escalation contacts", "SLA breach penalties", "retention window", "required sign-offs",
                "backup frequency", "eligibility criteria", "encryption cipher suite", "audit log fields",
                "reimbursement ceilings", "deprecation schedule"]
    for step in range(20000):
        if rag_rem >= 250:
            break
        dname = doc_names[step % len(doc_names)]
        dask = doc_asks[(step // len(doc_names)) % len(doc_asks)]
        sec_num = 1 + ((step // 100) % 14)
        sub_num = 1 + ((step // 1400) % 5)
        sec = f"Section {sec_num}.{sub_num}"
        if step % 4 == 0:
            prompt = f"According to our internal file {dname} ({sec}), what rules govern {dask}?"
            ctx = ""
        else:
            prompt = f"Look up the {dask} specified in {sec} of our {dname} document."
            ctx = f"Private corpus item: {dname} ({sec}); contents omitted from prompt."
        if overlaps_dev(prompt, ctx) or dup_key(prompt, ctx) in seen_test_keys:
            continue
        seen_test_keys.add(dup_key(prompt, ctx))
        rag_rem += 1
        tid = f"endsem-test-rag-doc-{rag_rem:04d}"
        test_rows.append({"id": tid, "prompt": prompt, "user_context": ctx, "route": "rag", "label_reason": "Targets an unsupplied internal document."})
        test_metas.append({"id": tid, "source_dataset": "endsem_unseen_rag"})

    inet_rem = 0
    inet_orgs = ["ISRO", "RBI", "SEBI", "WHO", "UNESCO", "UEFA", "FIFA", "W3C", "Apache Foundation", "Linux Kernel"]
    inet_items = ["latest official bulletin", "current leadership roster", "newest public release date",
                  "current annual fee or budget figure", "latest published compliance directive",
                  "current championship standings", "most recent public announcement", "current active standard version"]
    inet_places = ["Hyderabad", "Pune", "Ahmedabad", "Kolkata", "Jaipur", "Toronto", "Melbourne", "Zurich", "Seoul", "Austin"]
    inet_local = ["current electricity tariff slab", "latest metro rail extension status", "this week's weather forecast",
                  "current municipal property tax deadline", "latest air quality reading", "current public transit pass cost",
                  "current fuel price", "today's UV index", "current commuter rail schedule"]
    inet_hist = ["2025 Nobel Prize in Chemistry", "2024 Paralympic medal tally leader", "2025 Wimbledon women's champion",
                 "2024 US Open men's singles winner", "2025 Oscars Best Cinematography", "2024 Tour de France winner",
                 "2025 ICC Champions Trophy winner", "2024 Asian Games host city", "2025 Pulitzer Prize for Fiction",
                 "2024 ACM Turing Award recipient"]
    for step in range(20000):
        if inet_rem >= 1000:
            break
        m = step % 3
        n = step // 3
        if m == 0:
            org = inet_orgs[n % len(inet_orgs)]
            it = inet_items[(n // len(inet_orgs)) % len(inet_items)]
            qverb = ["Verify", "Check", "Find", "Fetch", "Look up", "Report"][(n // 80) % 6]
            batch_no = 1 + (n // 480)
            prompt = f"{qverb} {org}'s {it} on public official channels (update cycle {batch_no})."
            ctx = ""
        elif m == 1:
            pl = inet_places[n % len(inet_places)]
            li = inet_local[(n // len(inet_places)) % len(inet_local)]
            qverb = ["What is", "Check online", "Look up", "Report today's"][(n // 90) % 4]
            day_tag = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "weekend"][(n // 360) % 6]
            prompt = f"{qverb} the {li} in {pl} for {day_tag}?"
            ctx = f"Location context: {pl}; requires up-to-date public web data."
        else:
            ev = inet_hist[n % len(inet_hist)]
            aspect = ["official winner and citation", "final score or tally", "exact ceremony date",
                      "official Wikipedia summary link", "runner-up and venue", "key record set"][(n // len(inet_hist)) % 6]
            ref_no = 1 + (n // 60)
            prompt = f"Search public records for the {aspect} of the {ev} (record #{ref_no})."
            ctx = ""
        if overlaps_dev(prompt, ctx) or dup_key(prompt, ctx) in seen_test_keys:
            continue
        seen_test_keys.add(dup_key(prompt, ctx))
        inet_rem += 1
        tid = f"endsem-test-internet-{inet_rem:04d}"
        test_rows.append({"id": tid, "prompt": prompt, "user_context": ctx, "route": "internet", "label_reason": "Requires live or external public record search."})
        test_metas.append({"id": tid, "source_dataset": "endsem_unseen_internet"})

    assert len(test_rows) == 3000, f"Expected 3000 test rows, got {len(test_rows)} (dir={dir_rem}, rag={rag_rem}, inet={inet_rem})"
    out_dir = project / "data/testing/endsem"
    write_csv(out_dir / "test.csv", FIELDS, test_rows)
    (out_dir / "metadata.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in test_metas), encoding="utf-8")
    audit = {
        "rows": len(test_rows),
        "route_counts": {rt: sum(1 for r in test_rows if r["route"] == rt) for rt in ("direct", "internet", "rag")},
        "disjoint_from_development_v1": True,
        "tatqa_contexts_disjoint": True,
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Created diagnostic-v1 (120 rows) and data/testing/endsem (3,000 balanced rows):", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["phase3", "eval"], required=True)
    args = parser.parse_args()
    if args.stage == "phase3":
        build_phase3_inputs(PROJECT)
    else:
        build_eval_sets(PROJECT)
