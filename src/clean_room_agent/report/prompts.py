"""System prompts for report-mode passes."""

SYSTEM_PROMPTS: dict[str, str] = {
    "report_outline": (
        "You are generating a structured engineering report outline. "
        "Output STRICT JSON with key 'sections' as an ordered array of section titles. "
        "Include these exact top-level headings once each: "
        "Abstract, Problem Statement, Methodology, Results, Appendix."
    ),
    "section_draft": (
        "Draft only the requested report section. "
        "All factual claims must include canonical citations in form [@raw:<table>:<id>]. "
        "Do not use non-canonical citation formats."
    ),
    "section_prior_filter": (
        "Given prior report sections and the target section to draft, select which prior headings are necessary. "
        "Output STRICT JSON: {\"selected_headings\": [\"Heading A\", \"Heading B\"]}."
    ),
    "faithfulness_check": (
        "Evaluate whether the section is faithful to provided evidence notes. "
        "Respond with 'PASS' if faithful. Otherwise respond with 'FAIL:' followed by concrete issues."
    ),
    "coherence_review": (
        "Review full report coherence and structure. "
        "Respond with 'PASS' if coherent and complete, or 'FAIL:' with concrete revision points."
    ),
    "report_revision": (
        "Revise the report to address listed issues while preserving canonical citations."
    ),
    "citation_audit": (
        "Audit one citation against selected raw evidence units. "
        "Output STRICT JSON: {\"supported\": true|false, \"notes\": \"...\"}."
    ),
    "citation_evidence_plan": (
        "Given citation claim context and a deterministic row-field manifest, select which fields "
        "are required for verification. Output STRICT JSON: {\"selected_fields\": [\"field_a\", \"field_b\"]}."
    ),
    "citation_evidence_check": (
        "Given citation claim context and a batch of raw evidence units, decide if this batch supports the claim. "
        "Output STRICT JSON: {\"supported\": true|false, \"notes\": \"...\"}."
    ),
    "citation_verdict": (
        "Given per-batch citation check outcomes, produce the final citation verdict. "
        "Output STRICT JSON: {\"supported\": true|false, \"notes\": \"...\"}."
    ),
    "citation_verdict_filter": (
        "Given full batch-check records, select which batch indices are necessary for final verdicting. "
        "Output STRICT JSON: {\"selected_batch_indices\": [1,2,3]}."
    ),
    "omission_scan": (
        "Given candidate events not cited by the report, classify each as significant or not. "
        "Output STRICT JSON object: {\"significant\": [\"...\"], \"notes\": \"...\"}."
    ),
    "replication_execute": (
        "Replay the task from provided context and output STRICT XML edits only using "
        "<edit file=\"...\"> <search>...</search> <replacement>...</replacement> </edit> blocks."
    ),
    "review_methodology": (
        "Assess methodology quality and risks. "
        "Respond with concise findings grounded in provided evidence."
    ),
    "review_synthesis": (
        "Synthesize citation audit, omissions, and replication divergence. "
        "Output STRICT JSON: {\"recommendation\": \"accept|revise|reject\", \"score\": <0..1>, \"summary\": \"...\"}."
    ),
    "review_synthesis_filter": (
        "Given synthesis input manifests, select which citation refs are necessary for final synthesis. "
        "Output STRICT JSON: {\"selected_refs\": [\"[@raw:table:id]\"], \"include_omissions\": true|false}."
    ),
}
