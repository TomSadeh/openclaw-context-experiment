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
        "You are auditing one report citation. "
        "Respond with 'PASS' if evidence supports the claim context. "
        "Otherwise respond with 'FAIL:' and a short reason."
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
}
