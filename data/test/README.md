# Held-out test set

Create `test_cases.jsonl` with exactly 100 manually written cases. Use only material
that has been approved for the project, and keep these questions and expected labels
out of any training or prompt-development data. Include answerable and unanswerable
questions, common procurement acronyms, ambiguous terms, and summary cases.

Each line is one JSON object with a unique `id` and one of these modes:

```json
{"id":"ask-001","mode":"ask","query":"Who approves the proposal?","expected_answerable":true,"expected_terms":["proposal"]}
{"id":"ask-002","mode":"ask","query":"What is the exact delivery date?","expected_answerable":false,"expected_terms":[]}
{"id":"summary-001","mode":"summarize","document_id":"DAP_2020_review","expected_terms":["procurement"]}
{"id":"acronym-001","mode":"acronym","text":"AoN is required.","expected_expansions":{"AoN":"Acceptance of Necessity"}}
```

Expected terms should be short, source-checkable phrases. Acronym labels must match
the spelling in the verified acronym register. Run the evaluator with:

```powershell
python src/evaluation/evaluate.py
```

The evaluator refuses to report assignment metrics unless the set contains exactly
100 unique cases. Do not report scores until the held-out labels have been reviewed.