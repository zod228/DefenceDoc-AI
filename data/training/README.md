# SLM Training Data

Create `sft_train.jsonl` only from reviewed, permitted examples. Every example must
cite a page present in `data/processed/approved_pages.jsonl`; the training script
checks `(document_id, source_file, page_number)` provenance. Never copy held-out
test questions, labels, or passages into this file.

Required JSONL fields:

```json
{"id":"train-0001","task":"acronym","instruction":"Expand the procurement acronym in context and give a one-line meaning.","input":"The reviewed source sentence containing the term.","output":"Verified full form and contextual meaning.","document_id":"approved_document","source_file":"approved_source.txt","page_number":12}
```

For summaries, `input` should be a permitted passage and `output` a human-checked
summary of no more than 120 words. Keep source labels and test labels human-verified.
The trainer refuses to run unless the approved corpus exists, all examples cite its
pages, and an exactly 100-case held-out test file is present. It detects exact
normalized input overlap with test text; this does not replace a broader contamination
audit.