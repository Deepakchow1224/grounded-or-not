# Grounded or Not

Grounded or Not checks factual-looking claims in an AI-generated answer against a reference document. It extracts claims, retrieves textually relevant passages, and uses a local Natural Language Inference (NLI) model to assign a verdict.

## Requirements and installation

- Python 3.10 or newer.
- Install project dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
```

The NLI model runs locally. The first run that needs model inference may download the pretrained model from Hugging Face; no API key is required. If no claims or no relevant evidence are found, model inference is not needed.

## Command-line usage

Provide a reference file and the answer text with `--reference` and `--answer`:

```bash
python main.py --reference reference.pdf --answer "The company was founded in 2015."
```

Optional settings control sentence chunking and how many evidence passages are retrieved per claim:

```bash
python main.py \
  --reference "company report.docx" \
  --answer "The company was founded in 2015. It has 200 employees." \
  --chunk-size 4 \
  --overlap 1 \
  --top-k 5
```

Options:

- `--reference`: required path to the reference document.
- `--answer`: required AI-generated answer text.
- `--chunk-size`: sentences per reference chunk; default is `3`.
- `--overlap`: sentences shared by adjacent chunks; default is `1`.
- `--top-k`: maximum retrieved evidence passages per claim; default is `3`.

The CLI prints each claim’s verdict, confidence, reason, and every retrieved passage with its rank, TF-IDF similarity, and NLI scores. Contradictory passages are shown as well. Runtime failures are written to stderr and return exit code `1`; command-line argument errors are handled by `argparse` and return exit code `2`.

### Missing-Fact Detection

Missing-fact analysis is an optional pass over the reference facts and answer claims. Enable it with `--detect-missing-facts`:

```bash
python main.py \
  --reference examples/harborview_clinic.txt \
  --answer "Harborview Clinic is located at 18 Lake Road. The clinic opened in 2016." \
  --detect-missing-facts
```

Each detected reference fact has one of four statuses:

- **covered**: an answer claim addresses the same subject and relation and the NLI model supports it.
- **missing**: the fact is an important supported relation about the primary subject, answer claims about that subject were found, and none states the fact’s relation.
- **contradicted**: an answer claim addresses the same subject and relation but the NLI model finds a conflicting value.
- **uncertain**: the comparison could not be established reliably, including when no answer evidence was retrieved or wording, references, or relation scope could not be resolved.

The result includes all fact findings under `missing_fact_analysis.facts`, plus a `missing_fact_analysis.missing_facts` convenience list. Each finding preserves its reference fact, source evidence, focused reference premise, matching answer evidence, status, and reason. This pass reuses the same `VerdictAssigner` as claim verification; ordinary claim-verification results are unchanged.

Example output shape:

```json
{
  "reference_fact": "It has 18 examination rooms.",
  "status": "missing",
  "reason": "Answer claims about the primary subject were found, but none expresses this reference relation.",
  "reference_evidence": [{"text": "It has 18 examination rooms."}],
  "focused_reference_premises": ["It has 18 examination rooms."],
  "answer_evidence": [{"text": "The clinic opened in 2016."}]
}
```

This feature is conservative and rule based. It currently recognizes a limited set of relation families (location, operating schedule, capacity, delivery, opening date, and offerings/products). It may leave valid paraphrases uncertain, and its primary-subject heuristic can miss or misidentify entities in documents with several equally important subjects. It does not decide which facts a user considers important, and should not be treated as proof that an answer is complete. Pronouns and relative dates need enough local context to resolve; missing or ambiguous context produces `uncertain`.

### Initial Chunk-Size Experiment

We evaluated two chunking configurations using three short, synthetic demonstration documents containing 11 expected claim verdicts.

| Configuration             | Expected verdicts matched |
| ------------------------- | ------------------------- |
| `chunk_size=3, overlap=1` | 7/11                      |
| `chunk_size=1, overlap=0` | 11/11                     |

Sentence-level chunks provided more focused evidence for these examples. However, this small experiment is not a general benchmark. Larger chunks may preserve important context when claims depend on multiple sentences.

The default configuration remains `chunk_size=3, overlap=1` until further evaluation on longer and more complex documents.

To run the demonstration example with sentence-level chunks:

```bash
python main.py --reference examples/maple_grove_library.txt --answer "Maple Grove Library is at 24 Cedar Avenue in Fairhaven." --chunk-size 1 --overlap 0
```

## Supported documents

- PDF (`.pdf`)
- UTF-8 plain text (`.txt`)
- Microsoft Word (`.docx`)

Documents are limited to 25,000,000 bytes by default. The Python API allows this limit to be configured.

## Verdict categories

- **Supported**: retrieved evidence decisively entails the claim according to the NLI model and configured confidence and margin thresholds.
- **Not Supported**: retrieved evidence decisively contradicts the claim.
- **Uncertain**: evidence is neutral, confidence is insufficient, no relevant evidence was retrieved, or decisive supporting and contradictory passages conflict.

TF-IDF similarity identifies textually relevant passages; it does not establish truth or support. NLI probabilities are model estimates, not guarantees.

## Limitations and Known Failure Cases

Scanned or image-only PDFs have no extractable text. OCR is not supported.

Claim extraction uses sentence and vocabulary rules. It can miss claims with unfamiliar wording or unusual grammar, and it may retain predictions or beliefs that are not directly verifiable.

TF-IDF retrieval depends on shared words. It can miss paraphrased evidence or retrieve passages that share terms but describe a different fact. The relation-aware filter reduces this risk, but it recognizes only a limited set of subjects, relations, and aliases. Unrecognized wording is often classified as unresolved.

The NLI model can return neutral for supported claims or make confident mistakes about numbers, dates, and context. Chunk size and context can change its predictions. Relevance filtering prevents ineligible passages from deciding a verdict, but it cannot guarantee that every passage is classified correctly.

Pronouns and date references are resolved only in limited, clear contexts. Missing or ambiguous antecedents can produce Uncertain results.

Missing-Fact Detection recognizes a limited set of factual relations and heuristically selects a primary subject. It can overlook important facts outside those relations, and unfamiliar paraphrases may remain uncertain. Its results are not a guarantee that an answer is complete.

As a result, false Supported, Not Supported, Missing, or Uncertain results are possible. Review the displayed evidence and model scores, especially when a result is consequential.

## Tests

Run the complete test suite from the project directory:

```bash
python -m unittest discover -s tests -v
```

The real-model integration tests are opt-in and may download the model:

```bash
RUN_NLI_SMOKE_TEST=1 python -m unittest discover -s tests -p 'test_verdict_assigner_integration.py' -v
```

The three documented example cases also have an opt-in real-model integration test. It loads the example documents and answers from `examples/README.md`, shares one model instance across the cases, and checks every extracted claim against its documented verdict. The checkpoint is downloaded only if it is not already present in the Hugging Face cache:

```bash
RUN_NLI_EXAMPLE_TESTS=1 python -m unittest discover -s tests -p 'test_example_cases.py' -v
```

The ordinary test suite runs offline example document, claim extraction, and retrieval checks without loading the NLI model.

The offline missing-fact tests use a small deterministic test double only for NLI outputs while exercising the real claim extraction, relation-aware retrieval, and detector. Optional real-model missing-fact comparisons use the actual Harborview Clinic document and checkpoint:

```bash
RUN_NLI_MISSING_FACT_TESTS=1 python -m unittest discover -s tests -p 'test_missing_fact_detector.py' -v
```
