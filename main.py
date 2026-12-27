"""Command-line interface for Grounded or Not."""

import argparse
import sys

from document_handling import DocumentReadError
from document_validation import DocumentValidationError
from pipeline import verify_answer
from verdict_assigner import ModelLoadError


def _format_probability(value) -> str:
    """Format a probability for display, including absent values."""
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def _print_result(result: dict) -> None:
    """Print the pipeline result without dropping any returned evidence."""
    print("Grounded or Not – AI Answer Verification")
    document = result["reference_document"]
    print("\nReference document")
    print(f"  Path: {document['path']}")
    print(f"  Format: {document['format']}")
    print(f"  Size: {document['size_bytes']} bytes")

    claims = result["claims"]
    if not claims:
        print("\nNo claims were found in the answer.")
    else:
        print(f"\nClaims ({len(claims)})")
        for index, claim_result in enumerate(claims, start=1):
            print(f"\n{index}. Claim: {claim_result['claim']}")
            print(f"   Verdict: {claim_result['verdict']}")
            print(f"   Confidence: {_format_probability(claim_result.get('confidence'))}")
            print(f"   Reason: {claim_result['reason']}")
            if "conflicting_evidence" in claim_result:
                status = "yes" if claim_result["conflicting_evidence"] else "no"
                print(f"   Conflicting evidence: {status}")

            evidence = claim_result.get("evidence", [])
            if not evidence:
                print("   Evidence: none retrieved")
                continue

            print("   Evidence:")
            for item in evidence:
                print(
                    f"     [{item['rank']}] similarity="
                    f"{_format_probability(item.get('retrieval_similarity'))}"
                )
                relevance_status = item.get("relevance_status", "N/A")
                eligible = item.get("eligible", "N/A")
                print(f"         Relevance status: {relevance_status}")
                print(f"         Eligible: {eligible}")
                if eligible is False and item.get("relevance_reason"):
                    print(f"         Exclusion reason: {item['relevance_reason']}")
                print(f"         Text: {item['text']}")
                nli_premises = item.get("nli_premises") or [
                    item.get("nli_premise", item["text"])
                ]
                if len(nli_premises) == 1:
                    print(f"         NLI premise: {nli_premises[0]}")
                else:
                    print("         NLI premises:")
                    for premise_index, premise in enumerate(nli_premises, start=1):
                        print(f"           [{premise_index}] {premise}")
                relation = item.get("predicted_relation")
                print(f"         NLI relation: {relation if relation is not None else 'N/A'}")
                probabilities = item.get("nli") or {}
                print(
                    "         NLI probabilities: "
                    f"entailment={_format_probability(probabilities.get('entailment'))}, "
                    f"contradiction={_format_probability(probabilities.get('contradiction'))}, "
                    f"neutral={_format_probability(probabilities.get('neutral'))}"
                )
                window_results = item.get("window_results") or []
                if len(window_results) > 1 or len(nli_premises) > 1:
                    print("         Individual NLI results:")
                    for window in window_results:
                        premise_index = window.get("premise_index", 0) + 1
                        window_relation = window.get("predicted_relation")
                        window_probabilities = window.get("nli") or {}
                        print(
                            f"           [{premise_index}] relation="
                            f"{window_relation if window_relation is not None else 'N/A'}; "
                            f"entailment={_format_probability(window_probabilities.get('entailment'))}, "
                            f"contradiction={_format_probability(window_probabilities.get('contradiction'))}, "
                            f"neutral={_format_probability(window_probabilities.get('neutral'))}"
                        )

    analysis = result.get("missing_fact_analysis")
    if analysis is not None:
        print("\nMissing-Fact Detection")
        facts = analysis.get("facts", [])
        if not facts:
            print("  No important reference facts were identified for comparison.")
        for finding in facts:
            print(f"\n  Status: {finding['status']}")
            print(f"  Reference fact: {finding['reference_fact']}")
            print(f"  Reason: {finding['reason']}")
            for evidence_index, evidence in enumerate(
                finding.get("reference_evidence", []), start=1
            ):
                print(f"  Reference evidence [{evidence_index}]: {evidence['text']}")
            for premise_index, premise in enumerate(
                finding.get("focused_reference_premises", []), start=1
            ):
                print(f"  Focused reference premise [{premise_index}]: {premise}")
            for evidence_index, evidence in enumerate(
                finding.get("answer_evidence", []), start=1
            ):
                print(f"  Answer evidence [{evidence_index}]: {evidence['text']}")
                if evidence.get("nli"):
                    print(f"    NLI: {evidence.get('predicted_relation', 'N/A')} {evidence['nli']}")


def main(argv=None) -> int:
    """Parse CLI arguments, run verification, and return a process exit code."""
    parser = argparse.ArgumentParser(
        description="Check claims in an AI-generated answer against a reference document."
    )
    parser.add_argument("--reference", required=True, help="path to a PDF, TXT, or DOCX reference")
    parser.add_argument("--answer", required=True, help="AI-generated answer text to check")
    parser.add_argument("--chunk-size", type=int, default=3, help="sentences per reference chunk (default: 3)")
    parser.add_argument("--overlap", type=int, default=1, help="overlapping sentences (default: 1)")
    parser.add_argument("--top-k", type=int, default=3, help="evidence passages per claim (default: 3)")
    parser.add_argument(
        "--detect-missing-facts",
        action="store_true",
        help="identify important reference facts omitted from the answer",
    )
    args = parser.parse_args(argv)

    try:
        result = verify_answer(
            args.reference,
            args.answer,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            top_k=args.top_k,
            detect_missing_facts=args.detect_missing_facts,
        )
    except (DocumentValidationError, DocumentReadError, ModelLoadError, ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
