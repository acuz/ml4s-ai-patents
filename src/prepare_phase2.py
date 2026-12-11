"""Prepare paired Phase 2 inputs with python -m src.prepare_phase2"""

import re
from bisect import bisect_left, bisect_right
from pathlib import Path

import pandas as pd

from ai_vocabulary import ACRONYM_FALSE_CONTEXTS, ACRONYMS, VOCABULARY

from .cross_validation import abstract_groups, grouped_splits, true_labels
from .model import ROLES


EXPECTED_LABELS = 14_679
KEYS = ["doc_type", "patent_id"]
TARGET_COLUMNS = ["status", *ROLES]
TEXT_COLUMNS = ["title", "abstract", "claims_with_terms"]
CONTEXT_WORDS = 5
WORD = re.compile(r"\w+(?:[-'’]\w+)*")

# Split at numbered claim starts while preserving continuation lines
GRANT_BOUNDARY = re.compile(r"\r?\n(?=[0-9]+[ \t]*\.[ \t])")
APPLICATION_BOUNDARY = re.compile(r"\r?\n(?=[0-9]+(?:[ \t]*[.:)][ \t]|[ \t]+[A-Z]))")


def _plural_forms(term):
    """Return the notebook's spelling variants for a term"""
    forms = {term, term + "s", term + "es"}
    if re.search(r"[^aeiou]y$", term):
        forms.add(term[:-1] + "ies")
    return forms


def _compile_matcher(forms):
    """Build a regex that tries longer keywords first at each word start"""
    trie = {}
    for form in forms:
        node = trie
        for char in form:
            node = node.setdefault(char, {})
        node[""] = {}

    def emit(node):
        """Build a regex for terms that share this prefix, trying longer matches first"""
        branches = [
            (r"[\s-]+" if char == " " else re.escape(char)) + emit(child)
            for char, child in sorted(node.items())
            if char
        ]
        if not branches:
            return ""
        pattern = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        return f"(?:{pattern})?" if "" in node else pattern

    return re.compile(r"\b(?=(" + emit(trie) + r")\b)")


# Match the notebook's default vocabulary with ambiguous terms excluded
TERMS_RX = _compile_matcher(
    form
    for terms in VOCABULARY.values()
    for term in terms
    for form in _plural_forms(re.sub(r"[\s-]+", " ", term.lower()))
)
ACRONYMS_RX = _compile_matcher(form for term in ACRONYMS for form in (term, term + "s"))
FALSE_CONTEXT_RX = {
    acronym: re.compile("|".join(patterns))
    for acronym, patterns in ACRONYM_FALSE_CONTEXTS.items()
}


def _scan_spans(pattern, text):
    """Skip matches fully contained in an earlier match"""
    end = 0
    for match in pattern.finditer(text):
        if match.end(1) > end:
            end = match.end(1)
            yield match.span(1)


def _keyword_spans(claim):
    """Yield keyword and acronym offsets in the original claim text"""
    lowered = claim.lower()
    terms = _scan_spans(TERMS_RX, lowered)
    if len(lowered) == len(claim):
        yield from terms
    else:
        # Map offsets back when Unicode lowercasing expands a character
        offsets = [index for index, char in enumerate(claim) for _ in char.lower()]
        yield from ((offsets[start], offsets[end - 1] + 1) for start, end in terms)

    masked = claim
    for acronym, pattern in FALSE_CONTEXT_RX.items():
        if acronym in masked:
            masked = pattern.sub(lambda match: " " * len(match.group()), masked)
    yield from _scan_spans(ACRONYMS_RX, masked)


def _claim_snippets(claim):
    """Yield merged context windows around keyword matches in one claim"""
    matches = sorted(_keyword_spans(claim))
    if not matches:
        return

    words = list(WORD.finditer(claim))
    starts = [word.start() for word in words]
    ends = [word.end() for word in words]
    windows = []
    for start, end in matches:
        left = max(0, bisect_right(ends, start) - CONTEXT_WORDS)
        right = min(len(words), bisect_left(starts, end) + CONTEXT_WORDS)
        if windows and left < windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], right))
        else:
            windows.append((left, right))

    for left, right in windows:
        yield " ".join(claim[starts[left]:ends[right - 1]].split())


def _snippets(claims_with_terms, first_independent_claim, doc_type):
    """Collect unique snippets in claim order for a single document"""
    boundary = GRANT_BOUNDARY if doc_type == "granted" else APPLICATION_BOUNDARY
    claims = boundary.split(claims_with_terms) if pd.notna(claims_with_terms) else []
    if doc_type == "granted" and pd.notna(first_independent_claim):
        claims.append(first_independent_claim)
    return list(dict.fromkeys(snippet for claim in claims for snippet in _claim_snippets(claim)))


def _append_snippets(abstract, claims_with_terms, first_independent_claim, doc_type):
    """Append any extracted snippets to the original abstract"""
    snippets = _snippets(claims_with_terms, first_independent_claim, doc_type)
    if not snippets:
        return abstract
    if pd.notna(abstract) and abstract:
        snippets.insert(0, abstract)
    return "\n".join(snippets)


def _join_labels(labels_path, grants_path, applications_path, expected_labels):
    """Attach the text for every labeled document by type and ID"""
    labels = pd.read_parquet(labels_path, columns=["doc_type", "doc_id", *TARGET_COLUMNS])
    labels = labels.rename(columns={"doc_id": "patent_id"})
    if len(labels) != expected_labels:
        raise ValueError(f"Expected {expected_labels:,} labels, found {len(labels):,}")
    if labels[KEYS].isna().any().any():
        raise ValueError("Labels must have a document type and ID")

    grants = pd.read_parquet(
        grants_path, columns=["patent_id", *TEXT_COLUMNS, "first_independent_claim"]
    ).assign(doc_type="granted")
    applications = (
        pd.read_parquet(applications_path, columns=["pgpub_id", *TEXT_COLUMNS])
        .rename(columns={"pgpub_id": "patent_id"})
        .assign(doc_type="application", first_independent_claim=None)
    )
    labels["patent_id"] = labels["patent_id"].astype("string")
    documents = pd.concat([grants, applications], ignore_index=True)
    documents["patent_id"] = documents["patent_id"].astype("string")
    joined = labels.merge(
        documents, on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    missing = joined.loc[joined["_merge"] != "both", KEYS]
    if not missing.empty:
        examples = missing.head().to_dict("records")
        raise ValueError(f"{len(missing):,} labels lack a matching document: {examples}")
    if not joined["patent_id"].is_unique:
        raise ValueError("Cross-validation requires unique patent IDs across document types")
    return joined.drop(columns="_merge")


def prepare_phase2(
    labels_path,
    grants_path,
    applications_path,
    output_dir,
    *,
    expected_labels=EXPECTED_LABELS,
):
    """Write the paired Phase 2 datasets and shared abstract-based folds"""
    joined = _join_labels(labels_path, grants_path, applications_path, expected_labels)
    print(f"Matched all {len(joined):,} labels exactly once", flush=True)

    baseline = joined[["patent_id", "title", "abstract", *TARGET_COLUMNS]]
    groups = abstract_groups(baseline["abstract"])
    folds = baseline[["patent_id"]].assign(abstract_group=groups, outer_fold=0)
    for fold, (_, held_out) in enumerate(grouped_splits(true_labels(baseline), groups, 5), 1):
        folds.loc[held_out, "outer_fold"] = fold

    claim_columns = ["abstract", "claims_with_terms", "first_independent_claim", "doc_type"]
    with_snippets = baseline.assign(abstract=[
        _append_snippets(*row) for row in joined[claim_columns].itertuples(index=False, name=None)
    ])
    # Keep snippets in a separate column for field-specific features
    with_claims = baseline.assign(claims=[
        "\n".join(_snippets(*row))
        for row in joined[claim_columns[1:]].itertuples(index=False, name=None)
    ])

    output_dir.mkdir(parents=True, exist_ok=True)
    baseline.to_parquet(output_dir / "baseline.parquet", index=False)
    with_snippets.to_parquet(output_dir / "with_snippets.parquet", index=False)
    with_claims.to_parquet(output_dir / "with_claims.parquet", index=False)
    folds.to_parquet(output_dir / "folds.parquet", index=False)
    print(f"Saved paired inputs and shared folds to {output_dir}", flush=True)


def main():
    """Prepare the Phase 2 files using the repository data paths"""
    prepare_phase2(
        Path("data/labels_claims.parquet"),
        Path("data/grants.parquet"),
        Path("output/ai_withclaims_2024_2025.parquet"),
        Path("data/phase2"),
    )


if __name__ == "__main__":
    main()
