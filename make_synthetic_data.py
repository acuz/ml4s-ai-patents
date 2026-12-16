"""Write a small synthetic dataset with the same structure as the real data

The texts are built from templates and contain no real patent text. The labels
follow simple rules, so the scores on this data only show that the pipeline runs.
It writes the three input files under data/synthetic/ and then prepares them
with the same code as the real data, into data/synthetic/prepared/.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.model import ROLES
from src.prepare_datasets import prepare_datasets


OUTPUT_DIR = Path("data/synthetic")
DOCUMENTS = 600
SEED = 42

# (status, roles, share of documents). Rare roles are more common than in the
# real data, so that every fold still has enough examples of each category
LABEL_SETS = (
    ("not_ai", (), 0.14),
    ("no_ai_in_text", (), 0.07),
    ("labeled", ("tool",), 0.30),
    ("labeled", ("core_method",), 0.14),
    ("labeled", ("embedded",), 0.10),
    ("labeled", (), 0.06),
    ("labeled", ("enabler",), 0.06),
    ("labeled", ("core_method", "tool"), 0.04),
    ("labeled", ("embedded", "tool"), 0.05),
    ("labeled", ("core_method", "embedded"), 0.02),
    ("labeled", ("core_method", "enabler"), 0.02),
)
GRANT_SHARE = 0.7
DUPLICATE_SHARE = 0.04  # applications that repeat a grant, as in the real data
ABSTRACT_WITHOUT_AI = 0.35  # labeled documents whose AI is only in the claims
CONFUSER_SHARE = 0.15  # documents with one misleading sentence from another role

SLOTS = {
    "adj": ["first", "second", "upper", "lower", "doped", "conductive", "insulating",
            "thin", "vertical", "stacked", "porous", "annealed", "patterned", "buried"],
    "dev": ["transistor", "memory cell", "gate electrode", "photoresist layer", "wafer",
            "interconnect", "capacitor", "substrate", "dielectric layer", "bonding pad",
            "through-silicon via", "image sensor", "power module", "sense amplifier",
            "bit line", "word line", "etch chamber", "deposition tool", "probe card",
            "redistribution layer", "solder bump", "trench isolation", "channel region",
            "spacer", "contact plug", "flash array", "photodiode", "heat sink"],
    "quantity": ["temperature", "pressure", "current", "resistance", "film thickness",
                 "line width", "leakage current", "threshold voltage", "overlay error"],
    "net": ["neural network", "convolutional neural network", "deep neural network",
            "recurrent neural network", "graph neural network"],
    "hw": ["neural processing unit", "AI accelerator", "neural network accelerator",
           "inference chip", "deep learning accelerator"],
    "model": ["trained model", "machine learning model", "learned model", "neural network"],
    "ml": ["machine learning", "deep learning", "artificial intelligence"],
    "method": ["reinforcement learning", "transfer learning", "supervised learning",
               "federated learning"],
    "app": ["computer vision", "pattern recognition", "image classification"],
    "data": ["images", "sensor data", "wafer maps", "spectra"],
}

GENERIC = [
    "A {adj} {dev} is formed over the {dev}.",
    "The {dev} is coupled to a {adj} {dev} through a {dev}.",
    "A method includes depositing a {adj} {dev} on the {dev} and annealing it.",
    "The {dev} has a {quantity} that stays within a predetermined range.",
    "A controller adjusts a voltage applied to the {dev} based on a measured {quantity}.",
    "The {adj} {dev} is separated from the {dev} by a {adj} {dev}.",
    "An opening is etched through the {dev} to expose the {adj} {dev}.",
]
ROLE_PHRASES = {
    "core_method": [
        "training a {net} on labeled {data} with gradient descent",
        "a {hw} that performs the matrix multiplications of a {net}",
        "a spiking {net} in which each synapse is a {adj} {dev}",
        "an inference engine that quantizes the weights of the {net}",
        "updating the weights of a {net} using {method}",
    ],
    "enabler": [
        "a high-bandwidth memory stacked on a {hw}",
        "an interposer that delivers power to a {hw}",
        "a heat spreader sized for the hot spots of a {hw}",
        "a package substrate that connects the {dev} to a {hw}",
    ],
    "embedded": [
        "a controller of the {dev} that sets read voltages with a {model}",
        "an image sensor that detects objects with an on-chip {net}",
        "a battery circuit that predicts its own aging with a {model}",
        "a sensor that classifies vibration signals with a {model} during operation",
    ],
    "tool": [
        "classifying defects on the {dev} with a {net}",
        "correcting the mask layout of the {dev} with {ml}",
        "predicting the {quantity} of the {dev} with a {model}",
        "inspecting the {dev} with {app}",
        "tuning the recipe of the {dev} with {method}",
    ],
    "context": [
        "the {dev} can be used in servers for {ml} applications",
        "such devices are used in data centers that run {ml} workloads",
        "the {dev} may be part of a phone, a car or an {ml} system",
    ],
    # Uses of AI terms that do not involve AI, like the keyword false hits
    "false_hit": [
        "stimulating a biological neural network in tissue with the {dev}",
        "the {dev} transfers charge to the {adj} {dev} by a self-learning mechanical latch",
    ],
}
TITLES = {
    "core_method": ["{net} training method", "{hw} with {adj} {dev}"],
    "enabler": ["Package for a {hw}", "Memory module for a {hw}"],
    "embedded": ["{dev} controller with a {model}", "Smart {dev} using a {model}"],
    "tool": ["Inspection of a {dev} using {ml}", "Process control for a {dev}"],
    "context": ["{adj} {dev} for computing systems"],
    "plain": ["{adj} {dev} and method of forming the same", "{dev} with a {adj} {dev}"],
}


def _fill(template, rng):
    """Replace every {slot} with a random value for that slot"""
    parts = template.split("{")
    out = [parts[0]]
    for part in parts[1:]:
        slot, rest = part.split("}", 1)
        out.append(str(rng.choice(SLOTS[slot])) + rest)
    return "".join(out)


def _pick(templates, rng):
    return _fill(str(rng.choice(templates)), rng)


def _sentence(phrase):
    return phrase[0].upper() + phrase[1:] + "."


def _document(status, roles, rng):
    """Write a title, an abstract and claims whose wording follows the labels"""
    if status == "not_ai":
        sources = ["false_hit"]
    elif status == "no_ai_in_text":
        sources = []
    else:
        sources = list(roles) or ["context"]
    title = _pick(TITLES[sources[0] if sources and sources[0] != "false_hit" else "plain"], rng)
    title = title[0].upper() + title[1:]

    abstract = [_pick(GENERIC, rng) for _ in range(rng.integers(2, 4))]
    if sources and (status != "labeled" or rng.random() > ABSTRACT_WITHOUT_AI):
        abstract.extend(_sentence(_pick(ROLE_PHRASES[source], rng)) for source in sources)
    if rng.random() < CONFUSER_SHARE:
        other = [key for key in ("core_method", "enabler", "embedded", "tool", "context")
                 if key not in sources]
        abstract.append(_sentence(_pick(ROLE_PHRASES[str(rng.choice(other))], rng)))
    order = rng.permutation(len(abstract))
    abstract = " ".join(abstract[i] for i in order)

    claims = []
    for number, source in enumerate(sources * int(rng.integers(1, 3)), start=int(rng.integers(2, 6))):
        claims.append(f"{number}. The method of claim 1, wherein {_pick(ROLE_PHRASES[source], rng)}.")
    first_claim = "1. A method comprising: " + _pick(GENERIC, rng).lower().rstrip(".") + "."
    return {
        "title": title,
        "abstract": abstract,
        "claims_with_terms": "\n".join(claims) if claims else None,
        "first_independent_claim": first_claim,
    }


def make_synthetic_data(documents=DOCUMENTS, seed=SEED):
    """Return the label, grant and application tables"""
    rng = np.random.default_rng(seed)
    shares = np.array([share for *_, share in LABEL_SETS])
    counts = np.floor(shares / shares.sum() * documents).astype(int)
    counts[np.argmax(counts)] += documents - counts.sum()
    label_sets = np.repeat(np.arange(len(LABEL_SETS)), counts)
    rng.shuffle(label_sets)

    rows = []
    for index, label_set in enumerate(label_sets):
        status, roles, _ = LABEL_SETS[label_set]
        granted = rng.random() < GRANT_SHARE
        year = int(rng.integers(2016, 2025) if granted else rng.integers(2024, 2026))
        # IDs that cannot be mistaken for real patent numbers
        doc_id = f"SYN-{'G' if granted else 'A'}{index:05d}"
        rows.append({
            "doc_id": doc_id, "doc_type": "granted" if granted else "application",
            "year": year, "status": status,
            **{role: role in roles for role in ROLES},
            "context_only": status == "labeled" and not roles,
            **_document(status, roles, rng),
        })
    frame = pd.DataFrame(rows)

    # Some applications repeat a grant, so the near-duplicate grouping has work to do
    grants = frame.index[frame["doc_type"].eq("granted")]
    applications = frame.index[frame["doc_type"].eq("application")]
    copies = rng.choice(applications, size=int(DUPLICATE_SHARE * documents), replace=False)
    sources = rng.choice(grants, size=len(copies), replace=False)
    copied = ["title", "abstract", "claims_with_terms", "status", *ROLES, "context_only"]
    frame.loc[copies, copied] = frame.loc[sources, copied].to_numpy()

    labels = frame[["doc_id", "doc_type", "year", "status", *ROLES, "context_only"]]
    grant_rows = frame[frame["doc_type"].eq("granted")]
    grants = grant_rows.rename(columns={"doc_id": "patent_id"})[
        ["patent_id", "year", "title", "abstract", "claims_with_terms", "first_independent_claim"]
    ]
    application_rows = frame[frame["doc_type"].eq("application")]
    applications = application_rows.rename(columns={"doc_id": "pgpub_id"})[
        ["pgpub_id", "year", "title", "abstract", "claims_with_terms"]
    ]
    return labels, grants, applications


def write_synthetic_data(output_dir=OUTPUT_DIR, documents=DOCUMENTS, seed=SEED):
    """Write the three input files and prepare them like the real data"""
    labels, grants, applications = make_synthetic_data(documents, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        output_dir / "labels_claims.parquet",
        output_dir / "grants.parquet",
        output_dir / "ai_withclaims_2024_2025.parquet",
    )
    for table, path in zip((labels, grants, applications), paths):
        table.to_parquet(path, index=False)
    prepare_datasets(*paths, output_dir / "prepared", expected_labels=documents)
    return output_dir / "prepared"


def main():
    """Write the synthetic dataset and print the commands to evaluate it"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--documents", type=int, default=DOCUMENTS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    prepared = write_synthetic_data(args.output_dir, args.documents, args.seed)
    print("Evaluate it with:")
    for name in ("baseline", "with_claims"):
        print(f"  python -m src.cross_validation --input {prepared / name}.parquet "
              f"--folds {prepared / 'folds.parquet'} --output-dir output/synthetic/{name}")


if __name__ == "__main__":
    main()
