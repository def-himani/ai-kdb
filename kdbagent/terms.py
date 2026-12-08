"""The ontology terms the rows may use, read from the Term pages in the kDB.

A row stores a term's IRI. The model names a term by one of its labels, as the paper writes it, and
resolve() turns that label into the IRI. Labels are compared after normalizing, so "pick-place",
"Pick and place" and "PnP" all find the pick-and-place term through its pref_label and alt_labels.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROBOTICS_KINDS = {"tasks", "benchmarks", "embodiments", "perturbations", "models"}
DATASET_KINDS = {"collection", "roles", "modalities"}


def norm(label: str) -> str:
    s = unicodedata.normalize("NFKC", label).lower().replace("π", "pi").replace("&", "and")
    s = re.sub(r"\band\b", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)


@dataclass
class Term:
    iri: str
    label: str
    ontology: str  # robotics, datasets, vla-datasets, or one of ours
    kind: str  # tasks, benchmarks, embodiments, perturbations, models, collection, roles, ...
    alt: list[str] = field(default_factory=list)
    broader: list[str] = field(default_factory=list)


@dataclass
class Terms:
    terms: list[Term] = field(default_factory=list)

    @classmethod
    def load(cls, root: Path) -> "Terms":
        out = []
        for page in sorted((root / "ontology").glob("*/**/*.md")):
            text = page.read_text(encoding="utf-8")
            if not text.startswith("---"):
                continue
            try:
                fm = yaml.safe_load(text.split("---", 2)[1]) or {}
            except yaml.YAMLError:
                continue
            if fm.get("type") != "Term" or not fm.get("iri"):
                continue
            rel = page.relative_to(root / "ontology").parts
            out.append(Term(fm["iri"], fm.get("pref_label") or page.stem, rel[0], rel[1] if len(rel) > 2 else "",
                            list(fm.get("alt_labels") or []), list(fm.get("broader") or [])))
        return cls(out)

    def of_kind(self, *kinds: str) -> list[Term]:
        return [t for t in self.terms if t.kind in kinds]

    def resolve(self, label: str | None, *kinds: str) -> str | None:
        """The IRI of the term of one of these kinds that has this label, or None."""
        if not label:
            return None
        if label.startswith("https://"):
            return label if any(t.iri == label for t in self.of_kind(*kinds)) else None
        key = norm(label)
        for t in self.of_kind(*kinds):
            if key in {norm(t.label), *map(norm, t.alt)} or key == norm(t.iri.rsplit("/", 1)[-1]):
                return t.iri
        return None

    def menu(self) -> str:
        """The labels the model may use, grouped by kind, for the prompt."""
        groups: dict[str, list[str]] = {}
        for t in self.terms:
            groups.setdefault(t.kind, []).append(t.label + (f" ({', '.join(t.alt[:3])})" if t.alt else ""))
        return "\n".join(f"- {k}: " + "; ".join(v) for k, v in sorted(groups.items()))
