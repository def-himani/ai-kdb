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
    broader: list[str] = field(default_factory=list)  # page paths, such as /ontology/robotics/tasks/manipulation.md
    path: str = ""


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
                            list(fm.get("alt_labels") or []), [str(b) for b in fm.get("broader") or []],
                            "/ontology/" + "/".join(rel)))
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

    def narrower(self, iri: str) -> set[str]:
        """The term and every term below it, following broader links down."""
        by_path = {t.path: t.iri for t in self.terms}
        children: dict[str, set[str]] = {}
        for t in self.terms:
            for b in t.broader:
                parent = by_path.get(b if b.startswith("/") else f"/ontology/{b}.md")
                if parent:
                    children.setdefault(parent, set()).add(t.iri)
        out, todo = set(), [iri]
        while todo:
            x = todo.pop()
            if x not in out:
                out.add(x)
                todo += children.get(x, ())
        return out

    def label(self, iri: str | None) -> str | None:
        return next((t.label for t in self.terms if t.iri == iri), None) if iri else None

    def suite_in(self, text: str, benchmark: str) -> str | None:
        """The suite of this benchmark that a column or row label names, such as LIBERO-Long in 'LIBERO-Long SR'."""
        key = norm(text)
        found = [(len(norm(n)), t.iri) for t in self.terms if t.kind == "benchmarks" and t.iri != benchmark
                 and benchmark in self.broader_iris(t) for n in [t.label, *t.alt] if norm(n) and norm(n) in key]
        return max(found)[1] if found else None

    def broader_iris(self, t: Term) -> set[str]:
        by_path = {x.path: x.iri for x in self.terms}
        return {by_path.get(b if b.startswith("/") else f"/ontology/{b}.md") for b in t.broader} - {None}

    def menu(self) -> str:
        """The labels the model may use, grouped by kind, for the prompt."""
        groups: dict[str, list[str]] = {}
        for t in self.terms:
            groups.setdefault(t.kind, []).append(t.label + (f" ({', '.join(t.alt[:3])})" if t.alt else ""))
        return "\n".join(f"- {k}: " + "; ".join(v) for k, v in sorted(groups.items()))
