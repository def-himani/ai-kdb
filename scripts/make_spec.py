"""Turn the agent's term proposals (proposals/*.yaml) into seed specs that extend the course ontologies.

    uv run python scripts/make_spec.py
    uv run okf-seed kdb --spec ontology-specs/def-himani-robotics.yaml
    uv run okf-seed kdb --spec ontology-specs/def-himani-vla-datasets.yaml
    uv run okf-validate kdb

Each proposal already carries a quote the agent's validator found on its page. Labels the ontology
already has are skipped, so running this again after seeding changes nothing. okf-seed writes the
Term pages through the SeedOntology action, so they are logged like every other change.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdbagent.terms import Terms, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEAM = re.search(r'^team\s*=\s*"([^"]+)"', (ROOT / "kdb.toml").read_text(), re.M).group(1)
SPECS = {
    "robotics": ({"tasks", "benchmarks", "embodiments", "perturbations"}, ["robotics"]),
    "vla-datasets": ({"collection", "roles"}, ["vla-datasets", "datasets"]),
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower().replace("π", "pi")).strip("-")


def main() -> int:
    terms = Terms.load(ROOT / "kdb")
    proposals = [p for f in sorted((ROOT / "proposals").glob("*.yaml")) for p in yaml.safe_load(f.read_text()) or []]
    (ROOT / "ontology-specs").mkdir(exist_ok=True)
    for parent, (kinds, family) in SPECS.items():
        domain = f"{TEAM}-{parent}"
        path = ROOT / "ontology-specs" / f"{domain}.yaml"
        spec = yaml.safe_load(path.read_text()) if path.exists() else {
            "domain": domain, "title": f"{TEAM} {parent} terms",
            "description": f"Terms the library needs that the {parent} ontology lacks.",
            "base_iri": f"https://kdb.aegean.ai/vla/{TEAM}/{parent}/", "extends": [parent], "papers": {}, "terms": []}
        taken = {norm(t["pref_label"]) for t in spec["terms"]} | {norm(a) for t in spec["terms"] for a in t.get("alt_labels", [])}
        added = 0
        for p in proposals:
            if norm(p["label"]) in {"na", "none", "unknown", "other", ""} or len(p["label"]) > 60:
                continue
            if p["kind"] not in kinds or norm(p["label"]) in taken or terms.resolve(p["label"], p["kind"]):
                continue
            key = "p" + p["arxiv"].replace(".", "")
            spec["papers"][key] = p["arxiv"]
            alts = [a for a in p.get("alt_labels") or [] if norm(a) not in taken and norm(a) != norm(p["label"])
                    and not terms.resolve(a, p["kind"])]
            term = {"slug": slug(p["label"]), "kind": p["kind"], "pref_label": p["label"]}
            if alts:
                term["alt_labels"] = alts
            if p.get("broader"):
                b = next((t for t in terms.of_kind(p["kind"]) if t.ontology in family and terms.resolve(p["broader"], p["kind"]) == t.iri), None)
                if b:
                    term["broader"] = [f"{b.ontology}/{b.kind}/{b.iri.rsplit('/', 1)[-1]}"]
            term["scope"] = [{"text": p["definition"], "quote": {"paper": key, "page": p["page"], "text": p["quote"]}}]
            spec["terms"].append(term)
            taken |= {norm(p["label"]), *map(norm, alts)}
            added += 1
        if spec["terms"]:
            path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"{path.relative_to(ROOT)}: {added} new, {len(spec['terms'])} terms in all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
