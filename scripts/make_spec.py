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


def entity_names() -> set[str]:
    """Normalized names of every model and dataset row: a proposed term with one of these names is a mistake
    (a model proposed as a robot, a dataset proposed as a collection method)."""
    try:
        from kdb_tools.lake import Lake, load_config
        lake = Lake.open(load_config(ROOT / "kdb.toml"))
    except Exception:
        return set()
    try:
        out = set()
        for table in ("models", "datasets"):
            for title, aliases in lake.con.execute(f"SELECT title, aliases FROM {table}").fetchall():
                out |= {norm(n) for n in [title, *(aliases or [])]}
        return out
    finally:
        lake.close()


GENERIC = re.compile(r"\b(evaluations?|suites?|tasks?|benchmarks?|setups?|environments?|robot)\b", re.I)


def family_key(label: str) -> str:
    """'BridgeData V2 evaluation', '... WidowX evaluation suite': one benchmark, so one term."""
    return norm(GENERIC.sub("", label)) or norm(label)


def plausible(p: dict, entities: set[str]) -> bool:
    label = p["label"]
    key = norm(label)
    if key in {"na", "none", "unknown", "other", "average", "mean", "total", ""} or len(label) > 60:
        return False
    if key in entities or key.removesuffix("dataset") in entities:
        return False
    if p["kind"] == "roles":  # the seed roles (pretraining, fine-tuning, co-training...) cover how data is used
        return False
    if re.search(r"quantiz|precision|fine-?tun|lora|from scratch", label, re.I):
        return False  # model settings and training methods are not conditions
    if p["kind"] == "collection" and re.search(r"dataset|data\b|corpus|generali[sz]ation", label, re.I):
        return False  # a collection term is a method of gathering data, not a dataset
    if p["kind"] == "embodiments" and re.search(r"\b(llm|vlm|llama|gpt|pali|palm|transformer|resnet|vit|lstm|rnn|"
                                                r"model|dataset|camera|headset|laptop|nuc|controller|desk|gripper)", label, re.I):
        return False
    if key in {"tasks", "task", "skill", "benchmarks", "embodiments", "perturbations", "match", "variant"}:
        return False
    if p["kind"] == "perturbations" and re.search(r"#|steps|buffer|lr |decay|attention|chunking|mixture|expert|latency", label, re.I):
        return False  # hyperparameters and architecture choices are not test conditions
    if p["kind"] == "tasks" and re.search(r"libero|simpler|calvin|suite|benchmark|metric|results|horizon$|control$", label, re.I):
        return False
    return True


def main() -> int:
    terms = Terms.load(ROOT / "kdb")
    entities = entity_names()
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
        families = {family_key(t["pref_label"]): t for t in spec["terms"]}
        for p in proposals:
            if not plausible(p, entities):
                continue
            fam = families.get(family_key(p["label"]))
            if fam is not None and fam["kind"] == p["kind"] and norm(p["label"]) not in taken:
                fam.setdefault("alt_labels", []).append(p["label"])  # a variant name of a term already proposed
                taken.add(norm(p["label"]))
                continue
            any_kind = ("tasks", "benchmarks", "embodiments", "perturbations", "models", "collection", "roles")
            if p["kind"] not in kinds or norm(p["label"]) in taken or terms.resolve(p["label"], *any_kind):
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
            families[family_key(p["label"])] = term
            taken |= {norm(p["label"]), *map(norm, alts)}
            added += 1
        if spec["terms"]:
            path.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"{path.relative_to(ROOT)}: {added} new, {len(spec['terms'])} terms in all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
