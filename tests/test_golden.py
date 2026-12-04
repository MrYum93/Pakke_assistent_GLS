"""Checks that the eval set itself is valid. A typo in golden.jsonl would silently make a case
always pass or always fail, so the dataset gets tests like any other code. No API key needed."""

import json
from typing import get_args

from app.config import ROOT
from app.graph import FinalRoute

CASES = [
    json.loads(line)
    for line in (ROOT / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
DOCS = {p.name for p in (ROOT / "data" / "docs").glob("*.md")}


def test_enough_cases_for_every_route():
    routes = [c["route"] for c in CASES]
    assert len(CASES) >= 15
    assert all(routes.count(r) >= 3 for r in get_args(FinalRoute))  # incl. 3+ blocked attacks


def test_ids_are_unique():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))


def test_cases_are_well_formed():
    for c in CASES:
        assert {"id", "question", "route", "docs", "facts"} <= set(c) <= {
            "id", "question", "route", "docs", "facts", "must_not_contain"
        }, c["id"]
        assert c["route"] in get_args(FinalRoute), c["id"]
        assert set(c["docs"]) <= DOCS, f"{c['id']} points at a document that does not exist"
        # Refusals are checked against fixed strings; everything else needs facts.
        assert bool(c["facts"]) == (c["route"] not in ("off_topic", "blocked")), c["id"]
