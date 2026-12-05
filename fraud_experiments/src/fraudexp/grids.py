"""Enumerate the 60 predetermined candidates in simplest-first order.

Order within a configuration (used only for tie-breaks): classifier settings in the
simplest-first order of Methodology Section 5; for SMOTE configurations, the
classifier setting is the outer loop and the SMOTE ratio r (smaller first) the inner loop.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Candidate:
    candidate_id: str          # e.g. "C6_k07"
    config_id: str             # C1..C9
    classifier: str            # LR | RF | XGB
    strategy: str              # none | class_weight | smote
    params: dict = field(hash=False)
    smote_ratio: float | None
    order: int                 # 0 = simplest

    def as_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "config_id": self.config_id,
                "classifier": self.classifier, "strategy": self.strategy,
                "params": dict(self.params), "smote_ratio": self.smote_ratio, "order": self.order}


def enumerate_candidates(cfg: dict, drop_ratios: tuple = ()) -> list[Candidate]:
    """IDs and order are always assigned on the FULL grid, then dropped ratios are removed, so a
    candidate ID means the same settings under the full plan and under the runtime fallback."""
    out = []
    ratios = list(cfg["smote"]["ratios_simplest_first"])
    for cid, spec in cfg["configurations"].items():
        grid = cfg["classifiers"][spec["classifier"]]["grid_simplest_first"]
        combos = ([(p, r) for p in grid for r in ratios] if spec["strategy"] == "smote"
                  else [(p, None) for p in grid])
        for k, (p, r) in enumerate(combos):
            if r is not None and r in drop_ratios:
                continue
            out.append(Candidate(f"{cid}_k{k:02d}", cid, spec["classifier"], spec["strategy"], dict(p), r, k))
    return out


def candidate_counts(cands: list[Candidate]) -> dict:
    counts = {}
    for c in cands:
        counts[c.config_id] = counts.get(c.config_id, 0) + 1
    return counts
