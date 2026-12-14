"""Single-writer, sequential ask/tell with atomic checkpoints."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .graph import Learned
from .search import select
from .space import Real


@dataclass(frozen=True)
class Config:
    budget: int = 24
    initial: int = 6
    seed: int = 42
    pool: int = 16
    draws: int = 128
    refine: int = 2
    strata_limit: int = 32
    candidates: int = 512
    fantasies: int = 0
    shortlist: int = 5
    freeze_guard: bool = False
    value_mode: str = "continuation"

    def __post_init__(self):
        if (not all(type(v) is int for k,v in asdict(self).items()
                    if k not in ("freeze_guard", "value_mode")) or
                type(self.freeze_guard) is not bool or type(self.value_mode) is not str or
                self.value_mode not in ("continuation", "mechanism_voi") or
                (self.value_mode != "continuation" and self.fantasies == 0) or
                self.shortlist < 2 or
                self.fantasies < 0 or self.fantasies > self.draws or self.fantasies == 1 or
                self.fantasies & (self.fantasies-1) or
                not 0 <= self.initial <= self.budget or self.budget < 1 or
                min(self.seed, self.refine) < 0 or min(self.pool, self.strata_limit, self.candidates) < 1 or
                self.draws < 2 or self.draws & (self.draws-1)):
            raise ValueError("Invalid settings; draws must be a power of two")


def signature(graph, cfg, revision):
    paths = {b: [{k:v for k,v in asdict(n).items() if v is not None} if isinstance(n, Learned) else [n.name, n.parents]
                 for n in path] for b, path in graph.paths.items()}
    dims = {b: {k: asdict(v) if isinstance(v, Real) else v for k, v in d.items()}
            for b, d in graph.space.branches.items()}
    return json.loads(json.dumps(dict(revision=revision, config=asdict(cfg), paths=paths,
                                      dims=dims, constraints=graph.constraints, objective=graph.objective)))


class Optimizer:
    def __init__(self, graph, cfg, *, revision, checkpoint=None):
        if cfg.fantasies and any(n.local for n in graph.specs.values()):
            raise ValueError("Local transfer requires one-step acquisition (fantasies=0)")
        self.graph, self.cfg = graph, cfg
        self.path = Path(checkpoint) if checkpoint else None
        self.meta = signature(graph, cfg, revision)
        self.history, self.pending = [], None
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for path in data["meta"]["paths"].values():
                for node in path:
                    if isinstance(node, dict) and node.get("local"):
                        node["local"].setdefault("reserve", False)
            for key, value in (("fantasies", 0), ("shortlist", 5), ("freeze_guard", False)):
                data["meta"]["config"].setdefault(key, value)
            data["meta"]["config"].setdefault("value_mode", "continuation")
            data["meta"]["config"].setdefault("strata_limit", 32)
            if "candidates" not in data["meta"]["config"]:
                if len(data["history"]) < cfg.budget:
                    raise ValueError("Start a fresh run for the new candidate policy")
                data["meta"]["config"]["candidates"] = 512
            if data["meta"] != self.meta:
                raise ValueError("Incompatible problem revision or optimizer settings")
            self.history, self.pending = data["history"], data["pending"]

    def _save(self, history, pending):
        data = dict(meta=self.meta, history=history, pending=pending)
        text = json.dumps(data, indent=2, allow_nan=False)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(self.path.suffix + ".tmp")
            temp.write_text(text, encoding="utf-8")
            temp.replace(self.path)
        self.history, self.pending = history, pending

    @property
    def best(self):
        rows = (r for r in self.history if r["feasible"])
        return deepcopy(min(rows, key=lambda r: r["objective"], default=None))

    def ask(self):
        if self.pending is None:
            if len(self.history) >= self.cfg.budget:
                raise StopIteration("Budget exhausted")
            best = self.best
            start = perf_counter()
            with threadpool_limits(1):
                design, detail = select(self.graph, self.history, best and best["objective"], self.cfg)
            self._save(self.history, dict(id=len(self.history), design=design, detail=detail,
                                          selection_s=perf_counter()-start))
        return deepcopy(self.pending)

    def tell(self, call_id, *, values=None, status="complete", reason="", elapsed_s=None):
        if self.pending is None or call_id != self.pending["id"]:
            raise ValueError("No matching pending request")
        row = dict(self.pending, status=status, reason=reason, elapsed_s=elapsed_s,
                   values={}, feasible=False, objective=None, constraints={})
        if status == "complete":
            obs = self.graph.observed(row["design"], values or {})
            row["values"] = {k: obs[k] for k in values or {}}
            row["objective"] = float(obs[self.graph.objective])
            row["constraints"] = {k: float(obs[k]) for k in self.graph.constraints}
            row["feasible"] = all(v <= 0 for v in row["constraints"].values())
        elif status not in ("failed", "stopped") or values or not reason:
            raise ValueError("A failure or early stop requires a reason and no regression targets")
        self._save(self.history+[row], None)
        return deepcopy(row)

    def run(self, evaluate):
        """Unexpected adapter errors propagate, leaving the exact request pending."""
        while True:
            try:
                request = self.ask()
            except StopIteration:
                return self.best
            start = perf_counter()
            result = evaluate(request["design"], request["id"])
            self.tell(request["id"], elapsed_s=perf_counter()-start, **result)
