"""Validate the decision trace and the guarded model on paired holdouts."""
import json

from threadpoolctl import threadpool_limits

from examples.active import ROOT, summarize
from examples.check_contrast import check


if __name__ == "__main__":
    folder = ROOT/"results/framework_v03"
    summarize(json.loads((folder/"paired.json").read_text(encoding="utf-8")))
    with threadpool_limits(1):
        check(("guarded", "average", 0., 1.), "framework_v03/contrast.json")
