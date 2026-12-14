"""Show the source positions and learned rules behind one SCAN prediction."""

import argparse
import json

from src.data import PROJECT, SPLITS
from src.trace import TraceLearner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SPLITS), default="mcd1")
    parser.add_argument("instruction")
    args = parser.parse_args()
    path = PROJECT / "results" / "structural" / args.split / "trace_fit.json"
    model = TraceLearner.restore(json.loads(path.read_bytes()))
    words = tuple(args.instruction.split())
    if not words:
        parser.error("Provide a nonempty instruction")
    plan = model.derive(words)
    if plan is None:
        print(json.dumps({"command": words, "status": "unsupported"}, indent=2))
        return
    print(json.dumps({"command": words, "rules": plan.steps,
                      "source_positions_1_based": [i + 1 for i in plan.trace],
                      "actions": model.render(words, plan.trace)}, indent=2))


if __name__ == "__main__":
    main()
