"""Run several pipeline steps in ONE process on one loaded model (for models that load slowly, e.g. Qwen3-Omni, ~19 min).

Each step is a quoted string: "<script> <args...>" with script in {search, pin_run, phrases}; --model is added.
Usage: python run_steps.py --model qwen3omni "search --form text" "pin_run rerank --setting A"
"""
import argparse
import shlex
import sys
import time

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _load(name):
    """Load multi/<name>.py by its exact path (replication/speech has scripts with the same names; never import those)."""
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"multi_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == path, (name, mod.__file__)
    return mod


SCRIPTS = {name: _load(name) for name in ("phrases", "search", "pin_run", "combine_pick")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("steps", nargs="+")
    args = ap.parse_args()
    for name, mod in SCRIPTS.items():
        print(f"step script {name}: {mod.__file__}", flush=True)
    for step in args.steps:
        parts = shlex.split(step)
        t0 = time.time()
        print(f"=== step: {step}", flush=True)
        sys.argv = [parts[0]] + parts[1:] + ["--model", args.model]
        SCRIPTS[parts[0]].main()
        print(f"=== done: {step} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
