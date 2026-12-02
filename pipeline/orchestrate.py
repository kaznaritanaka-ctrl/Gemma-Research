#!/usr/bin/env python3
"""VM-side orchestrator: run one experiment spec on Colab via the Colab CLI.

Usage:
  python3 orchestrate.py <spec.json> <run_name> [--gpu T4] [--keep]

Steps: create session -> upload runner+spec -> install deps (single pip
resolution, per the notebook's dependency lesson) -> exec runner with no
idle timeout -> download results -> stop session (unless --keep).
Outputs land in runs/<run_name>/.
"""
import argparse, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
COLAB = os.path.expanduser("~/.local/bin/colab")
DEPS = ["transformers", "torch", "accelerate", "safetensors", "huggingface_hub"]


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, **kw)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(cmd)}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("run_name")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    session = f"exp-{args.run_name}"[:30]
    run_dir = os.path.join(HERE, "runs", args.run_name)
    os.makedirs(os.path.join(run_dir, "texts"), exist_ok=True)
    shutil.copy(args.spec, os.path.join(run_dir, "spec.json"))

    t0 = time.time()
    try:
        run([COLAB, "new", "-s", session, "--gpu", args.gpu])
        # create remote dirs
        mkdir_code = "import os; os.makedirs('/content/exp/out/texts', exist_ok=True); print('dirs ok')"
        p = os.path.join(run_dir, "_mkdir.py")
        open(p, "w").write(mkdir_code + "\n")
        run([COLAB, "exec", "-s", session, "--timeout", "120", "-f", p])
        run([COLAB, "upload", "-s", session, os.path.join(HERE, "runner.py"), "/content/exp/runner.py"])
        run([COLAB, "upload", "-s", session, os.path.abspath(args.spec), "/content/exp/spec.json"])
        run([COLAB, "install", "-s", session] + DEPS)
        run([COLAB, "exec", "-s", session, "--timeout", "0", "-f", os.path.join(HERE, "runner.py")])
        for remote, local in [
            ("/content/exp/out/results_long.csv", os.path.join(run_dir, "results_long.csv")),
            ("/content/exp/out/meta.json", os.path.join(run_dir, "meta.json")),
        ]:
            run([COLAB, "download", "-s", session, remote, local])
        # per-perturbation raw texts
        spec = json.load(open(args.spec))
        for pert in spec["perturbations"]:
            run([COLAB, "download", "-s", session,
                 f"/content/exp/out/texts/{pert['id']}.txt",
                 os.path.join(run_dir, "texts", f"{pert['id']}.txt")])
    finally:
        if not args.keep:
            subprocess.run([COLAB, "stop", "-s", session])
    print(f"[orchestrate] done in {round(time.time()-t0,1)}s -> {run_dir}")


if __name__ == "__main__":
    main()
