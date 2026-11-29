import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Run validate_predictions.py (official one if present next to this file)")
    p.add_argument("--validator", default="data/round1/round1/validate_predictions.py")
    p.add_argument("--predictions", required=True)
    p.add_argument("--classes-file")
    p.add_argument("--images-dir")
    a = p.parse_args()
    if not Path(a.validator).exists():
        sys.exit(f"Validator not found at {a.validator}")
    cmd = [sys.executable, a.validator, "--predictions", a.predictions]
    if a.classes_file:
        cmd += ["--classes-file", a.classes_file]
    if a.images_dir:
        cmd += ["--images-dir", a.images_dir]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
