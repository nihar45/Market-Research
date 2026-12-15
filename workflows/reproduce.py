"""Rebuild in a temporary directory and verify the saved reference calculations."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
from analysis.growth import growth_table

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--paper", action="store_true", help="Typeset with Tectonic and Times New Roman")
    args = parser.parse_args()
    flags = ["--offline"] if args.offline else []
    reference = ROOT / "outputs"
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        for name in ("industries", "characteristics"):
            run("study.py", "--universe", name, "--strict-vintage", "--output", str(out), *flags)
        run("-m", "workflows.forecast", "--study", "--offline", "--as-of", "2026-10",
            "--output", str(out / "market"))
        growth_table(out).to_csv(out / "market/paired_growth.csv", index=False)
        run("-m", "unittest", "discover", "-s", "tests", "-v")
        for file in sorted(reference.glob("*/*.csv")):
            candidate = out / file.relative_to(reference)
            if file.name.startswith("forecast_") and file.name != "forecast_2026-12.csv":
                continue
            pd.testing.assert_frame_equal(pd.read_csv(file), pd.read_csv(candidate),
                                          rtol=1e-7, atol=1e-9, check_dtype=False)
            print("Verified", file.relative_to(reference))
        for name in ("industries", "characteristics"):
            expected = json.loads((reference / name / "study_results.json").read_text())
            actual = json.loads((out / name / "study_results.json").read_text())
            for key in expected.keys() - {"metadata", "sources"}:
                pd.testing.assert_frame_equal(pd.json_normalize([expected[key]] if isinstance(expected[key], dict)
                                               else expected[key]),
                                              pd.json_normalize([actual[key]] if isinstance(actual[key], dict)
                                               else actual[key]), rtol=1e-7, atol=1e-9, check_dtype=False)
    if args.paper:
        if not shutil.which("tectonic"):
            raise RuntimeError("Install Tectonic and Times New Roman to build the paper")
        run("exhibits.py")
        subprocess.run(["tectonic", "manuscript.tex"], cwd=ROOT / "paper", check=True)


if __name__ == "__main__":
    main()
