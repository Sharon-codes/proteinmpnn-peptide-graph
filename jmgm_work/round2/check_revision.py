"""Rebuild and compare the manuscript revision's row-level model and assay diagnostics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess
import sys

import pandas as pd


def verify(root):
    root = root.resolve()
    revision = root / "jmgm_work/round2"
    scripts = [
        ("stats", "decision_review.py", ["--data-root", root / "peptide_scoring"],
         ["bim_decisions_by_margin.csv"]),
        ("struct", "check_structural_claims.py", ["--root", root],
         ["checkpoint_signs_by_decoding_order.csv", "virtual_cbeta_residues.csv",
          "virtual_cbeta_summary.csv"]),
    ]
    with TemporaryDirectory() as tmp:
        for folder, script, inputs, tables in scripts:
            output = Path(tmp) / folder
            command = [sys.executable, "-B", revision / folder / script, *inputs, "--out", output]
            subprocess.run(command, cwd=root, check=True, capture_output=True, text=True,
                           env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
            for name in tables:
                expected = pd.read_csv(revision / folder / name)
                observed = pd.read_csv(output / name)
                pd.testing.assert_frame_equal(observed, expected, check_exact=False,
                                              rtol=1e-10, atol=1e-10)
    print("Rebuilt the held-out BIM decision audit, checkpoint sign checks and C-beta geometry tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    verify(parser.parse_args().root)
