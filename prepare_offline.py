"""Install the included canonical ProteinMPNN implementation/weight in archived relative paths."""
from hashlib import sha256
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "jmgm_work/checkpoints/weights/v_48_020.pt"
VENDOR = ROOT / "peptide_scoring/msdd_work/new_runs/frozen_mpnn/vendor"
D_MODEL = ROOT / "peptide_scoring/msdd_expanded/d_variants/inputs/model"
DIGESTS = {
    "v_48_020.pt": "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd",
    "protein_mpnn_utils.py": "74c8f9b7553422a7a0bbd705874844ee103c8926c2c96f154a87e0b824071e1b",
}
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def install(source, target):
    expected = DIGESTS.get(source.name, digest(VENDOR / "LICENSE"))
    if digest(source) != expected:
        raise ValueError(f"Unexpected source digest for {source.name}")
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Existing file has different contents: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

if __name__ == "__main__":
    install(CHECKPOINT, VENDOR / CHECKPOINT.name)
    for source in (CHECKPOINT, VENDOR / "protein_mpnn_utils.py", VENDOR / "LICENSE"):
        install(source, D_MODEL / source.name)
    print("Canonical model, weight and license available in both archived import paths.")
