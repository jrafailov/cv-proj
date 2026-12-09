"""Shared test setup. No test needs data, model weights or the network."""

import sys
from pathlib import Path

# The scripts are plain files, not a package. This lets a test write `import make_figures`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
