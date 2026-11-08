"""Run scripts/data/decontam.py from an SFT job snapshot (same CLI), e.g.

    scripts/sft/submit.sh -J sft-evals -- decon evals --root $R/tokenizer --out $R/decontam --suite sft
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import decontam  # noqa: E402

if __name__ == "__main__":
    decontam.main()
