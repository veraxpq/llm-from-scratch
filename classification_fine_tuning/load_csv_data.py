# Compatibility entry: logic moved to scripts/classification_finetune.py
# Run from project root pq: python scripts/classification_finetune.py
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

if __name__ == "__main__":
    from scripts.classification_finetune import main
    main()
