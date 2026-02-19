# Compatibility entry: logic moved to scripts/instruction_generate.py
# Run from project root pq: python scripts/instruction_generate.py
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

if __name__ == "__main__":
    from scripts.instruction_generate import main
    main()
