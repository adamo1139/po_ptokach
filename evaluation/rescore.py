"""Rescore an existing GPQA run without contacting vLLM."""

import argparse
import json
from pathlib import Path

from evaluation.thinking import rescore_gpqa

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    print(json.dumps(rescore_gpqa(parser.parse_args().run), indent=2))
