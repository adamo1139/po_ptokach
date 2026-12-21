"""Copy the pinned lm-eval package to the CodeSOTA dependency overlay."""

from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

site_packages, overlay = map(Path, sys.argv[1:])
source = site_packages / "lm_eval"
with TemporaryDirectory(dir=overlay) as temporary:
    copied = Path(temporary) / "lm_eval"
    # Preserve the pinned task YAMLs and text scoring code.
    shutil.copytree(source, copied, ignore=shutil.ignore_patterns("__pycache__"))
    vision = copied / "models" / "hf_vlms.py"
    vision.write_text(
        vision.read_text().replace(
            "transformers.AutoModelForVision2Seq",
            "transformers.AutoModelForImageTextToText",
        )
    )
    destination = overlay / "lm_eval"
    if destination.exists():
        shutil.rmtree(destination)
    copied.rename(destination)

print(f"CodeSOTA lm-eval {distribution('lm-eval').version}: {destination}")
