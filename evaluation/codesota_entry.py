"""Run CodeSOTA with the pinned lm-eval's vision import adapted to Transformers 5."""

import runpy
import sys
from importlib.machinery import PathFinder, SourceFileLoader

import transformers


class VisionImportLoader(SourceFileLoader):
    def get_code(self, fullname):
        # Compile from source so this process neither reads nor writes patched pyc files.
        source = self.get_data(self.path)
        return self.source_to_code(
            source.replace(
                b"transformers.AutoModelForVision2Seq",
                b"transformers.AutoModelForImageTextToText",
            ),
            self.path,
        )


class VisionImportFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "lm_eval.models.hf_vlms":
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            spec.loader = VisionImportLoader(fullname, spec.loader.path)
        return spec


if int(transformers.__version__.split(".")[0]) >= 5:
    sys.meta_path.insert(0, VisionImportFinder())

from lm_eval.models.huggingface import HFLM  # noqa: E402,F401

if __name__ == "__main__" and sys.argv[1:] != ["--check-import"]:
    runpy.run_module("codesota.runner", run_name="__main__", alter_sys=True)
