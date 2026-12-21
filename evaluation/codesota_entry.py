"""Run CodeSOTA with the legacy vision import used by its pinned lm-eval."""

import runpy
import sys

import transformers

if not hasattr(transformers, "AutoModelForVision2Seq"):
    transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText

from lm_eval.models.huggingface import HFLM  # noqa: E402,F401

if __name__ == "__main__" and sys.argv[1:] != ["--check-import"]:
    runpy.run_module("codesota.runner", run_name="__main__", alter_sys=True)
