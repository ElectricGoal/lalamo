"""DeepSeek-OCR's remote code from a pinned Hub revision, loaded without its transformers 4.46 model classes."""

import ast
import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

__all__ = [
    "DEEPSEEK_OCR_REPO",
    "deepencoder_module",
    "preprocessing_functions",
]

DEEPSEEK_OCR_REPO = "deepseek-ai/DeepSeek-OCR"
_REVISION = "9f30c71f441d010e5429c532364a86705536c53a"


def _remote_file(filename: str) -> Path:
    return Path(hf_hub_download(DEEPSEEK_OCR_REPO, filename, revision=_REVISION))


class _AttributeDict(dict):
    """Stands in for ``easydict.EasyDict``, which deepencoder.py only uses for attribute access to its config."""

    def __getattr__(self, name: str) -> object:
        return self[name]


@cache
def deepencoder_module() -> ModuleType:
    if "easydict" not in sys.modules:
        sys.modules["easydict"] = SimpleNamespace(EasyDict=_AttributeDict)  # type: ignore[assignment]
    spec = importlib.util.spec_from_file_location("deepseek_ocr_deepencoder", _remote_file("deepencoder.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def preprocessing_functions() -> SimpleNamespace:
    """``dynamic_preprocess`` and its helper, executed from modeling_deepseekocr.py's source on their own."""
    wanted = {"find_closest_aspect_ratio", "dynamic_preprocess"}
    source = ast.parse(_remote_file("modeling_deepseekocr.py").read_text())
    functions = ast.Module(
        body=[node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in wanted],
        type_ignores=[],
    )
    namespace: dict[str, object] = {"Image": Image, "ImageOps": ImageOps}
    exec(compile(functions, "modeling_deepseekocr.py", "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in wanted})
