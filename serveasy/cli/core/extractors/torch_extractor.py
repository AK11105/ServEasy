"""TorchExtractor — handles .pt/.pth PyTorch state dict and model files."""
from __future__ import annotations

from .base import BaseExtractor


class TorchExtractor(BaseExtractor):
    """Handles PyTorch .pt/.pth files (state dicts and full models)."""

    name = "pytorch"
    priority = 60

    def can_handle(self, path: str, raw_facts: dict) -> bool:
        return raw_facts.get("format") == "pytorch"

    def extract(self, path: str, raw_facts: dict) -> dict:
        from serveasy.cli.core import pickle_scan

        raw_facts["framework"] = "pytorch"
        # Read the file's layout first, without running it: a full-model pickle (the class is
        # pickled in) cannot be opened with weights_only=True, and a TorchScript archive is not
        # a state dict at all.
        scan = pickle_scan.scan_file(path)
        layout = pickle_scan.torch_layout(scan)
        raw_facts["load_format"] = layout["load_format"]
        raw_facts["scan"] = {k: scan[k] for k in ("verdict", "container", "dangerous", "unknown")}
        if scan["verdict"] == "dangerous":
            raw_facts["blocked"] = "dangerous"
            raw_facts["errors"] = list(raw_facts.get("errors", [])) + [{
                "layer": "structural",
                "error": "checkpoint imports " + ", ".join(scan["dangerous"][:5]) + " - not loading it",
            }]
            return raw_facts
        if layout["load_format"] in ("full_model", "torchscript"):
            raw_facts["model_classes"] = layout.get("model_classes", [])
            if layout["load_format"] == "full_model":
                raw_facts["class_name"] = (layout.get("model_classes") or ["unknown"])[0].rsplit(".", 1)[-1]
                raw_facts["needs_source"] = (
                    "The class is pickled by reference; its source must be importable on the server. "
                    "Re-export as TorchScript (torch.jit.script) or ONNX to serve it without the source."
                )
            return raw_facts

        import torch

        data = torch.load(path, map_location="cpu", weights_only=True)

        if isinstance(data, dict):
            raw_facts["load_format"] = "state_dict"
            keys = list(data.keys())
            raw_facts["state_dict_keys"] = keys[:30]
            raw_facts["param_count"] = sum(
                v.numel() for v in data.values() if hasattr(v, "numel")
            )
        else:
            raw_facts["load_format"] = "full_model"
            raw_facts["class_name"] = type(data).__name__
            raw_facts["layer_names"] = [name for name, _ in data.named_children()]

        return raw_facts
