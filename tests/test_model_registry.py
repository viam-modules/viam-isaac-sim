"""The model registry stays consistent: every model `models/__init__.py`
registers is listed in meta.json (with a short_description the registry
accepts) and in the README Models table, and nothing is listed that is not
registered. Adding a model means touching all three.

Runs offline; imports the model modules, which need no Isaac.
"""

import ast
import importlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def registered_models():
    """{model triple: api} for every model the package registers, read from the
    import list in models/__init__.py (another test importing a submodule
    directly does not make it a registered model)."""
    tree = ast.parse((ROOT / "src/isaac_module/models/__init__.py").read_text())
    names = [a.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.level == 1
             for a in node.names]
    out = {}
    for name in names:
        module = importlib.import_module(f"isaac_module.models.{name}")
        for obj in vars(module).values():
            if isinstance(obj, type) and obj.__module__ == module.__name__ and hasattr(obj, "MODEL"):
                out[str(obj.MODEL)] = str(obj.API)
    return out


def meta_models():
    meta = json.loads((ROOT / "meta.json").read_text())
    return meta["models"]


def readme_models():
    """{model: api} from the `## Models` table (other README tables name MuJoCo models)."""
    text = (ROOT / "README.md").read_text()
    section = text.split("\n## Models", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `(viam-labs:isaac-sim:[^`]+)` \| `([^`]+)` \|", section, re.MULTILINE)
    assert len({model for model, _ in rows}) == len(rows), "a model is listed twice in the README table"
    return dict(rows)


def test_registered_models_are_found():
    registered = registered_models()
    assert len(registered) >= 14
    assert "viam-labs:isaac-sim:photo_eye" in registered
    assert registered["viam-labs:isaac-sim:photo_eye"] == "rdk:component:sensor"


def test_every_registered_model_is_in_meta_json_and_vice_versa():
    registered = registered_models()
    meta = {m["model"]: m for m in meta_models()}
    assert len(meta) == len(meta_models()), "a model is listed twice in meta.json"
    assert set(meta) == set(registered), (
        f"only registered: {sorted(set(registered) - set(meta))}; only in meta.json: {sorted(set(meta) - set(registered))}"
    )
    for model, entry in meta.items():
        assert entry["api"] == registered[model], model
        description = entry.get("short_description", "")
        assert description.strip(), f"{model} has no short_description"
        size = len(description.encode())  # the registry counts bytes (Go len())
        assert size <= 100, f"{model}: short_description is {size} bytes (limit 100)"


def test_every_registered_model_is_in_the_readme_table_and_vice_versa():
    registered = registered_models()
    table = readme_models()
    assert set(table) == set(registered), (
        f"only registered: {sorted(set(registered) - set(table))}; only in README: {sorted(set(table) - set(registered))}"
    )
    for model, api in table.items():
        assert api == registered[model].split(":")[-1], model  # the README names the API's subtype
