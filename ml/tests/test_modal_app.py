"""Phase 10: the Modal deployment stays in step with the service requirements.

Parsed with ``ast`` so the test runs without the ``modal`` package installed.
"""

from __future__ import annotations

import ast
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
MODAL_APP = ML_DIR / "deploy" / "modal_app.py"


def _requirements(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            out += _requirements(path.parent / line[3:].strip())
        else:
            out.append(line)
    return out


def _packages() -> list[str]:
    tree = ast.parse(MODAL_APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PACKAGES" for t in node.targets):
            return [ast.literal_eval(e) for e in node.value.elts]
    raise AssertionError("PACKAGES not found in modal_app.py")


def test_modal_packages_match_requirements():
    wanted = {r for r in _requirements(ML_DIR / "requirements.txt") if not r.startswith("pytest")}
    assert set(_packages()) == wanted


def test_modal_app_ships_the_service_packages_and_no_docker():
    src = MODAL_APP.read_text(encoding="utf-8")
    assert 'ML_DIR / "inference"' in src
    assert 'ML_DIR / "runway_cv"' in src
    assert "Dockerfile" not in src and "from_dockerfile" not in src
    # production never silently serves demo output: yolo unless demo is chosen explicitly
    assert 'os.environ.get("RUNWAYAI_MODAL_INFERENCE_MODE", "yolo")' in src
    assert '"INFERENCE_MODE": INFERENCE_MODE' in src
