"""Built-in task defaults from the packaged Inspect run configuration."""

from copy import deepcopy
from importlib.resources import files
from typing import Any

import yaml

_DEFAULTS = yaml.safe_load(
    (files("eval_aware_bench") / "run_configs" / "default.yaml").read_text(encoding="utf-8")
)


def default_run_config() -> dict[str, Any]:
    """Return an independent copy of the packaged defaults."""
    return deepcopy(_DEFAULTS)
