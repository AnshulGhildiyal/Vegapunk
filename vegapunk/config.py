from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

REQUIRED_SECTIONS = (
    "project",
    "paths",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
)
REQUIRED_PATHS = (
    "data_raw",
    "data_processed",
    "data_trades",
    "data_universes",
    "models_incumbent",
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration at {config_path} must be a YAML mapping")

    missing_sections = [key for key in REQUIRED_SECTIONS if key not in config]
    if missing_sections:
        raise ValueError(
            f"Configuration at {config_path} is missing sections: "
            f"{', '.join(missing_sections)}"
        )
    invalid_sections = [
        key for key in REQUIRED_SECTIONS if not isinstance(config[key], dict)
    ]
    if invalid_sections:
        raise ValueError(
            f"Configuration sections must be mappings: "
            f"{', '.join(invalid_sections)}"
        )

    if not isinstance(config["project"].get("paper_trading_capital"), (int, float)):
        raise ValueError("project.paper_trading_capital must be numeric")
    if config["project"]["paper_trading_capital"] <= 0:
        raise ValueError("project.paper_trading_capital must be positive")

    paths = config["paths"]
    missing_paths = [
        key for key in REQUIRED_PATHS
        if not isinstance(paths.get(key), str) or not paths[key].strip()
    ]
    if missing_paths:
        raise ValueError(
            f"Configuration paths are missing or invalid: {', '.join(missing_paths)}"
        )

    exposure_limit = config["s6"].get("max_total_exposure_pct")
    if not isinstance(exposure_limit, (int, float)) or not 0 < exposure_limit <= 1:
        raise ValueError("s6.max_total_exposure_pct must be in the range (0, 1]")

    return config
