"""レイヤード設定ローダー: base.yaml ← pairs/{symbol}.yaml ← styles/{style}.yaml"""

import copy
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).parent.parent / "config"


def deep_merge(base: dict, override: dict) -> dict:
    """ディープマージ。overrideの値がbaseを上書き。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_base_config() -> dict:
    return load_yaml(CONFIG_DIR / "base.yaml")


def load_pair_config(symbol: str, style: str | None = None) -> dict:
    """ペア別+スタイル別の実効設定をロード。

    Args:
        symbol: 通貨ペア名 (例: "EURUSD")
        style: トレードスタイル (例: "daytrading", "swing")。Noneならbase+pairのみ。
    """
    base = load_base_config()
    pair_path = CONFIG_DIR / "pairs" / f"{symbol.lower()}.yaml"

    if pair_path.exists():
        pair = load_yaml(pair_path)
        merged = deep_merge(base, pair)
    else:
        merged = base
        merged["symbol"] = symbol

    if style:
        style_path = CONFIG_DIR / "styles" / f"{style}.yaml"
        if style_path.exists():
            style_cfg = load_yaml(style_path)
            merged = deep_merge(merged, style_cfg)

    return merged


def load_portfolio_config() -> dict:
    return load_yaml(CONFIG_DIR / "portfolio.yaml")


def get_configured_pairs() -> list[str]:
    """config/pairs/ ディレクトリから設定済みペア一覧を取得。"""
    pairs_dir = CONFIG_DIR / "pairs"
    return sorted(
        p.stem.upper()
        for p in pairs_dir.glob("*.yaml")
    )


def get_data_dir(symbol: str | None = None) -> Path:
    """データディレクトリのパスを返す。"""
    base = Path(__file__).parent.parent / "data"
    if symbol:
        return base / "raw" / symbol.lower()
    return base
