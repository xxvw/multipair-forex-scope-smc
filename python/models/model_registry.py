"""モデルレジストリ。ペア x スタイル別のモデルロード/キャッシュ管理。"""

import logging
from pathlib import Path
from typing import Any

from python.models.entry_model import BinaryEntryModel, EntryModel
from python.models.meta_model import TradeQualityModel
from python.models.regime_classifier import RegimeClassifier
from python.models.sl_model import SLModel

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent.parent / "data" / "models"


class ModelRegistry:
    def __init__(self, models_dir: Path | None = None):
        self.models_dir = models_dir or MODELS_DIR
        self._cache: dict[str, Any] = {}

    def _get_or_load(self, key: str, loader) -> Any:
        if key not in self._cache:
            self._cache[key] = loader()
        return self._cache[key]

    def get_regime_classifier(self, symbol: str) -> RegimeClassifier:
        key = f"{symbol}/regime"
        def loader():
            path = self.models_dir / symbol.lower() / "regime_latest.joblib"
            clf = RegimeClassifier()
            if path.exists():
                clf.load(path)
                logger.info(f"Loaded regime classifier for {symbol}")
            else:
                logger.warning(f"No regime classifier for {symbol}, using default")
            return clf
        return self._get_or_load(key, loader)

    def get_entry_model(self, symbol: str, style: str) -> EntryModel | BinaryEntryModel:
        key = f"{symbol}/entry_{style}"
        def loader():
            path = self.models_dir / symbol.lower() / f"entry_{style}_latest.joblib"
            if path.exists():
                import joblib
                data = joblib.load(path)
                if data.get("model_type") == "binary_pair":
                    model = BinaryEntryModel(style)
                    model.load(path)
                    logger.info(f"Loaded binary entry model for {symbol}/{style}")
                else:
                    model = EntryModel(style)
                    model.load(path)
                    logger.info(f"Loaded entry model for {symbol}/{style}")
            else:
                model = EntryModel(style)
                logger.warning(f"No entry model for {symbol}/{style}")
            return model
        return self._get_or_load(key, loader)

    def get_sl_model(self, symbol: str) -> SLModel:
        key = f"{symbol}/sl"
        def loader():
            path = self.models_dir / symbol.lower() / "sl_latest.joblib"
            model = SLModel()
            if path.exists():
                model.load(path)
                logger.info(f"Loaded SL model for {symbol}")
            else:
                logger.warning(f"No SL model for {symbol}")
            return model
        return self._get_or_load(key, loader)

    def get_meta_model(self) -> TradeQualityModel:
        """グローバルメタモデルをロード。"""
        key = "meta_model"
        def loader():
            path = self.models_dir / "meta_model_latest.joblib"
            model = TradeQualityModel()
            if path.exists():
                model.load(path)
                logger.info("Loaded meta model")
            else:
                logger.warning("No meta model found, filter disabled")
            return model
        return self._get_or_load(key, loader)

    def clear_cache(self):
        self._cache.clear()

    def list_available(self, symbol: str) -> list[str]:
        """指定ペアの利用可能なモデル一覧。"""
        model_dir = self.models_dir / symbol.lower()
        if not model_dir.exists():
            return []
        return [f.stem for f in model_dir.glob("*.joblib")]
