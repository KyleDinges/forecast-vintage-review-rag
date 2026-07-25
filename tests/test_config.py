from pathlib import Path
from unittest.mock import patch

from forecast_vintage_review.config import ROOT, Settings


def test_settings_load_process_environment(monkeypatch):
    monkeypatch.setenv("DENSE_MODEL_CACHE", "custom-cache")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    with patch("forecast_vintage_review.config.load_dotenv") as load_dotenv:
        settings = Settings.from_environment()

    load_dotenv.assert_called_once_with(ROOT / ".env", override=False)
    assert settings.dense_model_cache == Path("custom-cache")
    assert settings.log_level == "DEBUG"
