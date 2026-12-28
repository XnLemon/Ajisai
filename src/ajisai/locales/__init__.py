"""Fixed, user-facing text. Trace payloads and model prompts stay language independent."""

import json
from functools import cache
from importlib.resources import files
from typing import Literal, get_args

Locale = Literal["zh-CN", "en-US"]
DEFAULT_LOCALE: Locale = "zh-CN"


@cache
def _catalog(locale: Locale) -> dict[str, str]:
    if locale not in get_args(Locale):
        raise ValueError(f"Unsupported locale: {locale}")
    return json.loads(files(__package__).joinpath(f"{locale}.json").read_text(encoding="utf-8"))


def translate(key: str, *, locale: Locale = DEFAULT_LOCALE, **values: object) -> str:
    return _catalog(locale)[key].format_map(values)


def tool_label(name: str, locale: Locale = DEFAULT_LOCALE) -> str:
    """Unregistered third-party tools keep their original name."""
    return _catalog(locale).get(f"tool.{name}", name)
