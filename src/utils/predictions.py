"""Require pre-study hypotheses before starting the corresponding formal runs."""
from __future__ import annotations

import re
from pathlib import Path


def require_filled_predictions(path: str | Path, sections: tuple[str, ...]) -> None:
    text = Path(path).read_text(encoding="utf-8")
    headings = list(re.finditer(r"^## (.+)$", text, flags=re.MULTILINE))
    for requested in sections:
        section = next(
            (i for i, match in enumerate(headings) if match.group(1).startswith(requested)),
            None,
        )
        if section is None:
            raise ValueError(f"Missing pre-study prediction section: {requested}")
        start = headings[section].end()
        end = headings[section + 1].start() if section + 1 < len(headings) else len(text)
        body = text[start:end]
        required_fields = (
            ("Date", "Member", "Prediction", "Reason", "Selection criterion")
            if requested == "VAE settings"
            else ("Date", "Member", "Prediction and reason")
        )
        for field in required_fields:
            match = re.search(
                rf"^\s*-\s*{re.escape(field)}:\s*(.*?)\s*$",
                body, flags=re.MULTILINE | re.IGNORECASE,
            )
            if match is None or not match.group(1) or "PENDING" in match.group(1).upper():
                raise ValueError(
                    f"Fill '{field}' in the '{requested}' section of {path} before training."
                )
