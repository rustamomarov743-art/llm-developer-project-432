from typing import Any


def valid_card_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "title": "Походный чайник",
        "description": "Чайник объёмом 1 литр",
        "characteristics": {"Объём": "1 л"},
        "seo": {
            "title": "Купить походный чайник",
            "description": "Чайник для похода",
            "keywords": ["чайник", "поход"],
        },
        "missing_fields": [],
        "confidence": 0.9,
        "sources": [
            {
                "document": "kettle_manual.pdf",
                "page": 2,
                "quote": "Объём: 1 л",
            }
        ],
    }
    payload.update(overrides)
    return payload
