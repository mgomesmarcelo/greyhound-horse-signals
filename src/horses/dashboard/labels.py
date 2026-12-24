"""Rótulos das regras e dos tipos de entrada mostrados na tela."""


# Regras disponiveis para cavalos
HORSE_RULE_LABELS: dict[str, str] = {
    "terceiro_queda50": "Regra 1 – 3º com queda ≥ 50% vs 2º",
    "lider_volume_total": "Regra 2 – Líder com volume dominante",
    "forecast_odds": "Forecast Odds (Timeform)",
}
HORSE_RULE_LABELS_INV = {v: k for k, v in HORSE_RULE_LABELS.items()}

# Tipo de entrada (Back/Lay)
ENTRY_TYPE_LABELS: dict[str, str] = {
    "back": "Back",
    "lay": "Lay",
}
ENTRY_TYPE_LABELS_INV = {v: k for k, v in ENTRY_TYPE_LABELS.items()}
