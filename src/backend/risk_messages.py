def assign_risk_band(probability: float) -> str:
    if probability < 0.05:
        return "low"
    if probability < 0.10:
        return "watchlist"
    if probability < 0.20:
        return "elevated"
    return "high"


def build_non_diagnostic_message(screening_flag: bool, risk_band: str) -> str:
    if screening_flag:
        return (
            "The response pattern is flagged for human review. "
            "This is not a diagnosis and should not be used as an automatic decision."
        )
    if risk_band in {"elevated", "high"}:
        return (
            "The calibrated risk band is elevated, but the raw screening threshold was not crossed. "
            "Use this only as supportive information for careful review."
        )
    return (
        "The response pattern is not flagged by the current screening threshold. "
        "This does not guarantee absence of concern."
    )
