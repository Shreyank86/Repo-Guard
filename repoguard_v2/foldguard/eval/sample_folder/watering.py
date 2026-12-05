"""Watering schedule helper for the garden's drip irrigation."""

BASE_MINUTES = 20


def watering_minutes(temperature_c, rained_today=False):
    """Minutes of drip irrigation per bed for one day."""
    if rained_today:
        return 0
    if temperature_c >= 30:
        return BASE_MINUTES + 15
    return BASE_MINUTES
