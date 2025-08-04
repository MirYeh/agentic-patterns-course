import json

from .tool import tool

@tool
def get_weather(location: str, metric: str = "Celsius") -> dict:
    """
    Returns the current weather in a given location.

    Args:
        location (str): The city and state, e.g. Madrid, Barcelona
        metric (str, optional): The metric to use for temperature. Defaults to "Celsius".

    Returns:
        dict: A dictionary containing the location, degrees and metric.
    """
    # For demo purposes, not calling an API
    return json.dumps({
        "location": location,
        "degrees": 30,
        "metric": metric
    })
