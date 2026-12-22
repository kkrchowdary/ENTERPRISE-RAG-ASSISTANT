from typing import Any

import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

mcp = FastMCP("Weather")


@mcp.tool()
async def get_weather(city: str) -> dict[str, Any]:
    """Get current temperature and wind for a city."""
    city = city.strip()

    if not city or len(city) > 100:
        raise ToolError("City must contain 1 to 100 characters")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1},
            )
            response.raise_for_status()
            locations = response.json().get("results", [])

            if not locations:
                raise ToolError(f"No location found for {city}")

            location = locations[0]

            response = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "current": "temperature_2m,wind_speed_10m",
                    "timezone": "auto",
                },
            )
            response.raise_for_status()
            forecast = response.json()
    except httpx.HTTPError as exc:
        raise ToolError("Weather service request failed") from exc

    return {
        "location": location["name"],
        "country": location.get("country"),
        "timezone": forecast["timezone"],
        "current": forecast["current"],
        "units": forecast["current_units"],
    }


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8001,
        path="/mcp",
    )