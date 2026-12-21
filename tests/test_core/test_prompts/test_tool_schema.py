from pydantic import BaseModel, Field

from deepeval.prompt.api import Tool, ToolMode


def test_tool_input_schema_preserves_field_descriptions():
    class Location(BaseModel):
        city: str = Field(description="City name")

    class ForecastInput(BaseModel):
        location: Location = Field(description="Forecast location")
        days: list[int] = Field(description="Days from today")

    tool = Tool(
        name="forecast",
        description="Get a weather forecast",
        mode=ToolMode.STRICT,
        structured_schema=ForecastInput,
    )

    properties = tool.input_schema["properties"]
    location = properties["location"]
    assert location["description"] == "Forecast location"
    assert location["properties"]["city"]["description"] == "City name"
    assert properties["days"]["description"] == "Days from today"
