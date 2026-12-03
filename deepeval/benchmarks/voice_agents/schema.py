from pydantic import BaseModel


class LineChoice(BaseModel):
    choice: str
