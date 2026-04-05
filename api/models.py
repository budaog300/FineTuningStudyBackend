from pydantic import BaseModel


class Query(BaseModel):
    query: str


class SelectModel(BaseModel):
    modelPath: str