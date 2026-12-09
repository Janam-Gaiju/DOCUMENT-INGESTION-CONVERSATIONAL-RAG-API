from typing import Literal

from pydantic import BaseModel

ServiceState = Literal["up", "down"]


class LivenessResponse(BaseModel):
    status: Literal["healthy"] = "healthy"


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    postgres: ServiceState
    redis: ServiceState
    qdrant: ServiceState
