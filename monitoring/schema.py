from typing import Optional
from pydantic import BaseModel


class InputInfo(BaseModel):
    width: int
    height: int
    file_size_kb: int


class Timing(BaseModel):
    detection: int
    ocr: int
    total: int


class Detection(BaseModel):
    cls: str
    confidence: float
    box: list[float]
    ocr_ms: Optional[int] = None
    text_length: Optional[int] = None
    empty: Optional[bool] = None


class RequestLog(BaseModel):
    request_id: str
    timestamp: str
    endpoint: str
    status: str
    error: Optional[str] = None
    model_version: str
    ocr_engine: str
    input: Optional[InputInfo] = None
    timing_ms: Optional[Timing] = None
    num_detections: int = 0
    detections: list[Detection] = []