import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from inference.detector import LayoutDetector
from inference.visualize import draw_detections

from rapidocr import RapidOCR

from ocr.pipeline import add_content


import uuid
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

from monitoring.logger import write_log
from monitoring.schema import Detection, InputInfo, RequestLog, Timing




ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = Path(os.getenv("WEIGHTS_PATH", ROOT / "models" / "model_v_1" / "best.pt"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
DEVICE = os.getenv("DEVICE", "cpu")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB



MODEL_VERSION = WEIGHTS_PATH.parent.name  # e.g. "model_v_1"


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


OCR_ENGINE = f"rapidocr {_pkg_version('rapidocr')}"


class DetectionOut(BaseModel):
    label: str
    confidence: float
    box_xyxy: list[float]  # pixels: x1, y1, x2, y2


class PredictResponse(BaseModel):
    image_width: int
    image_height: int
    detections: list[DetectionOut]


class DetectionWithContent(DetectionOut):
    content: dict | None = None  # table grid, text, or None for other labels



class AnalyzeResponse(BaseModel):
    image_width: int
    image_height: int
    detections: list[DetectionWithContent]
    timings_ms: dict[str, float]  # detection, ocr, total


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: the model is loaded here, not per request.
    app.state.detector = LayoutDetector(WEIGHTS_PATH, conf=CONF_THRESHOLD, device=DEVICE)
    app.state.ocr_engine = RapidOCR()
    yield

app = FastAPI(title="Document Layout API", version="0.2.0", lifespan=lifespan)




def _load_image(file: UploadFile) -> tuple[bytes, Image.Image]:
    """Read and validate an upload. Returns the raw bytes and the decoded RGB image."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB).")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read the file as an image.")
    return data, image


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: Request, file: UploadFile = File(...)):
    _, image = _load_image(file)
    detections = request.app.state.detector.predict(image)
    return PredictResponse(
        image_width=image.width,
        image_height=image.height,
        detections=[
            DetectionOut(label=d.label, confidence=d.confidence, box_xyxy=list(d.box_xyxy))
            for d in detections
        ],
    )


@app.post(
    "/predict/image",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def predict_image(request: Request, file: UploadFile = File(...)):
    data, image = _load_image(file)
    detections = request.app.state.detector.predict(image)

    annotated = draw_detections(io.BytesIO(data), detections)
    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG")
    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers={"X-Detections": str(len(detections))},
    )



@app.post("/predict/content", response_model=AnalyzeResponse)
def predict_content(request: Request, file: UploadFile = File(...)):
    data, image = _load_image(file)

    t0 = time.perf_counter()
    detections = [
        {"label": d.label, "confidence": d.confidence, "box_xyxy": list(d.box_xyxy)}
        for d in request.app.state.detector.predict(image)
    ]
    t1 = time.perf_counter()
    enriched = add_content(image, detections, request.app.state.ocr_engine)
    t2 = time.perf_counter()

    timings = {
        "detection": round((t1 - t0) * 1000),
        "ocr": round((t2 - t1) * 1000),
        "total": round((t2 - t0) * 1000),
    }

    try:
        write_log(RequestLog(
            request_id=uuid.uuid4().hex[:8],
            timestamp=datetime.now().isoformat(timespec="seconds"),
            endpoint="/predict/content",
            status="ok",
            model_version=MODEL_VERSION,
            ocr_engine=OCR_ENGINE,
            input=InputInfo(
                width=image.width,
                height=image.height,
                file_size_kb=round(len(data) / 1024),
            ),
            timing_ms=Timing(**timings),
            num_detections=len(detections),
            detections=[
                Detection(cls=d["label"], confidence=d["confidence"], box=d["box_xyxy"])
                for d in detections
            ],
        ))
    except Exception as e:
        print(f"[monitoring] could not build log record: {e}")

    return AnalyzeResponse(
        image_width=image.width,
        image_height=image.height,
        detections=enriched,
        timings_ms=timings,
    )