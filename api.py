"""
DocuParse REST API  (FastAPI)
Run:  uvicorn docuparse.api:app --reload
"""

import io
import logging
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image

from .extractor import DocuParsepipeline, ParsedDocument

logger = logging.getLogger(__name__)

app = FastAPI(
    title="DocuParse API",
    description="Structured field extraction from passport & ID card images.",
    version="1.0.0",
)

# Singleton pipeline (loaded on first request)
_pipeline: Optional[DocuParsepipeline] = None


def get_pipeline(strategy: str = "ensemble") -> DocuParsepipeline:
    global _pipeline
    if _pipeline is None or _pipeline.strategy != strategy:
        _pipeline = DocuParsepipeline(strategy=strategy)
    return _pipeline


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=dict)
async def extract(
    file: UploadFile = File(..., description="Passport or ID card image (JPG/PNG)."),
    strategy: str    = Query("ensemble", enum=["donut", "trocr", "ensemble"]),
):
    """
    Upload a document image and receive extracted structured fields.
    """
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail=f"Unsupported media type: {file.content_type}")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open image: {e}")

    pipeline = get_pipeline(strategy)

    # Use an in-memory temp path trick: save to BytesIO, pass PIL directly
    # (pipeline.run accepts PIL too — see extractor accepts_pil branch)
    try:
        doc: ParsedDocument = _run_on_pil(pipeline, image)
    except Exception as e:
        logger.exception("Extraction failed")
        raise HTTPException(status_code=500, detail=str(e))

    return JSONResponse(content=doc.to_dict())


def _run_on_pil(pipeline: DocuParsepipeline, image: Image.Image) -> ParsedDocument:
    """Direct PIL entry-point (avoids temp file I/O)."""
    strategy = pipeline.strategy
    if strategy == "donut":
        return pipeline.donut.extract(image)
    if strategy == "trocr":
        return pipeline.trocr.extract(image)

    # ensemble
    from .extractor import _missing_fields, _merge
    donut_doc = pipeline.donut.extract(image)
    if not _missing_fields(donut_doc):
        donut_doc.confidence = 1.0
        return donut_doc
    trocr_doc = pipeline.trocr.extract(image)
    merged = _merge(donut_doc, trocr_doc)
    merged.confidence  = 1.0 - len(_missing_fields(merged)) / 6
    merged.method_used = "ensemble"
    return merged