"""
DocuParse: Structured Field Extraction from ID Documents
Combines Donut (OCR-free) + TrOCR (transformer OCR) in a unified pipeline.
"""

import re
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────

@dataclass
class ParsedDocument:
    full_name:        Optional[str] = None
    surname:          Optional[str] = None
    given_names:      Optional[str] = None
    passport_number:  Optional[str] = None
    nationality:      Optional[str] = None
    date_of_birth:    Optional[str] = None
    date_of_expiry:   Optional[str] = None
    place_of_birth:   Optional[str] = None
    sex:              Optional[str] = None
    mrz_line1:        Optional[str] = None
    mrz_line2:        Optional[str] = None
    raw_text:         str            = ""
    confidence:       float          = 0.0
    method_used:      str            = ""
    extra_fields:     dict           = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


# ──────────────────────────────────────────────
# Donut extractor  (OCR-free, end-to-end)
# ──────────────────────────────────────────────

class DonutExtractor:
    """
    Uses ClovaAI/donut-base-finetuned-cord-v2 as the base model.
    For production, fine-tune on your own labelled passport dataset.
    """

    MODEL_ID = "naver-clova-ix/donut-base-finetuned-cord-v2"

    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None):
        self.model_id = model_id or self.MODEL_ID
        self.device   = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model     = None

    # ── lazy-load so the CLI stays fast when only TrOCR is needed ──
    def _load(self):
        if self.model is not None:
            return
        logger.info("Loading Donut model: %s …", self.model_id)
        from transformers import DonutProcessor, VisionEncoderDecoderModel
        self.processor = DonutProcessor.from_pretrained(self.model_id)
        self.model     = VisionEncoderDecoderModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        logger.info("Donut model loaded on %s.", self.device)

    # ── passport-style task prompt ──
    TASK_PROMPT = "<s_cord-v2>"   # swap for your fine-tuned task token

    def extract(self, image: Image.Image) -> ParsedDocument:
        self._load()
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.to(self.device)

        decoder_input_ids = self.processor.tokenizer(
            self.TASK_PROMPT,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=self.model.decoder.config.max_position_embeddings,
                early_stopping=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

        sequence = self.processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(self.processor.tokenizer.eos_token, "").replace(
            self.processor.tokenizer.pad_token, ""
        )
        sequence = re.sub(r"<.*?>", "", sequence).strip()

        parsed = self.processor.token2json(sequence) if hasattr(self.processor, "token2json") else {}
        doc = _map_donut_json(parsed, raw_text=sequence)
        doc.method_used = "donut"
        return doc


def _map_donut_json(data: dict, raw_text: str = "") -> ParsedDocument:
    """Map Donut's JSON output to ParsedDocument (adjust keys for your fine-tune)."""
    doc = ParsedDocument(raw_text=raw_text)
    # Common CORD-style keys; replace with your fine-tuned field names
    doc.full_name       = data.get("name") or data.get("full_name")
    doc.passport_number = data.get("passport_no") or data.get("doc_number")
    doc.date_of_birth   = data.get("dob") or data.get("birth_date")
    doc.date_of_expiry  = data.get("expiry") or data.get("expiry_date")
    doc.nationality     = data.get("nationality")
    doc.sex             = data.get("sex") or data.get("gender")
    doc.extra_fields    = {k: v for k, v in data.items() if k not in {
        "name","full_name","passport_no","doc_number","dob","birth_date",
        "expiry","expiry_date","nationality","sex","gender"
    }}
    return doc


# ──────────────────────────────────────────────
# TrOCR extractor  (region-crop + regex)
# ──────────────────────────────────────────────

class TrOCRExtractor:
    """
    Uses microsoft/trocr-large-printed for robust printed-text OCR,
    then parses the raw text with passport / MRZ regexes.
    """

    MODEL_ID = "microsoft/trocr-large-printed"

    # ICAO MRZ patterns  (TD3 = passport, 2 × 44 chars)
    _MRZ_LINE = re.compile(r"[A-Z0-9<]{44}")
    # Typical passport number  P<, followed by 3-letter issuer, then surname<<given
    _DOC_NO   = re.compile(r"\b([A-Z]{1,2}[0-9]{7,9})\b")
    _DATE     = re.compile(r"\b(\d{6})\b")    # YYMMDD in MRZ
    _NAME_SPLIT = re.compile(r"([A-Z]+)<<([A-Z<]+)")

    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None):
        self.model_id  = model_id or self.MODEL_ID
        self.device    = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model     = None

    def _load(self):
        if self.model is not None:
            return
        logger.info("Loading TrOCR model: %s …", self.model_id)
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.processor = TrOCRProcessor.from_pretrained(self.model_id)
        self.model     = VisionEncoderDecoderModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        logger.info("TrOCR model loaded on %s.", self.device)

    def _ocr_image(self, image: Image.Image) -> str:
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            ids = self.model.generate(pixel_values, max_new_tokens=256)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]

    def extract(self, image: Image.Image) -> ParsedDocument:
        self._load()
        # Run OCR on full image
        raw_text = self._ocr_image(image)
        logger.debug("TrOCR raw text:\n%s", raw_text)

        doc = _parse_text_fields(raw_text)
        doc.raw_text    = raw_text
        doc.method_used = "trocr"
        return doc


def _parse_text_fields(text: str) -> ParsedDocument:
    """Regex-based field extraction from raw OCR text."""
    doc  = ParsedDocument()
    lines = [l.strip() for l in text.upper().splitlines() if l.strip()]

    # ── MRZ detection ──
    mrz_lines = [l for l in lines if re.fullmatch(r"[A-Z0-9<]{44}", l)]
    if len(mrz_lines) >= 2:
        doc.mrz_line1 = mrz_lines[0]
        doc.mrz_line2 = mrz_lines[1]
        _parse_mrz(doc, mrz_lines[0], mrz_lines[1])
        return doc

    # ── Fallback: loose regex ──
    full_text = " ".join(lines)

    m = TrOCRExtractor._DOC_NO.search(full_text)
    if m:
        doc.passport_number = m.group(1)

    nm = TrOCRExtractor._NAME_SPLIT.search(full_text)
    if nm:
        doc.surname     = nm.group(1)
        doc.given_names = nm.group(2).replace("<", " ").strip()
        doc.full_name   = f"{doc.given_names} {doc.surname}".strip()

    return doc


def _parse_mrz(doc: ParsedDocument, line1: str, line2: str):
    """ICAO TD3 MRZ parser."""
    # Line 1: P<CCCsurname<<given<names
    if len(line1) == 44 and line1[0] in "PAV":
        nationality = line1[2:5].replace("<", "")
        name_field  = line1[5:]
        parts       = name_field.split("<<", 1)
        doc.surname      = parts[0].replace("<", " ").strip()
        doc.given_names  = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
        doc.full_name    = f"{doc.given_names} {doc.surname}".strip()
        doc.nationality  = nationality

    # Line 2: doc_no(9) + check + nationality(3) + dob(6) + check + sex + expiry(6) + check …
    if len(line2) == 44:
        doc.passport_number = line2[0:9].replace("<", "")
        dob_raw             = line2[13:19]
        doc.date_of_birth   = f"{dob_raw[0:2]}/{dob_raw[2:4]}/{dob_raw[4:6]}"
        doc.sex             = line2[20]
        exp_raw             = line2[21:27]
        doc.date_of_expiry  = f"{exp_raw[0:2]}/{exp_raw[2:4]}/{exp_raw[4:6]}"


# ──────────────────────────────────────────────
# Unified pipeline
# ──────────────────────────────────────────────

class DocuParsepipeline:
    """
    Strategy:
      1. Try Donut (end-to-end, most structured).
      2. If key fields are missing, fall back to TrOCR + regex.
      3. Merge results (Donut wins where it has data).
    """

    def __init__(
        self,
        donut_model:  Optional[str] = None,
        trocr_model:  Optional[str] = None,
        device:       Optional[str] = None,
        strategy:     str           = "ensemble",   # "donut" | "trocr" | "ensemble"
    ):
        self.strategy = strategy
        self.donut    = DonutExtractor(model_id=donut_model, device=device)
        self.trocr    = TrOCRExtractor(model_id=trocr_model, device=device)

    def run(self, image_path: str | Path) -> ParsedDocument:
        image = Image.open(image_path).convert("RGB")
        logger.info("Processing: %s  [strategy=%s]", image_path, self.strategy)

        if self.strategy == "donut":
            return self.donut.extract(image)

        if self.strategy == "trocr":
            return self.trocr.extract(image)

        # ensemble: Donut first, then patch missing via TrOCR
        donut_doc = self.donut.extract(image)
        missing   = _missing_fields(donut_doc)
        if not missing:
            donut_doc.confidence = 1.0
            return donut_doc

        logger.info("Donut missing fields %s — running TrOCR patch …", missing)
        trocr_doc = self.trocr.extract(image)
        merged    = _merge(donut_doc, trocr_doc)
        merged.confidence  = 1.0 - len(_missing_fields(merged)) / 6
        merged.method_used = "ensemble"
        return merged


def _missing_fields(doc: ParsedDocument) -> list[str]:
    important = ["full_name", "passport_number", "date_of_birth", "date_of_expiry", "nationality", "sex"]
    return [f for f in important if not getattr(doc, f)]


def _merge(primary: ParsedDocument, secondary: ParsedDocument) -> ParsedDocument:
    """Fill None fields in primary from secondary."""
    for f in primary.__dataclass_fields__:
        if getattr(primary, f) is None and getattr(secondary, f) is not None:
            setattr(primary, f, getattr(secondary, f))
    return primary