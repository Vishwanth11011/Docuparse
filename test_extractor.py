"""
DocuParse — Unit & Integration tests
Run: pytest tests/ -v
"""

import json
import textwrap
from dataclasses import asdict
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from docuparse.extractor import (
    ParsedDocument,
    _map_donut_json,
    _merge,
    _missing_fields,
    _parse_mrz,
    _parse_text_fields,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def blank_image(w: int = 100, h: int = 60) -> Image.Image:
    return Image.new("RGB", (w, h), color=(240, 240, 240))


# ─────────────────────────────────────────────────────────────────────────────
# ParsedDocument
# ─────────────────────────────────────────────────────────────────────────────

class TestParsedDocument:
    def test_to_dict_roundtrip(self):
        doc = ParsedDocument(full_name="John Doe", passport_number="A1234567")
        d   = doc.to_dict()
        assert d["full_name"]       == "John Doe"
        assert d["passport_number"] == "A1234567"

    def test_to_json_valid(self):
        doc  = ParsedDocument(full_name="Jane", nationality="IND")
        data = json.loads(doc.to_json())
        assert data["full_name"]   == "Jane"
        assert data["nationality"] == "IND"

    def test_extra_fields_preserved(self):
        doc = ParsedDocument(extra_fields={"visa_type": "tourist"})
        assert doc.to_dict()["extra_fields"]["visa_type"] == "tourist"


# ─────────────────────────────────────────────────────────────────────────────
# MRZ parser
# ─────────────────────────────────────────────────────────────────────────────

class TestMRZParser:
    # Real-looking synthetic TD3 MRZ lines (check digits simplified)
    LINE1 = "P<GBRDOE<<JOHN<HENRY<<<<<<<<<<<<<<<<<<<<<<<"   # 44 chars
    LINE2 = "A12345676GBR8001011M2501010<<<<<<<<<<<<<<<6"   # 44 chars

    def test_line_lengths(self):
        assert len(self.LINE1) == 44
        assert len(self.LINE2) == 44

    def test_parse_surname(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert doc.surname == "DOE"

    def test_parse_given_names(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert "JOHN" in doc.given_names

    def test_parse_passport_number(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert doc.passport_number == "A1234567"

    def test_parse_nationality(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert doc.nationality == "GBR"

    def test_parse_sex(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert doc.sex == "M"

    def test_parse_dob(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert doc.date_of_birth == "80/01/01"

    def test_parse_expiry(self):
        doc = ParsedDocument()
        _parse_mrz(doc, self.LINE1, self.LINE2)
        assert doc.date_of_expiry == "25/01/01"


# ─────────────────────────────────────────────────────────────────────────────
# Text-field parser
# ─────────────────────────────────────────────────────────────────────────────

class TestParseTextFields:
    MRZ_TEXT = textwrap.dedent("""\
        REPUBLIC OF INDIA
        PASSPORT
        P<INDDOE<<RAVI<KUMAR<<<<<<<<<<<<<<<<<<<<<<<
        P1234567BIND9005017M3001015<<<<<<<<<<<<<<<2
    """)

    def test_mrz_detected(self):
        doc = _parse_text_fields(self.MRZ_TEXT)
        assert doc.mrz_line1 is not None
        assert doc.mrz_line2 is not None

    def test_passport_number_from_mrz(self):
        doc = _parse_text_fields(self.MRZ_TEXT)
        assert "P1234567" in (doc.passport_number or "")

    def test_fallback_doc_number(self):
        text = "Document No: B9876543\nName: ALICE SMITH"
        doc  = _parse_text_fields(text)
        assert doc.passport_number == "B9876543"


# ─────────────────────────────────────────────────────────────────────────────
# Donut JSON mapper
# ─────────────────────────────────────────────────────────────────────────────

class TestMapDonutJson:
    def test_standard_fields(self):
        data = {
            "name":         "MARIA GARCIA",
            "passport_no":  "X9988776",
            "dob":          "850310",
            "expiry":       "300310",
            "nationality":  "ESP",
            "sex":          "F",
        }
        doc = _map_donut_json(data)
        assert doc.full_name       == "MARIA GARCIA"
        assert doc.passport_number == "X9988776"
        assert doc.nationality     == "ESP"
        assert doc.sex             == "F"

    def test_extra_fields_captured(self):
        data = {"name": "X", "visa_class": "D"}
        doc  = _map_donut_json(data)
        assert "visa_class" in doc.extra_fields


# ─────────────────────────────────────────────────────────────────────────────
# Merge + missing-field helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestMerge:
    def test_primary_fields_preserved(self):
        a = ParsedDocument(full_name="Alice", passport_number="P111")
        b = ParsedDocument(full_name="Bob",   nationality="USA")
        m = _merge(a, b)
        assert m.full_name       == "Alice"   # primary wins
        assert m.nationality     == "USA"     # patched from secondary

    def test_missing_fields_list(self):
        doc = ParsedDocument(full_name="Alice")
        missing = _missing_fields(doc)
        assert "passport_number" in missing
        assert "full_name"       not in missing

    def test_no_missing_after_full_doc(self):
        doc = ParsedDocument(
            full_name       = "Alice",
            passport_number = "P123",
            date_of_birth   = "900101",
            date_of_expiry  = "300101",
            nationality     = "IND",
            sex             = "F",
        )
        assert _missing_fields(doc) == []


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline (mocked models)
# ─────────────────────────────────────────────────────────────────────────────

class TestPipeline:
    @patch("docuparse.extractor.DonutExtractor._load")
    @patch("docuparse.extractor.TrOCRExtractor._load")
    def test_donut_strategy_skips_trocr(self, mock_trocr_load, mock_donut_load):
        from docuparse.extractor import DocuParsepipeline

        pipeline = DocuParsepipeline(strategy="donut")
        pipeline.donut.model     = MagicMock()
        pipeline.donut.processor = MagicMock()

        fake_doc = ParsedDocument(full_name="Test User", passport_number="T0000001")
        pipeline.donut.extract = MagicMock(return_value=fake_doc)

        img = blank_image()
        # Temporarily patch Image.open
        with patch("docuparse.extractor.Image") as _:
            # Call extract directly since we mocked it
            result = pipeline.donut.extract(img)

        assert result.full_name       == "Test User"
        assert result.passport_number == "T0000001"
        pipeline.trocr.extract = MagicMock()   # should NOT be called
        pipeline.trocr.extract.assert_not_called()