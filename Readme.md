# DocuParse 🪪
> Structured field extraction from passport & ID card images  
> Powered by **Donut** (ClovaAI) + **TrOCR** (Microsoft)

---

## Features
| Feature | Detail |
|---|---|
| **OCR-free extraction** | Donut end-to-end model — no explicit OCR step |
| **Transformer OCR fallback** | TrOCR large-printed for robust text recognition |
| **MRZ parsing** | ICAO TD3 compliant (passport 2-line MRZ) |
| **Ensemble strategy** | Donut fills structured fields; TrOCR patches gaps |
| **REST API** | FastAPI `/extract` endpoint, JSON response |
| **Fine-tune ready** | Custom training script for your labelled dataset |

---

## Quickstart

```bash
pip install -r requirements.txt

# CLI — single image
python -m docuparse.cli --image passport.jpg --pretty

# REST API
uvicorn docuparse.api:app --reload
# POST http://localhost:8000/extract  (multipart/form-data, field: file)
```

---

## Extracted Fields

```json
{
  "full_name":       "JOHN HENRY DOE",
  "surname":         "DOE",
  "given_names":     "JOHN HENRY",
  "passport_number": "A1234567",
  "nationality":     "GBR",
  "date_of_birth":   "80/01/01",
  "date_of_expiry":  "25/01/01",
  "sex":             "M",
  "mrz_line1":       "P<GBRDOE<<JOHN...",
  "mrz_line2":       "A12345676GBR...",
  "confidence":      0.95,
  "method_used":     "ensemble"
}
```

---

## Fine-tuning on Your Data

Prepare a JSONL file:
```json
{"image": "data/img001.jpg", "ground_truth": {"name": "JOHN DOE", "passport_no": "A1234567"}}
```

Then run:
```bash
python -m docuparse.finetune \
  --train data/train.jsonl \
  --val   data/val.jsonl   \
  --epochs 10              \
  --output-dir ./my-model
```

Use `--donut-model ./my-model` with the CLI or API to load your fine-tuned weights.

---

## Strategies

| Strategy | When to use |
|---|---|
| `ensemble` *(default)* | Best accuracy — Donut first, TrOCR patches |
| `donut` | Fast inference, fine-tuned model available |
| `trocr` | Lightweight, no Donut weights needed |

---

## Tests

```bash
pytest tests/ -v
```

---

## Architecture

```
Image
 │
 ├─► DonutExtractor ──► Structured JSON ──────────────────────────┐
 │     (end-to-end VLM)                                           │
 │                                                                 ▼
 └─► TrOCRExtractor ──► Raw Text ──► MRZ / Regex Parser ──► Merge ──► ParsedDocument
       (transformer OCR)
```

---

## References
- [Donut — ClovaAI](https://github.com/clovaai/donut)
- [TrOCR — Microsoft](https://github.com/microsoft/unilm/tree/master/trocr)
- [ICAO MRZ specification](https://www.icao.int/publications/pages/publication.aspx?docnum=9303)