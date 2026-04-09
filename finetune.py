"""
DocuParse Fine-tuning Script
Fine-tunes the Donut model on a custom passport/ID card dataset.

Dataset format (JSONL, one record per line):
  {"image": "path/to/img.jpg", "ground_truth": {"name": "JOHN DOE", "passport_no": "A1234567", ...}}

Usage:
  python -m docuparse.finetune \
      --train data/train.jsonl \
      --val   data/val.jsonl   \
      --epochs 10
"""

import json
import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import (
    DonutProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

logger = logging.getLogger(__name__)


# ── Dataset ──────────────────────────────────────────────────────────────────

TASK_TOKEN     = "<s_passport>"
END_TOKEN      = "</s_passport>"
FIELD_TEMPLATE = "<s_{key}>{value}</s_{key}>"


def gt_to_sequence(gt: dict) -> str:
    """Convert ground-truth dict to Donut target sequence."""
    fields = "".join(FIELD_TEMPLATE.format(key=k, value=v) for k, v in gt.items())
    return f"{TASK_TOKEN}{fields}{END_TOKEN}"


class PassportDataset(Dataset):
    def __init__(self, jsonl_path: str, processor: DonutProcessor, max_length: int = 512):
        self.records    = [json.loads(l) for l in Path(jsonl_path).read_text().splitlines() if l.strip()]
        self.processor  = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        image  = Image.open(record["image"]).convert("RGB")
        target = gt_to_sequence(record["ground_truth"])

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)

        labels = self.processor.tokenizer(
            target,
            add_special_tokens=False,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        # Replace padding token id with -100 so loss ignores it
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}


# ── Trainer setup ─────────────────────────────────────────────────────────────

def build_model_and_processor(base_model: str = "naver-clova-ix/donut-base"):
    processor = DonutProcessor.from_pretrained(base_model)
    model     = VisionEncoderDecoderModel.from_pretrained(base_model)

    # Add task & field tokens
    new_tokens = [TASK_TOKEN, END_TOKEN] + [
        f"<s_{f}>" for f in ["name","passport_no","dob","expiry","nationality","sex","place_of_birth"]
    ] + [
        f"</s_{f}>" for f in ["name","passport_no","dob","expiry","nationality","sex","place_of_birth"]
    ]
    processor.tokenizer.add_tokens(new_tokens)
    model.decoder.resize_token_embeddings(len(processor.tokenizer))

    # Configure generation
    model.config.pad_token_id  = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids(TASK_TOKEN)

    return processor, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train",       required=True)
    parser.add_argument("--val",         required=True)
    parser.add_argument("--base-model",  default="naver-clova-ix/donut-base")
    parser.add_argument("--output-dir",  default="./docuparse-finetuned")
    parser.add_argument("--epochs",      type=int,   default=10)
    parser.add_argument("--batch-size",  type=int,   default=2)
    parser.add_argument("--lr",          type=float, default=5e-5)
    parser.add_argument("--max-length",  type=int,   default=512)
    args = parser.parse_args()

    processor, model = build_model_and_processor(args.base_model)

    train_ds = PassportDataset(args.train, processor, args.max_length)
    val_ds   = PassportDataset(args.val,   processor, args.max_length)

    training_args = Seq2SeqTrainingArguments(
        output_dir                  = args.output_dir,
        num_train_epochs            = args.epochs,
        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size  = args.batch_size,
        learning_rate               = args.lr,
        warmup_steps                = 100,
        evaluation_strategy         = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        predict_with_generate       = True,
        logging_steps               = 50,
        fp16                        = torch.cuda.is_available(),
        dataloader_num_workers      = 4,
        report_to                   = "none",
    )

    trainer = Seq2SeqTrainer(
        model         = model,
        args          = training_args,
        train_dataset = train_ds,
        eval_dataset  = val_ds,
        tokenizer     = processor.feature_extractor,
    )

    logger.info("Starting fine-tune …")
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    logger.info("Model saved to %s", args.output_dir)


if __name__ == "__main__":
    main()