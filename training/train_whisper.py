"""Whisper fine-tuning entrypoint."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from studyai_speech.evaluation.cer import character_error_rate
from studyai_speech.evaluation.wer import word_error_rate
from studyai_speech.training.callbacks import build_callbacks
from studyai_speech.training.checkpoint import default_checkpoint_dir, latest_checkpoint
from studyai_speech.utils.gpu import detect_device_profile
from studyai_speech.utils.io import read_yaml
from studyai_speech.utils.logging import get_logger
from studyai_speech.utils.seed import seed_everything

LOGGER = get_logger(__name__)


@dataclass
class WhisperDataCollator:
    """Pad Whisper features and labels for seq2seq training."""

    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if labels.shape[1] > 0 and (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def _resolve_auto(value: Any, fallback: Any) -> Any:
    return fallback if value == "auto" else value


def train(config_path: str | Path) -> None:
    """Fine-tune Whisper with Hugging Face Trainer."""
    import datasets
    import torch
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    config = read_yaml(config_path)
    seed_everything(int(config.get("project", {}).get("seed", 42)))
    profile = detect_device_profile()
    model_config = config["model"]
    data_config = config["data"]
    training_config = config["training"]
    model_name = model_config["name_or_path"]
    processor = WhisperProcessor.from_pretrained(
        model_name,
        language=model_config.get("language"),
        task=model_config.get("task", "transcribe"),
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    if training_config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    train_df = pd.read_csv(data_config["train_manifest"])
    eval_df = pd.read_csv(data_config["validation_manifest"])
    train_ds = datasets.Dataset.from_pandas(train_df, preserve_index=False)
    eval_ds = datasets.Dataset.from_pandas(eval_df, preserve_index=False)
    audio_column = data_config.get("audio_column", "audio_path")
    text_column = data_config.get("text_column", "transcript")

    def prepare(batch: dict[str, Any]) -> dict[str, Any]:
        import librosa

        audio, _ = librosa.load(batch[audio_column], sr=16000, mono=True)
        batch["input_features"] = processor.feature_extractor(
            audio,
            sampling_rate=16000,
        ).input_features[0]
        batch["labels"] = processor.tokenizer(str(batch[text_column])).input_ids
        return batch

    train_ds = train_ds.map(prepare, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(prepare, remove_columns=eval_ds.column_names)

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        predictions = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        references = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {
            "wer": word_error_rate(references, predictions),
            "cer": character_error_rate(references, predictions),
        }

    output_dir = Path(training_config.get("output_dir") or default_checkpoint_dir("whisper"))
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_value = training_config.get("resume_from_checkpoint", "auto")
    resume_from_checkpoint = latest_checkpoint(output_dir) if resume_value == "auto" else resume_value
    args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(
            _resolve_auto(training_config.get("per_device_train_batch_size", "auto"), profile.batch_size)
        ),
        per_device_eval_batch_size=int(
            _resolve_auto(training_config.get("per_device_eval_batch_size", "auto"), profile.batch_size)
        ),
        gradient_accumulation_steps=int(
            _resolve_auto(
                training_config.get("gradient_accumulation_steps", "auto"),
                profile.gradient_accumulation_steps,
            )
        ),
        learning_rate=float(training_config.get("learning_rate", 1e-5)),
        warmup_steps=int(training_config.get("warmup_steps", 500)),
        num_train_epochs=float(training_config.get("num_train_epochs", 5)),
        gradient_checkpointing=bool(training_config.get("gradient_checkpointing", True)),
        fp16=profile.mixed_precision == "fp16",
        bf16=profile.mixed_precision == "bf16" and torch.cuda.is_available(),
        eval_strategy=training_config.get("evaluation_strategy", "steps"),
        eval_steps=int(training_config.get("eval_steps", 500)),
        save_steps=int(training_config.get("save_steps", 500)),
        logging_steps=int(training_config.get("logging_steps", 25)),
        predict_with_generate=True,
        generation_max_length=225,
        save_total_limit=int(training_config.get("save_total_limit", 3)),
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to=["tensorboard"],
        push_to_hub=bool(config.get("huggingface", {}).get("push_to_hub", False)),
        hub_model_id=config.get("huggingface", {}).get("repo_id"),
    )
    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=WhisperDataCollator(processor),
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
        callbacks=build_callbacks(training_config.get("early_stopping_patience")),
    )
    LOGGER.info("Starting Whisper training on %s with %s", profile.device, profile.gpu_name)
    trainer.train(resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None)
    trainer.save_model(str(output_dir / "best"))
    processor.save_pretrained(str(output_dir / "best"))


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Fine-tune Whisper for StudyAI-Speech.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()

