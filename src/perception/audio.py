"""Локальная расшифровка. Декодированный звук остаётся в памяти."""

import os
from pathlib import Path
import subprocess
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

RATE = 16000
LIMIT = 600


def decode(path):
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"Файл не найден: {source}")
    args = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-t",
        str(LIMIT + 1),
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        raw = subprocess.run(args, capture_output=True, check=True, timeout=90).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(
            "Не удалось прочитать аудиодорожку. Проверьте запись."
        ) from exc
    wave = np.frombuffer(raw, dtype="<f4")
    if len(wave) > RATE * LIMIT:
        raise ValueError("Разделите запись на части до 10 минут.")
    if not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 0.001:
        raise ValueError("Пустая или слишком тихая запись.")
    return wave


def segments(wave):
    # Ищем тихий участок рядом с границей окна Whisper.
    while len(wave) > RATE * 29:
        window = wave[24 * RATE : 29 * RATE].reshape(-1, 320)
        end = 24 * RATE + int(np.mean(window**2, axis=1).argmin()) * 320 + 160
        yield wave[:end]
        wave = wave[end:]
    if len(wave):
        yield wave


class Whisper:
    def __init__(self):
        import torch
        from transformers import WhisperProcessor, WhisperForConditionalGeneration

        self.torch = torch
        name = os.getenv("WHISPER_MODEL", "openai/whisper-tiny")
        self.processor = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name).eval()

    def transcribe(self, wave):
        parts = []
        with self.torch.inference_mode():
            for part in segments(wave):
                if np.max(np.abs(part)) < 0.001:
                    continue
                batch = self.processor(
                    part,
                    sampling_rate=RATE,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                ids = self.model.generate(
                    **batch, language="ru", task="transcribe", do_sample=False
                )
                parts.append(
                    self.processor.batch_decode(ids, skip_special_tokens=True)[
                        0
                    ].strip()
                )
        text = " ".join(parts).strip()
        if not text:
            raise ValueError("Расшифровка пуста. Проверьте звук.")
        return text
