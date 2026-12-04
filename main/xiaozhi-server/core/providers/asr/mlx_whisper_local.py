"""Use the AIDeskPet Mac's cached MLX Whisper model for local ASR."""

import asyncio
import os
import threading
from typing import List, Optional, Tuple

import numpy as np

from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType


_transcribe_lock = threading.Lock()


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool = True):
        super().__init__()
        self.interface_type = InterfaceType.LOCAL
        self.delete_audio_file = delete_audio_file
        self.output_dir = config.get("output_dir", "tmp/asr")
        os.makedirs(self.output_dir, exist_ok=True)

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, artifacts=None
    ) -> Tuple[Optional[str], Optional[str]]:
        if artifacts is None or not artifacts.pcm_bytes:
            return "", None
        text = await asyncio.to_thread(self._transcribe, artifacts.pcm_bytes)
        return text, artifacts.file_path

    @staticmethod
    def _transcribe(pcm_bytes: bytes) -> str:
        import mlx_whisper
        from huggingface_hub import snapshot_download

        samples = np.frombuffer(pcm_bytes, dtype="<i2")
        if not samples.any():
            return ""
        with _transcribe_lock:
            model = snapshot_download(
                "mlx-community/whisper-base-mlx", local_files_only=True
            )
            result = mlx_whisper.transcribe(
                samples.astype(np.float32) / 32768.0,
                path_or_hf_repo=model,
                language="zh",
                initial_prompt="以下是普通话的简体中文转写。",
                temperature=0.0,
                condition_on_previous_text=False,
                verbose=None,
            )
        return result["text"].strip()
