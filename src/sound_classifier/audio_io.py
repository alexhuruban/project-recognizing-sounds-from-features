from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample


def load_wav_mono(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load a WAV file as mono float32 audio at the target sample rate."""
    if target_sr <= 0:
        raise ValueError("target_sr must be positive")

    sample_rate, audio = wavfile.read(path)
    if sample_rate <= 0:
        raise ValueError("WAV sample rate must be positive")

    if np.issubdtype(audio.dtype, np.integer):
        limits = np.iinfo(audio.dtype)
        if np.issubdtype(audio.dtype, np.unsignedinteger):
            midpoint = (limits.max + 1) / 2
            audio = (audio.astype(np.float64) - midpoint) / midpoint
        else:
            scale = 2 ** (limits.bits - 1)
            audio = audio.astype(np.float64) / scale
    else:
        audio = audio.astype(np.float64)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = np.clip(audio, -1.0, 1.0)
    if sample_rate != target_sr:
        sample_count = round(len(audio) * target_sr / sample_rate)
        if len(audio):
            sample_count = max(1, sample_count)
        audio = resample(audio, sample_count)

    return np.asarray(audio, dtype=np.float32)


def check_dataset_size(data_dir: str, max_mb: float = 50.0) -> bool:
    """Return whether the total size of files in a directory is within max_mb."""
    if max_mb < 0:
        raise ValueError("max_mb must be non-negative")

    directory = Path(data_dir)
    if not directory.is_dir():
        raise NotADirectoryError(data_dir)

    total_bytes = sum(file.stat().st_size for file in directory.rglob("*") if file.is_file())
    return total_bytes <= max_mb * 1024 * 1024
