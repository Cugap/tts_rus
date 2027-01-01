from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path

from loguru import logger

from app.config import settings


def postprocess_wav(wav_path: Path) -> None:
    """Trim silence and normalize peak volume of a WAV file in-place."""
    try:
        import numpy as np

        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)

        if sampwidth == 2:
            dtype = np.int16
        elif sampwidth == 4:
            dtype = np.int32
        else:
            return  # unsupported, skip

        data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if nchannels > 1:
            data = data.reshape(-1, nchannels)
            # Convert to mono by averaging channels
            data = data.mean(axis=1)

        # ── Trim leading/trailing silence ──────────────────────────────
        if settings.audio_trim_silence:
            threshold_abs = 10.0 ** (settings.audio_trim_threshold_db / 20.0) * 32767.0
            mask = np.abs(data) > threshold_abs
            if mask.any():
                # Extend boundaries by 50ms for safety
                safety = int(sr * 0.05)
                start = max(0, int(np.argmax(mask)) - safety)
                end = min(len(data), len(data) - int(np.argmax(mask[::-1])) + safety)
                data = data[start:end]

        # ── Peak normalization (to -1 dB) ──────────────────────────────
        if settings.audio_normalize_peak and len(data) > 0:
            peak = np.max(np.abs(data))
            if peak > 0:
                target_peak = 32767.0 * 0.89  # -1 dBFS
                gain = target_peak / peak
                data = np.clip(data * gain, -32767.0, 32767.0)

        # Write back
        pcm_out = data.astype(dtype).tobytes()
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(sampwidth)
            wf.setframerate(sr)
            wf.writeframes(pcm_out)

    except Exception as exc:
        logger.warning(f"Post-processing WAV не удался: {exc}")


def encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    """Encode a 16-bit PCM WAV file to MP3 at *mp3_path* and remove the WAV."""
    import lameenc

    with wave.open(str(wav_path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        pcm_data = wav.readframes(wav.getnframes())

    encoder = lameenc.Encoder()
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(channels)
    encoder.set_quality(settings.mp3_quality_normal)

    if settings.mp3_use_vbr:
        # VBR: качество от 0 (лучшее) до 9 (худшее)
        vbr_quality = max(0, min(9, int(round(settings.mp3_vbr_quality))))
        encoder.set_vbr(2)  # mode 2 = vbr_rh (стандартный VBR в LAME)
        encoder.set_vbr_quality(vbr_quality)
    else:
        # CBR с повышенным битрейтом
        encoder.set_bit_rate(settings.mp3_bitrate_kbps)

    mp3_data = encoder.encode(pcm_data)
    mp3_data += encoder.flush()

    mp3_path.write_bytes(mp3_data)
    wav_path.unlink(missing_ok=True)


def wav_to_mp3(out_path: Path, render_wav: Callable[[Path], None]) -> None:
    """Run *render_wav* to produce a temporary WAV, then post-process and encode it to *out_path*.

    Local engines render WAV audio; the shared pipeline trims/normalizes it
    and encodes a real MP3 at *out_path*. The temporary WAV lives next to the
    output with the same stem and a ``.wav`` suffix and is always cleaned up.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_path.with_suffix(".wav")
    try:
        render_wav(tmp_wav)
        if tmp_wav.exists() and tmp_wav.stat().st_size > 44:
            postprocess_wav(tmp_wav)
        encode_mp3(tmp_wav, out_path)
    finally:
        tmp_wav.unlink(missing_ok=True)
