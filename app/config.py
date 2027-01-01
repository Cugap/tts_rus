from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    base_dir: Path = Path(__file__).resolve().parent.parent
    output_dir: Path = base_dir / "output"
    db_path: Path = base_dir / "jobs.db"

    # TTS Settings
    max_chars_per_chunk: int = 300    # XTTS: ~175/402 токенов — запас от деградации
    min_chars_per_chunk: int = 100
    memory_reduction_factor: float = 0.7

    # XTTS v2 character limit per utterance
    xtts_max_chars: int = 300

    # Silero TTS Settings (локальная модель v5_6_ru.pt, 48 кГц)
    silero_model_path: Path = base_dir / "models" / "v5_6_ru.pt"

    # MP3 Settings
    mp3_bitrate_kbps: int = 192       # Повышен с 128 для лучшего качества
    mp3_quality_normal: int = 2
    mp3_use_vbr: bool = True          # Использовать VBR вместо CBR
    mp3_vbr_quality: float = 2.0      # VBR quality (0=лучшее, 9=худшее)

    # XTTS v2 generation parameters (для стабильности и качества)
    xtts_temperature: float = 0.65       # Ниже дефолта — стабильнее, меньше повторов
    xtts_top_k: int = 30                 # Уже диапазон — меньше вариативности
    xtts_top_p: float = 0.80             # Чуть строже nucleus sampling
    xtts_repetition_penalty: float = 20.0  # Агрессивная защита от зацикливания

    # DeepSpeed — 2-4x ускорение XTTS на NVIDIA GPU
    use_deepspeed: bool = False

    # Low VRAM — модель на CPU, перемещается на GPU только для инференса
    low_vram: bool = False

    # Qwen3-TTS via voicy (external OpenAI-compatible HTTP service)
    voicy_url: str = "http://127.0.0.1:8080"  # env VOICY_URL
    # RTF ~0.5 clean / up to ~2.2 under load: a 2500-char chunk can take minutes.
    voicy_synthesis_timeout_s: float = 600.0
    voicy_voices_timeout_s: float = 3.0    # short: GET /engines must stay fast
    voicy_voices_cache_s: float = 60.0     # TTL of the live voice list
    voicy_voices_retry_s: float = 30.0     # cool-down after a failed voice-list fetch

    # Audio post-processing
    audio_normalize_peak: bool = True   # Нормализация пиковой громкости
    audio_trim_silence: bool = True     # Обрезка тишины в начале/конце
    audio_trim_threshold_db: float = -40.0  # Порог тишины в dB

    # Edge TTS Settings (Microsoft Neural voices via edge-tts)
    edge_voice: str = "ru-RU-DmitryNeural"  # Dmitry works reliably
    edge_voice_list_timeout_s: float = 10.0  # Timeout for the voice-list fetch (list_voices)
    edge_request_delay_ms: int = 10000  # 10s between requests to avoid rate limiting
    edge_max_chars_per_chunk: int = 2500   # Smaller chunks are more reliable
    edge_request_timeout_s: int = 45      # Base timeout per request; scaled up by chunk length (audio streams in real time)
    edge_max_retries: int = 10           # Max retry attempts per chunk

    # Edge TTS Circuit Breaker — fast-fail when the service is degraded
    # Порог 4, а не 5: реальный шторм 2026-12-13 дал 4 ошибки за 62 с, а 5-я
    # пришла через 92 с — при пороге 5 цепь так и не открылась, джоб сжёг все
    # 10 попыток и ушёл в FAILED вместо PAUSED.
    edge_cb_failure_threshold: int = 4    # Open circuit after N failures in window
    edge_cb_recovery_timeout_s: float = 120.0  # Wait before testing recovery (HALF_OPEN)
    # Окно 300 с, а не 120: внутренний таймаут edge-tts (ws_receive=60 с),
    # бэкофф до 90 с и cool-down 45–60 с размазывают ошибки дальше 120-с окна
    # — цепь не успевала накопить порог и не открывалась.
    edge_cb_window_s: float = 300.0       # Sliding window for failure counting
    edge_cb_half_open_successes: int = 2  # Successes needed in HALF_OPEN to close circuit
    # Сколько ждать восстановления цепи внутри одного чанка (OPEN → HALF_OPEN).
    # Один цикл на чанк: если сервис не восстановился — джоб уходит в паузу
    # (EngineUnavailable), а не в провал.
    edge_cb_wait_limit_s: float = 300.0
    # Голос уходит в блэклист после 2 NoAudioReceived подряд; автоматически
    # возвращается через это время (NoAudioReceived часто = троттлинг, а не
    # деградация голоса навсегда).
    edge_voice_blacklist_ttl_s: float = 900.0  # 15 min

    # Audio duration validation (защита от усечённого аудио Edge TTS)
    audio_validate_duration: bool = True      # Проверять длительность после синтеза
    audio_min_duration_ratio: float = 0.35    # Мин. отношение fakt/ожидаемая длительность
    audio_expected_chars_per_sec: float = 15.0  # Средний темп речи (русский)
    audio_validation_min_chars: int = 150     # Не проверять чанки короче этого

    # Concat Settings (склеивание всех частей в один файл)
    concat_enabled: bool = True
    concat_filename: str = "{book_name}_full.mp3"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
settings.output_dir.mkdir(parents=True, exist_ok=True)
