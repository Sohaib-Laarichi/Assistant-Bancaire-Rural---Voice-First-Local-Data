"""
Configuration Management
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Application Settings"""
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = False
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models"
    
    # Whisper (STT)
    WHISPER_MODEL_SIZE: str = "medium"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    
    # LLM
    LLM_MODEL_PATH: str = "./models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    LLM_N_CTX: int = 2048  # Réduit pour accélérer
    LLM_N_THREADS: int = 4  # Réduit car GPU fait le gros du travail
    LLM_N_GPU_LAYERS: int = 32  # Activé! Charge 32 couches sur GPU (modèle a ~32 couches)
    
    # TTS
    TTS_MODEL_NAME: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    TTS_LANGUAGE: str = "fr"
    
    # Vector DB
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    
    # RAG
    CHUNK_SIZE: int = 400  # Chunks plus petits = recherche plus rapide
    CHUNK_OVERLAP: int = 40
    TOP_K_RESULTS: int = 2  # Moins de documents = génération plus rapide
    
    # Audio
    MAX_AUDIO_SIZE_MB: int = 10
    SUPPORTED_AUDIO_FORMATS: str = "wav,mp3,ogg,webm"
    SAMPLE_RATE: int = 16000
    
    class Config:
        env_file = ".env"
        case_sensitive = True
    
    @property
    def audio_formats_list(self) -> list[str]:
        """Convert comma-separated string to list"""
        return self.SUPPORTED_AUDIO_FORMATS.split(",")


settings = Settings()

# Create directories if they don't exist
settings.DATA_DIR.mkdir(exist_ok=True)
settings.MODELS_DIR.mkdir(exist_ok=True)
