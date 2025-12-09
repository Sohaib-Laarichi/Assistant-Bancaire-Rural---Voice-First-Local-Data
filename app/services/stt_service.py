"""
Speech-to-Text Service using Faster-Whisper
"""
from faster_whisper import WhisperModel
from loguru import logger
from pathlib import Path
import tempfile
from ..config import settings


class STTService:
    """Speech-to-Text Service"""
    
    def __init__(self):
        self.model = None
        self._initialized = False
    
    def initialize(self):
        """Load Whisper model"""
        if self._initialized:
            return
        
        try:
            logger.info(f"Loading Whisper model: {settings.WHISPER_MODEL_SIZE}")
            self.model = WhisperModel(
                settings.WHISPER_MODEL_SIZE,
                device=settings.WHISPER_DEVICE,
                compute_type=settings.WHISPER_COMPUTE_TYPE
            )
            self._initialized = True
            logger.success("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    async def transcribe(self, audio_data: bytes, language: str = None) -> dict:
        """
        Transcribe audio to text
        
        Args:
            audio_data: Raw audio bytes
            language: Language code (e.g., 'fr', 'en'). Auto-detect if None
        
        Returns:
            dict with 'text', 'language', and 'confidence'
        """
        if not self._initialized:
            self.initialize()
        
        # Save to temporary file (Whisper needs a file path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_file.write(audio_data)
            tmp_path = tmp_file.name
        
        try:
            # Transcribe
            segments, info = self.model.transcribe(
                tmp_path,
                language=language,
                beam_size=5,
                best_of=5,
                temperature=0.0,
                vad_filter=True,  # Voice Activity Detection
                vad_parameters={
                    "threshold": 0.5,
                    "min_speech_duration_ms": 250,
                }
            )
            
            # Combine segments
            full_text = " ".join([segment.text for segment in segments])
            
            logger.info(f"Transcription: {full_text}")
            logger.debug(f"Detected language: {info.language} (confidence: {info.language_probability:.2f})")
            
            return {
                "text": full_text.strip(),
                "language": info.language,
                "confidence": info.language_probability
            }
        
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
        
        finally:
            # Cleanup temp file
            Path(tmp_path).unlink(missing_ok=True)


# Singleton instance
stt_service = STTService()
