"""
Text-to-Speech Service using pyttsx3 (alternative to Coqui TTS for Python 3.12 compatibility)
"""
import pyttsx3
from loguru import logger
import tempfile
from pathlib import Path
from ..config import settings
import asyncio


class TTSService:
    """Text-to-Speech Service"""
    
    def __init__(self):
        self.engine = None
        self._initialized = False
    
    def initialize(self):
        """Initialize TTS engine"""
        if self._initialized:
            return
        
        try:
            logger.info("Initializing pyttsx3 TTS engine")
            self.engine = pyttsx3.init()
            
            # Configure voice properties
            voices = self.engine.getProperty('voices')
            
            # Try to find French voice, fallback to first available
            french_voice = None
            for voice in voices:
                if 'french' in voice.name.lower() or 'fr' in voice.languages:
                    french_voice = voice
                    break
            
            if french_voice:
                self.engine.setProperty('voice', french_voice.id)
                logger.info(f"Using French voice: {french_voice.name}")
            else:
                logger.warning("French voice not found, using default voice")
            
            # Set speech rate and volume
            self.engine.setProperty('rate', 150)  # Speed of speech
            self.engine.setProperty('volume', 1.0)  # Volume (0.0 to 1.0)
            
            self._initialized = True
            logger.success("TTS engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize TTS engine: {e}")
            raise
    
    async def synthesize(self, text: str, language: str = None) -> bytes:
        """
        Convert text to speech
        
        Args:
            text: Text to synthesize
            language: Language code (not used with pyttsx3, kept for API compatibility)
        
        Returns:
            Audio bytes (WAV format)
        """
        if not self._initialized:
            self.initialize()
        
        if not text.strip():
            raise ValueError("Text cannot be empty")
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            logger.info(f"Synthesizing: {text[:50]}...")
            
            # Run synthesis in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._synthesize_sync, text, tmp_path)
            
            # Read audio data
            with open(tmp_path, "rb") as f:
                audio_data = f.read()
            
            logger.success(f"Generated {len(audio_data)} bytes of audio")
            return audio_data
        
        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            raise
        
        finally:
            # Cleanup
            Path(tmp_path).unlink(missing_ok=True)
    
    def _synthesize_sync(self, text: str, output_path: str):
        """Synchronous synthesis method"""
        self.engine.save_to_file(text, output_path)
        self.engine.runAndWait()


# Singleton instance
tts_service = TTSService()
