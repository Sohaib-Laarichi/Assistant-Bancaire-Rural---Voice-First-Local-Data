"""
RAG Orchestrator Service
Coordinates the entire RAG pipeline
"""
from loguru import logger
from typing import Dict
from .stt_service import stt_service
from .tts_service import tts_service
from .vector_db_service import vector_db_service
from .llm_service import llm_service


class RAGService:
    """RAG Pipeline Orchestrator"""
    
    def __init__(self):
        self._initialized = False
    
    def initialize(self):
        """Initialize all services"""
        if self._initialized:
            return
        
        try:
            logger.info("Initializing RAG pipeline...")
            
            # Initialize all components
            stt_service.initialize()
            tts_service.initialize()
            vector_db_service.initialize()
            llm_service.initialize()
            
            self._initialized = True
            logger.success("RAG pipeline ready!")
            
        except Exception as e:
            logger.error(f"RAG initialization failed: {e}")
            raise
    
    async def process_voice_query(
        self,
        audio_data: bytes,
        language: str = None
    ) -> Dict:
        """
        Complete voice-to-voice pipeline
        
        Args:
            audio_data: Raw audio bytes from user
            language: Expected language (auto-detect if None)
        
        Returns:
            dict with 'audio_response', 'text_response', 'query', and 'sources'
        """
        if not self._initialized:
            self.initialize()
        
        try:
            # Step 1: Speech-to-Text
            logger.info("🎤 Step 1: Transcribing audio...")
            transcription = await stt_service.transcribe(audio_data, language)
            user_query = transcription["text"]
            detected_language = transcription["language"]
            
            if not user_query:
                raise ValueError("No speech detected in audio")
            
            logger.info(f"📝 User query: {user_query}")
            
            # Force French only
            detected_language = "fr"
            
            # Check for greetings
            greeting_response = self._handle_greeting(user_query)
            if greeting_response:
                logger.info("Detected greeting, sending greeting response")
                audio_response = await tts_service.synthesize(
                    greeting_response,
                    detected_language
                )
                return {
                    "audio_response": audio_response,
                    "text_response": greeting_response,
                    "query": user_query,
                    "sources": [],
                    "language": detected_language
                }
            
            # Step 2: Search relevant documents (RAG)
            logger.info("🔍 Step 2: Searching knowledge base...")
            relevant_docs = vector_db_service.search(user_query)
            
            if not relevant_docs:
                logger.warning("No relevant documents found")
                fallback_response = self._get_fallback_response(detected_language)
                audio_response = await tts_service.synthesize(
                    fallback_response,
                    detected_language
                )
                
                return {
                    "audio_response": audio_response,
                    "text_response": fallback_response,
                    "query": user_query,
                    "sources": [],
                    "language": detected_language
                }
            
            # Extract text from documents
            context_texts = [doc.page_content for doc in relevant_docs]
            sources = [doc.metadata for doc in relevant_docs]
            
            logger.info(f"📚 Found {len(relevant_docs)} relevant documents")
            
            # Step 3: Generate response with LLM
            logger.info("🤖 Step 3: Generating response...")
            text_response = llm_service.generate_response(
                question=user_query,
                context_docs=context_texts,
                language=detected_language
            )
            
            logger.info(f"✅ Response: {text_response}")
            
            # Step 4: Text-to-Speech
            logger.info("🔊 Step 4: Synthesizing audio...")
            audio_response = await tts_service.synthesize(
                text_response,
                detected_language
            )
            
            logger.success("✨ Pipeline completed successfully")
            
            return {
                "audio_response": audio_response,
                "text_response": text_response,
                "query": user_query,
                "sources": sources,
                "language": detected_language
            }
            
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            raise
    
    def _handle_greeting(self, query: str) -> str:
        """Détecte et répond aux salutations courantes"""
        query_lower = query.lower().strip()
        
        # Salutations
        if any(word in query_lower for word in ["bonjour", "bonsoir", "salut", "coucou", "hello"]):
            return "Bonjour! Bienvenue à notre banque rurale. Comment puis-je vous aider aujourd'hui?"
        
        # Remerciements
        if any(word in query_lower for word in ["merci", "thank"]):
            return "Je vous en prie! N'hésitez pas si vous avez d'autres questions."
        
        # Au revoir
        if any(word in query_lower for word in ["au revoir", "bye", "à bientôt", "bonne journée", "bonne soirée"]):
            return "Au revoir! Passez une excellente journée. À bientôt!"
        
        # Comment ça va
        if any(word in query_lower for word in ["ça va", "comment vas", "comment allez"]):
            return "Je vais très bien, merci! Et vous? Comment puis-je vous aider avec vos besoins bancaires?"
        
        return None
    
    def _get_fallback_response(self, language: str) -> str:
        """Fallback response when no documents found"""
        return "Désolé, je n'ai pas trouvé d'information sur votre question dans ma base de données. Pouvez-vous reformuler votre question ou contacter un agent de la banque?"
    
    def get_status(self) -> Dict:
        """Get system status"""
        return {
            "initialized": self._initialized,
            "documents_count": vector_db_service.get_collection_size() if self._initialized else 0,
            "services": {
                "stt": stt_service._initialized,
                "tts": tts_service._initialized,
                "vector_db": vector_db_service._initialized,
                "llm": llm_service._initialized
            }
        }


# Singleton instance
rag_service = RAGService()
