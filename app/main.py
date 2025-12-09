"""
Main FastAPI Application
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger
from io import BytesIO
import sys

from .config import settings
from .services import rag_service
from .services.vector_db_service import vector_db_service
from .services.llm_service import llm_service
from .services.cache_service import cache_service

# Configure logging
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level="INFO"
)

# Create FastAPI app
app = FastAPI(
    title="Assistant Bancaire Rural",
    description="Voice-First AI Assistant avec RAG Local",
    version="1.0.0"
)

# CORS Configuration (for frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("🚀 Starting Rural Bank Assistant...")
    try:
        rag_service.initialize()
        cache_service.initialize()
        logger.success("✅ All services initialized")
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        raise


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "Assistant Bancaire Rural",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    try:
        status = rag_service.get_status()
        return {
            "status": "healthy" if status["initialized"] else "initializing",
            "details": status
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/api/voice/query")
async def voice_query(audio: UploadFile = File(...)):
    """
    Main endpoint: Voice-to-Voice query
    
    Upload audio file and receive audio response
    """
    try:
        # Validate audio file
        if not audio.content_type or not any(
            fmt in audio.content_type 
            for fmt in ["audio", "webm", "ogg"]
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid audio format. Expected audio file."
            )
        
        # Read audio data
        audio_data = await audio.read()
        
        # Check size
        size_mb = len(audio_data) / (1024 * 1024)
        if size_mb > settings.MAX_AUDIO_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"Audio file too large. Max {settings.MAX_AUDIO_SIZE_MB}MB"
            )
        
        logger.info(f"Processing audio query ({size_mb:.2f}MB)")
        
        # Process through RAG pipeline
        result = await rag_service.process_voice_query(audio_data)
        
        # Return audio response
        return StreamingResponse(
            BytesIO(result["audio_response"]),
            media_type="audio/wav",
            headers={
                "X-Query-Text": result["query"],
                "X-Response-Text": result["text_response"],
                "X-Language": result["language"],
                "X-Sources-Count": str(len(result["sources"]))
            }
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def is_greeting(query: str) -> bool:
    """Vérifie si la requête est une salutation (avec fautes d'orthographe)"""
    query_lower = query.lower().strip().replace(" ", "")
    
    # Salutations avec fautes courantes
    greetings = [
        "bonjour", "bonjoure", "boujour", "bonjr", "bjr", "bnjr",
        "bonsoir", "bonsoar", "bonswar", "bsr", "bonnesoir", "bonnesoire", "bonnesoiree",
        "salut", "salu", "salue", "slt",
        "coucou", "cuku", "hello", "helo", "allo",
        "bonnejournee", "bonnejournée", "bonnejourne"
    ]
    
    # Si la requête est très courte et ressemble à une salutation
    if len(query_lower) <= 15 and any(greeting in query_lower for greeting in greetings):
        return True
    
    return False

def is_thanks(query: str) -> bool:
    """Vérifie si c'est un remerciement"""
    query_lower = query.lower().strip()
    thanks = ["merci", "mercy", "mercii", "thanks", "thank"]
    return any(word in query_lower for word in thanks)

def is_goodbye(query: str) -> bool:
    """Vérifie si c'est un au revoir"""
    query_lower = query.lower().strip()
    goodbyes = ["au revoir", "aurevoir", "à bientôt", "a bientot", "bye", "bay", 
                "bonne journée", "bonne soirée", "bonne journee", "bonne soiree"]
    return any(word in query_lower for word in goodbyes)

def is_how_are_you(query: str) -> bool:
    """Vérifie si c'est 'comment ça va'"""
    query_lower = query.lower().strip()
    patterns = ["ça va", "ca va", "comment vas", "comment allez", "comment tu vas"]
    return any(pattern in query_lower for pattern in patterns)

def is_help_request(query: str) -> bool:
    """Vérifie si c'est une demande d'aide générale"""
    query_lower = query.lower().strip()
    return query_lower in ["aide", "aide moi", "aidez moi", "help", "j'ai besoin d'aide", "besoin d'aide"]

def handle_greeting(query: str) -> str:
    """Détecte et répond aux salutations courantes"""
    
    if is_greeting(query):
        return "Bonjour! Bienvenue à notre banque rurale. Comment puis-je vous aider aujourd'hui?"
    
    if is_help_request(query):
        return "Bien sûr! Je peux vous aider avec: ouverture de compte, crédits agricoles, transferts d'argent, cartes bancaires, épargne, assurances, ou toute autre question bancaire. Que souhaitez-vous savoir?"
    
    if is_thanks(query):
        return "Je vous en prie! N'hésitez pas si vous avez d'autres questions."
    
    if is_goodbye(query):
        return "Au revoir! Passez une excellente journée. À bientôt!"
    
    if is_how_are_you(query):
        return "Je vais très bien, merci! Et vous? Comment puis-je vous aider avec vos besoins bancaires?"
    
    return None


@app.post("/api/text/query")
async def text_query(query: dict):
    """
    Text-based query (for testing)
    
    Body: {"query": "Comment ouvrir un compte?", "language": "fr"}
    """
    try:
        user_query = query.get("query")
        language = "fr"  # Force français uniquement
        
        if not user_query:
            raise HTTPException(status_code=400, detail="Query is required")
        
        # Vérifier si c'est une salutation
        greeting_response = handle_greeting(user_query)
        if greeting_response:
            return {
                "query": user_query,
                "response": greeting_response,
                "sources": [],
                "cached": False
            }
        
        # Vérifier si la question est trop courte ou mal formée
        if len(user_query.strip()) < 3:
            return {
                "query": user_query,
                "response": "Je n'ai pas bien compris votre question. Pouvez-vous la reformuler avec plus de détails? Par exemple: 'Comment ouvrir un compte?' ou 'Quel est le taux de crédit?'",
                "sources": [],
                "cached": False
            }
        
        # 🚀 VÉRIFIER LE CACHE D'ABORD (réponse instantanée!)
        cached_response = cache_service.get(user_query)
        if cached_response:
            return {
                "query": user_query,
                "response": cached_response['response'],
                "sources": cached_response['sources'],
                "cached": True
            }
        
        # Search documents
        relevant_docs = vector_db_service.search(user_query)
        
        if not relevant_docs:
            # Suggestions pour aider l'utilisateur
            suggestions = "Vous pouvez me poser des questions sur: ouverture de compte, crédits, transferts d'argent, cartes bancaires, épargne, assurances, horaires..."
            return {
                "query": user_query,
                "response": f"Désolé, je n'ai pas trouvé d'information sur '{user_query}' dans ma base de données. {suggestions}",
                "sources": [],
                "cached": False
            }
        
        # Generate response
        context_texts = [doc.page_content for doc in relevant_docs]
        response = llm_service.generate_response(
            question=user_query,
            context_docs=context_texts,
            language=language
        )
        
        # 💾 SAUVEGARDER DANS LE CACHE pour la prochaine fois
        sources_metadata = [doc.metadata for doc in relevant_docs]
        cache_service.set(user_query, response, sources_metadata)
        
        return {
            "query": user_query,
            "response": response,
            "sources": sources_metadata,
            "cached": False
        }
        
    except Exception as e:
        logger.error(f"Text query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_statistics():
    """Get system statistics"""
    try:
        status = rag_service.get_status()
        cache_stats = cache_service.get_stats()
        
        return {
            "documents_in_database": status["documents_count"],
            "services_status": status["services"],
            "cache": {
                "total_entries": cache_stats["total_entries"],
                "total_hits": cache_stats["total_hits"],
                "top_questions": cache_stats["top_questions"][:5]  # Top 5
            },
            "configuration": {
                "whisper_model": settings.WHISPER_MODEL_SIZE,
                "llm_model": settings.LLM_MODEL_PATH,
                "embedding_model": settings.EMBEDDING_MODEL,
                "supported_languages": ["fr"]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cache/stats")
async def get_cache_statistics():
    """Get detailed cache statistics"""
    try:
        return cache_service.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/cache/clear")
async def clear_cache():
    """Clear the response cache"""
    try:
        cache_service.clear()
        return {"status": "success", "message": "Cache vidé"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.RELOAD
    )
