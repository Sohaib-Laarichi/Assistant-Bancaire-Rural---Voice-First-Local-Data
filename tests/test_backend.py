"""
Unit Tests for Backend Services
"""
import pytest
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch

# Tests will be run with: pytest tests/ -v


class TestSTTService:
    """Tests for Speech-to-Text Service"""
    
    @pytest.fixture
    def stt_service(self):
        from app.services.stt_service import STTService
        service = STTService()
        return service
    
    @pytest.mark.asyncio
    async def test_transcribe_french(self, stt_service):
        """Test French transcription"""
        # Mock Whisper model
        with patch.object(stt_service, 'model') as mock_model:
            mock_model.transcribe.return_value = (
                [Mock(text="Bonjour")],
                Mock(language="fr", language_probability=0.95)
            )
            
            audio_data = b"fake_audio_data"
            result = await stt_service.transcribe(audio_data)
            
            assert result["text"] == "Bonjour"
            assert result["language"] == "fr"
            assert result["confidence"] > 0.9


class TestVectorDBService:
    """Tests for Vector Database Service"""
    
    @pytest.fixture
    def vector_db_service(self):
        from app.services.vector_db_service import VectorDBService
        service = VectorDBService()
        return service
    
    def test_add_and_search_documents(self, vector_db_service):
        """Test adding and searching documents"""
        from langchain.docstore.document import Document
        
        # Initialize with test collection
        vector_db_service.initialize()
        
        # Add test documents
        docs = [
            Document(
                page_content="Pour ouvrir un compte, vous devez avoir 18 ans.",
                metadata={"source": "test.pdf"}
            ),
            Document(
                page_content="Les frais bancaires sont de 5 euros par mois.",
                metadata={"source": "tarifs.pdf"}
            )
        ]
        
        vector_db_service.add_documents(docs)
        
        # Search
        results = vector_db_service.search("comment ouvrir un compte", k=1)
        
        assert len(results) > 0
        assert "ouvrir un compte" in results[0].page_content.lower()


class TestLLMService:
    """Tests for LLM Service"""
    
    @pytest.fixture
    def llm_service(self):
        from app.services.llm_service import LLMService
        service = LLMService()
        return service
    
    def test_prompt_building(self, llm_service):
        """Test prompt construction"""
        question = "Comment ouvrir un compte?"
        context_docs = ["Pour ouvrir un compte, présentez votre pièce d'identité."]
        
        prompt = llm_service._build_prompt(question, "\n".join(context_docs), "fr")
        
        assert "Comment ouvrir un compte?" in prompt
        assert "pièce d'identité" in prompt
        assert "[INST]" in prompt  # Mistral format
    
    @patch('llama_cpp.Llama')
    def test_generate_response(self, mock_llama, llm_service):
        """Test response generation"""
        # Mock LLM
        llm_service.model = Mock()
        llm_service.model.return_value = {
            "choices": [{"text": "Présentez votre pièce d'identité à l'agence."}]
        }
        llm_service._initialized = True
        
        response = llm_service.generate_response(
            question="Comment ouvrir un compte?",
            context_docs=["Info sur ouverture de compte"],
            language="fr"
        )
        
        assert len(response) > 0
        assert isinstance(response, str)


class TestRAGService:
    """Tests for RAG Orchestration Service"""
    
    @pytest.fixture
    def rag_service(self):
        from app.services.rag_service import RAGService
        service = RAGService()
        return service
    
    @pytest.mark.asyncio
    async def test_fallback_response(self, rag_service):
        """Test fallback when no documents found"""
        fallback = rag_service._get_fallback_response("fr")
        
        assert "désolé" in fallback.lower()
        assert len(fallback) > 20


class TestAPIEndpoints:
    """Tests for FastAPI Endpoints"""
    
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        assert "status" in response.json()
    
    def test_health_endpoint(self, client):
        """Test health check"""
        response = client.get("/health")
        assert response.status_code in [200, 503]
        assert "status" in response.json()
    
    def test_stats_endpoint(self, client):
        """Test statistics endpoint"""
        response = client.get("/api/stats")
        assert response.status_code == 200
        data = response.json()
        assert "documents_in_database" in data
        assert "services_status" in data


# Run with: pytest tests/test_backend.py -v
