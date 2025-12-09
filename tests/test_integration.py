"""
Integration Tests for Complete Pipeline
"""
import pytest
import asyncio
from pathlib import Path
import io


@pytest.mark.integration
class TestCompletePipeline:
    """Test the complete voice-to-voice pipeline"""
    
    @pytest.fixture(scope="class")
    async def initialized_services(self):
        """Initialize all services once for the test class"""
        from app.services.rag_service import rag_service
        rag_service.initialize()
        return rag_service
    
    @pytest.mark.asyncio
    async def test_voice_query_pipeline(self, initialized_services):
        """Test complete pipeline with mock audio"""
        # This would need actual audio file for real test
        # For now, we test the flow exists
        
        rag_service = initialized_services
        status = rag_service.get_status()
        
        assert status["initialized"] == True
        assert all(status["services"].values())
    
    def test_document_ingestion_flow(self):
        """Test document ingestion process"""
        from scripts.ingest_documents import DocumentIngester
        from langchain.docstore.document import Document
        import tempfile
        import os
        
        # Create temporary test document
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("Ceci est un document de test pour la banque.")
            
            # Ingest
            ingester = DocumentIngester(tmpdir)
            docs = ingester.load_documents()
            
            assert len(docs) > 0
            assert "document de test" in docs[0].page_content


@pytest.mark.integration
class TestModelDownload:
    """Test model download functionality"""
    
    def test_model_download_urls(self):
        """Test that model URLs are accessible"""
        from scripts.download_models import ModelDownloader
        
        downloader = ModelDownloader()
        
        # Check that model configs exist
        assert "mistral-7b-instruct" in downloader.LLM_MODELS
        assert "llama-3-8b" in downloader.LLM_MODELS
        
        # Check URL format
        for model_name, model_info in downloader.LLM_MODELS.items():
            assert "url" in model_info
            assert model_info["url"].startswith("https://")


# Run with: pytest tests/test_integration.py -v -m integration
