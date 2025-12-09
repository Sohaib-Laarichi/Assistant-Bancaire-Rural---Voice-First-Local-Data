"""
Vector Database Service using ChromaDB
"""
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from loguru import logger
from typing import List
from ..config import settings


class VectorDBService:
    """Vector Database for RAG"""
    
    def __init__(self):
        self.embeddings = None
        self.vectorstore = None
        self._initialized = False
    
    def initialize(self):
        """Initialize ChromaDB and embeddings"""
        if self._initialized:
            return
        
        try:
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            
            # Initialize embeddings (multilingual support)
            self.embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # Initialize ChromaDB
            chroma_client = chromadb.PersistentClient(
                path=settings.CHROMA_PERSIST_DIR,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Create/load collection
            self.vectorstore = Chroma(
                client=chroma_client,
                collection_name="bank_documents",
                embedding_function=self.embeddings
            )
            
            self._initialized = True
            logger.success("Vector DB initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Vector DB: {e}")
            raise
    
    def add_documents(self, documents: List[Document]):
        """
        Add documents to vector database
        
        Args:
            documents: List of LangChain Document objects
        """
        if not self._initialized:
            self.initialize()
        
        try:
            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            
            split_docs = text_splitter.split_documents(documents)
            
            logger.info(f"Adding {len(split_docs)} document chunks to vector DB")
            
            # Add to ChromaDB
            self.vectorstore.add_documents(split_docs)
            
            logger.success(f"Successfully added {len(split_docs)} chunks")
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    def search(self, query: str, k: int = None) -> List[Document]:
        """
        Search for relevant documents
        
        Args:
            query: Search query
            k: Number of results to return
        
        Returns:
            List of relevant Document objects
        """
        if not self._initialized:
            self.initialize()
        
        k = k or settings.TOP_K_RESULTS
        
        try:
            logger.info(f"Searching for: {query}")
            
            # Similarity search
            results = self.vectorstore.similarity_search(
                query,
                k=k
            )
            
            logger.info(f"Found {len(results)} relevant documents")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise
    
    def get_collection_size(self) -> int:
        """Get number of documents in collection"""
        if not self._initialized:
            self.initialize()
        
        try:
            return self.vectorstore._collection.count()
        except:
            return 0


# Singleton instance
vector_db_service = VectorDBService()
