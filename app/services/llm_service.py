"""
Local LLM Service using llama-cpp-python
"""
from llama_cpp import Llama
from loguru import logger
from typing import List
from ..config import settings


class LLMService:
    """Local Language Model Service"""
    
    def __init__(self):
        self.model = None
        self._initialized = False
    
    def initialize(self):
        """Load local LLM model"""
        if self._initialized:
            return
        
        try:
            # Resolve model path (support both relative and absolute paths)
            from pathlib import Path
            model_path = Path(settings.LLM_MODEL_PATH)
            if not model_path.is_absolute():
                model_path = settings.BASE_DIR / model_path
            
            model_path_str = str(model_path.resolve())
            logger.info(f"Loading LLM model: {model_path_str}")
            
            self.model = Llama(
                model_path=model_path_str,
                n_ctx=settings.LLM_N_CTX,
                n_threads=settings.LLM_N_THREADS,
                n_gpu_layers=settings.LLM_N_GPU_LAYERS,
                verbose=False
            )
            
            self._initialized = True
            logger.success("LLM model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load LLM model: {e}")
            raise
    
    def generate_response(
        self,
        question: str,
        context_docs: List[str],
        language: str = "fr"
    ) -> str:
        """
        Generate response based on question and context
        
        Args:
            question: User's question
            context_docs: List of relevant document excerpts
            language: Response language
        
        Returns:
            Generated answer
        """
        if not self._initialized:
            self.initialize()
        
        # Build context
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context_docs)])
        
        # Create prompt (Mistral/Llama instruction format)
        prompt = self._build_prompt(question, context, language)
        
        try:
            logger.info("Generating response...")
            
            # Generate
            response = self.model(
                prompt,
                max_tokens=150,  # Réponses courtes = génération rapide
                temperature=0.1,  # Très déterministe = plus rapide
                top_p=0.8,
                top_k=40,  # Limite les options = plus rapide
                repeat_penalty=1.1,  # Évite les répétitions
                stop=["</s>", "Question:", "Q:", "\n\n", "Client:", "Document:"],
                echo=False
            )
            
            answer = response["choices"][0]["text"].strip()
            
            logger.info(f"Generated: {answer[:100]}...")
            return answer
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise
    
    def _build_prompt(self, question: str, context: str, language: str) -> str:
        """Build instruction prompt for the model"""
        
        # Toujours en français
        system_msg = """Assistant bancaire rural. Réponds en français, UNIQUEMENT avec les infos des documents. 1-2 phrases MAX. Langage simple et clair."""
        
        # Mistral/Llama instruction format
        prompt = f"""<s>[INST] {system_msg}

Documents disponibles:
{context}

Question du client: {question} [/INST]

Réponse:"""
        
        return prompt


# Singleton instance
llm_service = LLMService()
