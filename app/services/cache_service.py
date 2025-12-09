"""
Cache Service pour les réponses fréquentes
"""
from loguru import logger
from typing import Optional, Dict
import json
from pathlib import Path
from datetime import datetime
import hashlib


class CacheService:
    """Service de cache pour les réponses fréquentes"""
    
    def __init__(self):
        self.cache_file = Path(__file__).parent.parent.parent / "data" / "response_cache.json"
        self.cache: Dict[str, Dict] = {}
        self._initialized = False
    
    def initialize(self):
        """Initialiser le cache depuis le fichier"""
        if self._initialized:
            return
        
        try:
            # Créer le dossier data si nécessaire
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Charger le cache existant
            if self.cache_file.exists():
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    self.cache = json.load(f)
                logger.info(f"Cache chargé: {len(self.cache)} entrées")
            else:
                self.cache = {}
                logger.info("Nouveau cache créé")
            
            self._initialized = True
            
        except Exception as e:
            logger.error(f"Erreur initialisation cache: {e}")
            self.cache = {}
            self._initialized = True
    
    def _normalize_query(self, query: str) -> str:
        """Normaliser la question pour le cache"""
        # Minuscules, sans espaces multiples, sans ponctuation
        normalized = query.lower().strip()
        normalized = ' '.join(normalized.split())
        # Supprimer la ponctuation courante
        for char in ".,;:!?":
            normalized = normalized.replace(char, "")
        return normalized
    
    def _get_cache_key(self, query: str) -> str:
        """Générer une clé de cache à partir de la question"""
        normalized = self._normalize_query(query)
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def get(self, query: str) -> Optional[Dict]:
        """Récupérer une réponse du cache"""
        if not self._initialized:
            self.initialize()
        
        cache_key = self._get_cache_key(query)
        
        if cache_key in self.cache:
            entry = self.cache[cache_key]
            # Incrémenter le compteur d'utilisation
            entry['hit_count'] = entry.get('hit_count', 0) + 1
            entry['last_used'] = datetime.now().isoformat()
            
            logger.info(f"✓ Cache HIT: '{query}' (utilisé {entry['hit_count']} fois)")
            
            # Sauvegarder le compteur mis à jour
            self._save_cache()
            
            return {
                'response': entry['response'],
                'sources': entry.get('sources', []),
                'cached': True
            }
        
        logger.debug(f"Cache MISS: '{query}'")
        return None
    
    def set(self, query: str, response: str, sources: list = None):
        """Sauvegarder une réponse dans le cache"""
        if not self._initialized:
            self.initialize()
        
        cache_key = self._get_cache_key(query)
        normalized_query = self._normalize_query(query)
        
        self.cache[cache_key] = {
            'original_query': query,
            'normalized_query': normalized_query,
            'response': response,
            'sources': sources or [],
            'created_at': datetime.now().isoformat(),
            'last_used': datetime.now().isoformat(),
            'hit_count': 0
        }
        
        logger.info(f"Cache SET: '{query}'")
        self._save_cache()
    
    def _save_cache(self):
        """Sauvegarder le cache sur disque"""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Erreur sauvegarde cache: {e}")
    
    def get_stats(self) -> Dict:
        """Obtenir les statistiques du cache"""
        if not self._initialized:
            self.initialize()
        
        total_hits = sum(entry.get('hit_count', 0) for entry in self.cache.values())
        
        # Top 10 questions les plus fréquentes
        top_questions = sorted(
            self.cache.items(),
            key=lambda x: x[1].get('hit_count', 0),
            reverse=True
        )[:10]
        
        return {
            'total_entries': len(self.cache),
            'total_hits': total_hits,
            'top_questions': [
                {
                    'query': entry['original_query'],
                    'hit_count': entry.get('hit_count', 0)
                }
                for _, entry in top_questions
            ]
        }
    
    def clear(self):
        """Vider le cache"""
        self.cache = {}
        self._save_cache()
        logger.info("Cache vidé")


# Singleton instance
cache_service = CacheService()
