# Documents Bancaires

Placez vos documents bancaires ici pour l'ingestion dans la base de données vectorielle.

## Formats Supportés

- PDF (`.pdf`)
- Word (`.docx`, `.doc`)
- Excel (`.xlsx`, `.xls`)
- Texte (`.txt`)

## Structure Recommandée

```
documents/
├── conditions_generales/
│   ├── conditions_compte_courant.pdf
│   ├── conditions_compte_epargne.pdf
│   └── conditions_credits.pdf
├── tarifs/
│   ├── grille_tarifs_2024.pdf
│   └── frais_bancaires.xlsx
├── faq/
│   ├── faq_ouverture_compte.docx
│   ├── faq_credits.docx
│   └── faq_services.pdf
└── procedures/
    ├── procedure_demande_credit.pdf
    └── procedure_reclamation.docx
```

## Bonnes Pratiques

### 1. Noms de Fichiers Descriptifs
✅ `conditions_compte_epargne_2024.pdf`  
❌ `document1.pdf`

### 2. Contenu Structuré
- Utilisez des titres et sous-titres clairs
- Évitez les images scannées (préférez du texte)
- Utilisez des listes à puces pour les énumérations

### 3. Qualité du Contenu
- Vérifiez l'absence de fautes d'orthographe
- Utilisez un vocabulaire simple et clair
- Évitez le jargon technique excessif

### 4. Métadonnées
Incluez dans vos documents:
- Date de mise à jour
- Version
- Département responsable

## Ingestion

Une fois vos documents placés ici, lancez:

```bash
cd backend
python scripts/ingest_documents.py ./documents --clean
```

Ou pour ajouter des documents sans supprimer les existants:

```bash
python scripts/ingest_documents.py ./documents
```

## Vérification

Après ingestion, vérifiez le nombre de documents:

```bash
curl http://localhost:8000/api/stats
```

Ou en Python:

```python
from app.services.vector_db_service import vector_db_service
vector_db_service.initialize()
print(f"Documents: {vector_db_service.get_collection_size()}")
```

## Exemples de Documents à Inclure

### Obligatoires
- ✅ Conditions générales de vente
- ✅ Grille tarifaire
- ✅ Procédures d'ouverture de compte
- ✅ FAQ clients

### Recommandés
- ✅ Descriptions des produits (comptes, crédits, assurances)
- ✅ Procédures de réclamation
- ✅ Informations sur les services digitaux
- ✅ Contact et horaires des agences

### Optionnels
- ✅ Rapports annuels (sections pertinentes)
- ✅ Guides pratiques
- ✅ Newsletters clients

## Mise à Jour

Pour mettre à jour la base de connaissances:

1. Remplacez les anciens documents par les nouveaux
2. Relancez l'ingestion avec `--clean`

```bash
python scripts/ingest_documents.py ./documents --clean
```

## Support

En cas de problème d'ingestion, vérifiez:
- Format du fichier (PDF non protégé, DOCX lisible)
- Encodage du texte (UTF-8 recommandé)
- Taille du fichier (< 50MB par document)

Pour plus d'aide, consultez les logs:
```bash
tail -f backend.log
```
