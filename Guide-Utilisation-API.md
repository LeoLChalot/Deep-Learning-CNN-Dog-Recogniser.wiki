# Guide d'Utilisation de l'API et de l'Interface
L'application finale permet d'exposer nos modèles via une interface web conviviale.

## Structure du Backend (FastAPI)
Le fichier `main.py` gère le serveur.

### Fonctionnalités Clés
- **Chargement Paresseux (Lazy Loading) :** Les modèles (qui sont lourds) ne sont chargés en mémoire RAM que lors de la première requête. Cela permet au serveur de démarrer instantanément.
- **Gestion Multi-Modèles :** Le dossier `api/models/` est scanné. L'utilisateur peut spécifier quel fichier `.keras` utiliser via un paramètre de requête.
- **Support CORS :** Configuré pour accepter les requêtes provenant de n'importe quel navigateur client.

### Endpoints
| Méthode | Route | Description | Paramètres |
|:--- |:--- |:--- |:--- |
| POST | `/predict/file` | Analyse une image uploadée | file (binaire), model_name (string) |
| POST | `/predict/url`  | Analyse une image via URL  | JSON Body { "url": "...", "model_name": "..." } |

## Interface Frontend
Le fichier `index.html` est une **Single Page Application (SPA)** légère.
- Aucun framework lourd (Vanilla JS).
- Gère l'affichage des résultats sous forme de Top 3 avec barres de confiance colorées (Vert/Orange/Rouge).
- Prévisualise l'image avant l'envoi.

## Lancer l'Application
1. Placez vos modèles `.keras` entraînés dans `api/models/`.
2. Lancez le serveur : `cd Projet-Application-CNN-DeepLearning/api && uvicorn main:app --reload`
3. Ouvrez `application/index.html` dans votre navigateur.