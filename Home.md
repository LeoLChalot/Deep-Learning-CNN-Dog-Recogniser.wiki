# Bienvenue sur le Wiki du Détecteur de Races de Chiens

Ce projet est une solution complète de Deep Learning capable d'identifier 120 races de chiens à partir d'images. Il démontre le cycle de vie complet d'un projet MLOps, de l'exploration des données (Data Science) au déploiement d'une application web (Engineering).

# Fonctionnalités Principales
- Multi-Modèles : Capacité de switcher à la volée entre plusieurs architectures (MobileNetV2, EfficientNetB0, Custom CNN).
- Interface Web Intuitive : Upload de fichiers ou copier-coller d'URL.
- Performance : Utilisation de l'accélération GPU et de la précision mixte (Mixed Precision).

# API REST : Backend rapide et asynchrone propulsé par FastAPI.
## Architecture du Projet

Le projet est divisé en deux grandes parties :
1. Partie Étude (Projet-Etude-CNN-DeepLearning) :
   - Exploration des données.
   - Entraînement des modèles via Jupyter Notebooks.
   - Comparaison des performances (Transfer Learning vs From Scratch).

2. Partie Application (Projet-Application-CNN-DeepLearning) :
   - API (Backend) : Charge les modèles .keras et traite les requêtes.
   - App (Frontend) : Interface HTML/JS pour interagir avec l'utilisateur.

# Navigation

[[Installation et Configuration]]: Préparer l'environnement et le GPU.

[[Méthodologie et Concepts]] : Comprendre le Transfer Learning et les CNN.

[[Détail des Modèles]] : Analyse des notebooks MobileNet, EfficientNet et Scratch.

[API et Interface Web](https://github.com/LeoLChalot/Deep-Learning-CNN-Dog-Recogniser/wiki/Guide-Utilisation-API) : Comment fonctionne le déploiement.