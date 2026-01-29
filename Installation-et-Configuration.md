# Installation et Configuration
Ce guide vous permet de configurer l'environnement de développement pour l'entraînement et le lancement de l'application.

## 1. Prérequis Système
   - OS : Windows, Linux ou MacOS.
   - GPU (Recommandé) : NVIDIA RTX avec pilotes à jour (pour l'entraînement).
   - Python : Version 3.10 recommandée (pour une stabilité optimale avec TensorFlow/CUDA).

## 2. Création de l'environnement virtuel
Nous recommandons l'utilisation de Conda pour gérer les dépendances GPU sans conflit.

```bash
# Créer un environnement propre en Python 3.10
conda create -n dog_breed_env python=3.10 -y

# Activer l'environnement
conda activate dog_breed_env

# Installer TensorFlow avec support GPU
pip install "tensorflow[and-cuda]"
```

## 3. Installation des dépendances du projet

Clonez le dépôt, puis installez les librairies requises :
```bash
git clone [https://github.com/votre-username/Deep-Learning-CNN-Dog-Recogniser.git](https://github.com/votre-username/Deep-Learning-CNN-Dog-Recogniser.git)
cd Deep-Learning-CNN-Dog-Recogniser

# Installer les dépendances pour l'API et les Notebooks
pip install -r Projet-Application-CNN-DeepLearning/requirements.txt
pip install pandas matplotlib jupyter
```

## 4. Récupération du Dataset

Le jeu de données provient de la compétition Kaggle "Dog Breed Identification". Il contient plus de 10 000 images de 120 races différentes.

- Allez sur : [Kaggle - Dog Breed Identification](https://www.kaggle.com/c/dog-breed-identification/data).
- Téléchargez le fichier dog-breed-identification.zip.
- Décompressez-le pour obtenir la structure suivante dans le dossier Projet-Etude-CNN-DeepLearning/dataset/ :
```Plaintext
Projet-Etude-CNN-DeepLearning/
└── dataset/
    └── Dog-Breed-Identification/
        ├── labels.csv       # Fichier CSV contenant les IDs et les races
        ├── train/           # Dossier contenant toutes les images .jpg
        └── test/            # (Optionnel)
```

⚠️ Note : Sans cette structure exacte, les générateurs de données (ImageDataGenerator) dans les notebooks ne trouveront pas les images.