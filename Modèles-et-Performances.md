# Modèles et Performances

Nous avons exploré trois architectures différentes dans le dossier notebooks/.

## 1. MobileNetV2 (Transfer Learning)
- Fichier : notebook_dog_breed_mobileNetv2.ipynb
- Description : Modèle conçu par Google pour les appareils mobiles.
- Avantages : Extrêmement léger et rapide. Entraînement très véloce.
- Résultat : Bonne précision de base (~70-75%), idéal pour une API temps réel.

## 2. EfficientNetB0 (Transfer Learning)
- Fichier : notebook_dog_breed_EfficientNetB0.ipynb
- Description : Une famille de modèles optimisés pour le ratio Précision/Coût de calcul.
- Stratégie : Utilise une fonction de pré-traitement spécifique (preprocess_input) interne.
- Résultat : Offre généralement une meilleure précision que MobileNetV2 pour un temps de calcul légèrement supérieur. C'est notre modèle recommandé pour la production.

## 3. CNN "From Scratch" (Fait Maison)
- Fichier : notebook_dog_breed_fromScratch.ipynb
- Description : Un réseau convolutif construit couche par couche (Conv2D -> BatchNormalization -> MaxPooling).
- Objectif : Pédagogique. Comprendre la difficulté de créer une IA sans pré-entraînement.
- Résultat : Performances nettement inférieures aux modèles pré-entraînés (difficile de dépasser 30-40% sur 120 classes avec peu de données), mais instructif sur l'importance de l'architecture.

# Stratégie d'Entraînement Commune

Tous les notebooks suivent le pipeline suivant :
- Chargement : Via ImageDataGenerator (flux constant depuis le disque pour ne pas saturer la RAM).
- Configuration GPU : Activation de la croissance mémoire (set_memory_growth) et de la précision mixte (mixed_float16) pour optimiser les performances sur cartes RTX.
- Compilation : Optimiseur Adam et Loss categorical_crossentropy.
- Évaluation : Analyse des courbes Accuracy et Loss pour détecter l'overfitting.