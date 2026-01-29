# Méthodologie et Concepts Clés

Ce projet repose sur des concepts avancés de Vision par Ordinateur (Computer Vision). Voici une explication des méthodes employées.

## 1. Réseaux de Neurones Convolutifs (CNN)
Les CNN sont la référence pour l'analyse d'images. 

Ils fonctionnent comme l'œil humain :
- Couches de Convolution : Scannent l'image pour détecter des traits (lignes, courbes), puis des formes (oreilles, museaux).
- Pooling : Réduit la taille de l'image pour garder l'essentiel et réduire les calculs.
- Couches Denses (Fully Connected) : Prennent ces caractéristiques et décident de la race finale.

## 2. Transfer Learning (Apprentissage par Transfert)

Entraîner un CNN à partir de zéro demande des millions d'images. Pour ce projet, nous utilisons le Transfer Learning.
- Le principe : On prend un modèle (ex: MobileNetV2) déjà entraîné sur ImageNet (14 millions d'images).
- Feature Extraction : On "gèle" le corps du modèle pour conserver sa capacité à "voir".
- Fine-Tuning : On remplace la dernière couche (la tête) par la nôtre (120 neurones pour nos 120 races) et on ré-entraîne légèrement certaines couches pour spécialiser le modèle aux chiens.

## 3. Data Augmentation

Pour éviter le **Surapprentissage (Overfitting)** (quand le modèle apprend par cœur), nous générons artificiellement de nouvelles images à chaque époque d'entraînement :

- Rotation aléatoire (jusqu'à 40°).
- Zoom.
- Miroir horizontal (Flip).

Cela force le modèle à reconnaître un chien même s'il est à l'envers ou zoomé.

## 4. Callbacks et Optimisation

Pour un entraînement optimal, nous utilisons des "surveillants" (Callbacks) :
- ModelCheckpoint : Sauvegarde uniquement la meilleure version du modèle.
- EarlyStopping : Arrête l'entraînement si le modèle ne progresse plus (évite de perdre du temps).
- ReduceLROnPlateau : Réduit la vitesse d'apprentissage (Learning Rate) quand la courbe de perte stagne, permettant d'atteindre le minimum global de l'erreur.