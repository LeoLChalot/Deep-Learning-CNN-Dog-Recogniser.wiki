# Méthodologie et Concepts Clés

Ce projet repose sur des concepts avancés de Vision par Ordinateur (Computer Vision). Voici une explication des méthodes employées.

## 1. Réseaux de Neurones Convolutifs (CNN)
Les CNN sont la référence pour l'analyse d'images. 

Ils fonctionnent comme l'œil humain :
- Couches de Convolution : Scannent l'image pour détecter des traits (lignes, courbes), puis des formes (oreilles, museaux).
- Pooling : Réduit la taille de l'image pour garder l'essentiel et réduire les calculs.
- Couches Denses (Fully Connected) : Prennent ces caractéristiques et décident de la race finale.

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, GlobalAveragePooling2D, BatchNormalization, Activation

N_CLASSES = len(train_generator.class_indices)
INPUT_SHAPE = (224, 224, 3)
METRICS = ['accuracy']
LOSS = 'categorical_crossentropy'
OPTIMIZER = 'adam'

def build_advanced_model(input_shape, n_classes):
    inputs = layers.Input(shape=input_shape)

    # --- BLOC SQUEEZE-EXCITATION (Attention) ---
    def se_block(x_se, filters, ratio=16):
        # Réduit l'image à 1x1 pixel par canal (moyenne générale)
        se = layers.GlobalAveragePooling2D()(x_se)
        # Compression
        se = layers.Dense(filters // ratio, activation='relu', use_bias=False)(se)
        # Étirement et application de sigmoid (poids entre 0 et 1)
        se = layers.Dense(filters, activation='sigmoid', use_bias=False)(se)
        # Canaux d'origine * poids
        return layers.Multiply()([x_se, se])

    # --- BLOC RÉSIDUEL COMPLET ---
    def res_conv_block(x_res, filters, stride=1):
        shortcut = x_res
        # 1. Gestion du raccourci (Shortcut)
        if stride > 1 or x_res.shape[-1] != filters:
            shortcut = layers.Conv2D(
                filters,
                (1, 1),
                strides=stride,
                use_bias=False,
                kernel_regularizer=regularizers.l2(1e-4))(x_res)

            shortcut = layers.BatchNormalization()(shortcut)

        # 2. Branche principale (Convolution A)
        x_res = layers.Conv2D(
            filters,
            (3, 3),
            strides=stride,
            padding='same',
            use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4))(x_res)

        x_res = layers.BatchNormalization()(x_res)
        x_res = layers.Activation('swish')(x_res)
        # 3. Branche principale (Convolution B)
        x_res = layers.Conv2D(
            filters,
            (3, 3),
            padding='same',
            use_bias=False,
            kernel_regularizer=regularizers.l2(1e-4))(x_res)

        x_res = layers.BatchNormalization()(x_res)
        # 4. Intégration de l'Attention (SE Block)
        x_res = se_block(x_res, filters)
        # 5. Skip Connection
        x_res = layers.Add()([x_res, shortcut])
        x_res = layers.Activation('swish')(x_res) # Activation finale du bloc

        return x_res

    # --- DÉBUT DE L'ARCHITECTURE ---
    # Convolution initiale
    x = layers.Conv2D(32, (3, 3), strides=1, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('swish')(x)

    # --- EMPILEMENT DES BLOCS ---
    x = res_conv_block(x, 64, stride=2)   # Réduit la taille /2
    x = res_conv_block(x, 64, stride=1)   # Garde la taille (plus de profondeur)

    x = res_conv_block(x, 128, stride=2)
    x = res_conv_block(x, 128, stride=1)

    x = res_conv_block(x, 256, stride=2)
    x = res_conv_block(x, 256, stride=1)

    x = res_conv_block(x, 512, stride=2)
    x = res_conv_block(x, 512, stride=1)

    # --- TÊTE DU RÉSEAU ---
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(
        n_classes,
        activation='softmax'
    )(x)
    return models.Model(inputs, outputs)

# Création
model = build_advanced_model(INPUT_SHAPE, N_CLASSES)
```
## 2. Transfer Learning (Apprentissage par Transfert)

Entraîner un CNN à partir de zéro demande des millions d'images. Pour ce projet, nous utilisons le Transfer Learning.
- Le principe : On prend un modèle (ex: MobileNetV2) déjà entraîné sur ImageNet (14 millions d'images).
- Feature Extraction : On "gèle" le corps du modèle pour conserver sa capacité à "voir".
- Fine-Tuning : On remplace la dernière couche (la tête) par la nôtre (120 neurones pour nos 120 races) et on ré-entraîne légèrement certaines couches pour spécialiser le modèle aux chiens.

```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# "Geler" le modèle de base
base_model.trainable = False

# header de classification
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.2)(x)

predictions = Dense(num_classes, activation='softmax')(x)

# Modèle final
model = Model(inputs=base_model.input, outputs=predictions)
```

## 3. Data Augmentation

Pour éviter le **Surapprentissage (Overfitting)** (quand le modèle apprend par cœur), nous générons artificiellement de nouvelles images à chaque époque d'entraînement :

- Rotation aléatoire (jusqu'à 40°).
- Zoom.
- Miroir horizontal (Flip).

Cela force le modèle à reconnaître un chien même s'il est à l'envers ou zoomé.

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configuration pour l'entraînement avec augmentation de données
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rescale=1. / 255,       # Normalisation des pixels entre 0 et 1
    validation_split=0.2,   # 20% des données serviront à la validation
    rotation_range=40,      # Rotation aléatoire jusqu'à 20 degrés
    width_shift_range=0.2,  # Décalage horizontal
    height_shift_range=0.2, # Décalage vertical
    horizontal_flip=True,   # Rotation mirroir horizontale
    fill_mode="nearest"     # Technique de remplissage des pixel "morts"
)

# Configuration pour la validation
valid_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rescale=1. / 255,
    validation_split=0.2
)
```

## 4. Callbacks et Optimisation

Pour un entraînement optimal, nous utilisons des "surveillants" (Callbacks) :
- ModelCheckpoint : Sauvegarde uniquement la meilleure version du modèle.
- EarlyStopping : Arrête l'entraînement si le modèle ne progresse plus (évite de perdre du temps).
- ReduceLROnPlateau : Réduit la vitesse d'apprentissage (Learning Rate) quand la courbe de perte stagne, permettant d'atteindre le minimum global de l'erreur.

```python
# Callbacks
checkpoint = ModelCheckpoint(f"models/{MODEL_NAME}/checkpoints/{CHECKPOINT_NAME}",
                             monitor='val_accuracy',
                             verbose=1,
                             save_best_only=True,
                             mode='max')

# Stop l'apprentissage
early_stop = EarlyStopping(monitor='val_loss',
                           patience=5,
                           restore_best_weights=True)

callbacks_list = [checkpoint, early_stop]
```