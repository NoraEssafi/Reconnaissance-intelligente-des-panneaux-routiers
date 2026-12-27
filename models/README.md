# Poids des modèles

L’application charge les checkpoints Keras déjà entraînés depuis les emplacements configurés dans `config/models.json` :

- `models/CNN_GTSRB.keras`
- `models/resnet50_gtsrb.keras`
- `models/mobilenetv3_gtsrb.keras`
- `models/ViT_GTSRB.keras`

Les quatre fichiers sont présents dans ce dossier. Si vous les déplacez ou les renommez, mettez à jour les chemins correspondants dans `config/models.json`.
