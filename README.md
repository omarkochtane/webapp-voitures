# Estimation du prix d'une voiture d'occasion

> Application web Flask qui estime le prix d'une voiture d'occasion avec un modèle XGBoost entraîné sur Google Colab (fichiers `modele_prix_voiture.joblib`, `colonnes_modele.joblib`, `categories.json`), avec formulaire et tableau de bord.

## Technologies

- Python
- Flask
- XGBoost, pandas, NumPy
- joblib
- HTML / CSS (Jinja2)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Lancement

```bash
python app.py
# http://127.0.0.1:5000
```

## Notes

- Ne chargez que des fichiers `.joblib` de confiance (format pickle).

## Données

- Le modèle a été entraîné sur un jeu d'annonces de voitures d'occasion en Tunisie (≈ 2 463 annonces nettoyées), collecté puis préparé dans un notebook Google Colab.
- Les fichiers CSV bruts (annonces collectées) **ne sont pas inclus** dans ce dépôt : seuls le modèle entraîné (`.joblib`), les colonnes du modèle et les catégories sont fournis.

## Auteur

**Omar Kochtane** — ISET Kélibia
