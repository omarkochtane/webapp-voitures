"""
API Flask + interface web pour la prédiction des prix des voitures d'occasion en Tunisie.

Fichiers requis dans le même dossier que ce script (à copier depuis les téléchargements Colab) :
  - modele_prix_voiture.json     (le modèle XGBoost entraîné, format natif XGBoost - plus robuste
                                   au transfert entre machines que l'ancien .joblib)
  - colonnes_modele.joblib       (la liste ordonnée des 139 colonnes utilisées à l'entraînement)
  - categories.json              (les catégories possibles pour les champs texte + les bornes min/max)

Lancer avec :  python app.py
Puis ouvrir :  http://127.0.0.1:5000
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from xgboost import XGBRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# --- Chargement du modèle et des métadonnées au démarrage ---
model = XGBRegressor()
model.load_model(os.path.join(BASE_DIR, "modele_prix_voiture.json"))
model_columns = joblib.load(os.path.join(BASE_DIR, "colonnes_modele.joblib"))

with open(os.path.join(BASE_DIR, "categories.json"), "r", encoding="utf-8") as f:
    categories = json.load(f)

CAT_COLS = ["Marque", "modele_group", "Carburant", "Boite", "Etat du véhicule", "Type de carrosserie"]
NUM_COLS = ["age", "kilometrage", "km_par_an", "puissance_fiscale", "cylindree"]

CURRENT_YEAR = 2026  # année de référence utilisée à l'entraînement pour calculer l'âge
MAE = 9491.0  # marge d'erreur mesurée sur le jeu de test (MAE du modèle XGBoost tuné)

# --- Statistiques du dataset nettoyé (2463 annonces), calculées dans Colab lors de l'EDA ---
# Figées ici car le dataset lui-même n'est pas rechargé par l'app (seul le modèle l'est).
DASHBOARD_STATS = {
    "n_annonces": 2463,
    "prix": {"mean": 38726, "median": 35000, "std": 21626, "min": 1000, "max": 103000},
    "marques": [
        {"nom": "Peugeot", "count": 290}, {"nom": "Volkswagen", "count": 286},
        {"nom": "Renault", "count": 198}, {"nom": "Citroen", "count": 174},
        {"nom": "Kia", "count": 174}, {"nom": "Mercedes-Benz", "count": 123},
        {"nom": "Ford", "count": 110}, {"nom": "Hyundai", "count": 100},
        {"nom": "Fiat", "count": 95}, {"nom": "BMW", "count": 90},
    ],
    "carburant": [
        {"nom": "Essence", "count": 1719}, {"nom": "Diesel", "count": 594},
        {"nom": "Hybride essence", "count": 49}, {"nom": "Électrique", "count": 2},
    ],
    "boite": [
        {"nom": "Manuelle", "count": 1700}, {"nom": "Automatique", "count": 698},
    ],
    "correlations_prix": [
        {"feature": "Année", "corr": 0.49},
        {"feature": "Puissance fiscale", "corr": 0.29},
        {"feature": "Kilométrage", "corr": -0.15},
        {"feature": "Cylindrée", "corr": 0.02},
    ],
    "modeles_resultats": [
        {"nom": "Baseline (médiane)", "mae": 17549, "rmse": 21981, "r2": -0.01},
        {"nom": "Régression linéaire", "mae": 11252, "rmse": 16905, "r2": 0.403},
        {"nom": "Ridge", "mae": 11021, "rmse": 16547, "r2": 0.428},
        {"nom": "Random Forest", "mae": 10390, "rmse": 16673, "r2": 0.419},
        {"nom": "XGBoost (défaut)", "mae": 9527, "rmse": 15217, "r2": 0.516},
        {"nom": "XGBoost tuné (FINAL)", "mae": 9491, "rmse": 15278, "r2": 0.512},
    ],
}


def construire_features(payload):
    """Transforme les champs du formulaire en un vecteur de features aligné sur model_columns."""
    annee = float(payload["annee"])
    kilometrage = float(payload["kilometrage"])
    puissance_fiscale = float(payload["puissance_fiscale"])
    cylindree = float(payload["cylindree"])

    age = max(CURRENT_YEAR - annee, 0)
    km_par_an = kilometrage / max(age, 1)

    row = {
        "Marque": payload["marque"],
        "modele_group": payload.get("modele") or "Autre",
        "Carburant": payload["carburant"],
        "Boite": payload["boite"],
        "Etat du véhicule": payload["etat"],
        "Type de carrosserie": payload["carrosserie"],
        "age": age,
        "kilometrage": kilometrage,
        "km_par_an": km_par_an,
        "puissance_fiscale": puissance_fiscale,
        "cylindree": cylindree,
    }

    df_row = pd.DataFrame([row])
    df_dummies = pd.get_dummies(df_row, columns=CAT_COLS)

    # Réaligne sur les colonnes vues à l'entraînement (colonnes manquantes -> 0)
    df_final = df_dummies.reindex(columns=model_columns, fill_value=0)
    return df_final


def top_features_influence(X_row, top_n=6):
    """Approxime l'influence de chaque feature pour CETTE prédiction précise.

    Combine l'importance globale du modèle (model.feature_importances_) avec la
    valeur réelle de la ligne (normalisée), pour donner un classement simple
    des facteurs qui pèsent le plus sur le prix estimé de cette annonce.
    Ce n'est pas du vrai SHAP (pas de dépendance supplémentaire), mais ça donne
    une explication lisible sans rejouer tout le modèle.
    """
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return []

    row_values = X_row.iloc[0].to_numpy(dtype=float)
    score = importances * np.abs(row_values)
    order = np.argsort(score)[::-1][:top_n]

    labels = {
        "age": "Âge du véhicule", "kilometrage": "Kilométrage", "km_par_an": "Km par an",
        "puissance_fiscale": "Puissance fiscale", "cylindree": "Cylindrée",
    }

    resultats = []
    for idx in order:
        if score[idx] <= 0:
            continue
        col = model_columns[idx]
        if col in labels:
            nom = labels[col]
        else:
            # colonne one-hot du type "Marque_Peugeot" -> "Marque : Peugeot"
            for prefix in CAT_COLS:
                if col.startswith(prefix + "_"):
                    nom = f"{prefix} : {col[len(prefix) + 1:]}"
                    break
            else:
                nom = col
        resultats.append({"feature": nom, "poids": round(float(score[idx]), 4)})
    return resultats


@app.route("/")
def index():
    return render_template("index.html", categories=categories)


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", stats=DASHBOARD_STATS)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        X_row = construire_features(payload)
        prix_estime = float(model.predict(X_row)[0])

        fourchette_basse = max(prix_estime - MAE, 0)
        fourchette_haute = prix_estime + MAE

        reponse = {
            "ok": True,
            "prix_estime": round(prix_estime),
            "fourchette_basse": round(fourchette_basse),
            "fourchette_haute": round(fourchette_haute),
            "influences": top_features_influence(X_row),
        }

        # Vérification optionnelle : si l'utilisateur a indiqué un prix d'annonce
        # à comparer (bonus "vérifier une annonce existante")
        prix_annonce = payload.get("prix_annonce")
        if prix_annonce not in (None, "", 0):
            prix_annonce = float(prix_annonce)
            ecart = prix_annonce - prix_estime
            ecart_pct = (ecart / prix_estime) * 100 if prix_estime else 0

            if prix_annonce < fourchette_basse:
                verdict = "bas"
                message = "Le prix affiché est plus bas que l'estimation du modèle : bonne affaire potentielle (ou vérifier l'état réel du véhicule)."
            elif prix_annonce > fourchette_haute:
                verdict = "eleve"
                message = "Le prix affiché est plus élevé que l'estimation du modèle : il y a probablement une marge de négociation."
            else:
                verdict = "correct"
                message = "Le prix affiché correspond à la fourchette estimée par le modèle : prix cohérent avec le marché."

            reponse["verification"] = {
                "prix_annonce": round(prix_annonce),
                "ecart": round(ecart),
                "ecart_pct": round(ecart_pct, 1),
                "verdict": verdict,
                "message": message,
            }

        return jsonify(reponse)
    except Exception as exc:  # noqa: BLE001 - on renvoie l'erreur au client pour debug
        return jsonify({"ok": False, "erreur": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
