import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_PATH = "classifier.joblib"

app = FastAPI()

# Chargement du modèle au démarrage
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    raise RuntimeError(f"Impossible de charger le modèle : {e}")


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features (dict): Un dictionnaire contenant les caractéristiques.

    Returns:
        dict: Un dictionnaire avec la prédiction du modèle.

    Raises:
        HTTPException: Si une erreur survient pendant la prédiction.
    """
    try:
        df = pd.DataFrame([features])
        prediction = int(model.predict(df)[0])

        if prediction == 0:
            message = "Le client va rester (pas de risque de départ)."
        else:
            message = "Attention : le client risque de quitter l'entreprise."

        return {"prediction": prediction, "message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
