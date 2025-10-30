from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf

# Charger le modèle entraîné
model = tf.keras.models.load_model("iris_ann_model.h5")

# Initialiser l'application Flask
app = Flask("Iris API")

@app.route("/")
def home():
    return "✅ API Iris est opérationnelle"

@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"message": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Exemple de JSON attendu : {"features": [5.1, 3.5, 1.4, 0.2]}
    features = data.get("features", None)
    if features is None:
        return jsonify({"error": "Aucune donnée 'features' reçue"}), 400

    # Conversion en tableau NumPy et mise en forme pour le modèle
    features = np.array(features).reshape(1, -1)

    # Prédiction du modèle
    prediction = model.predict(features)
    predicted_class = int(np.argmax(prediction, axis=1)[0])

    return jsonify({"predicted_class": predicted_class})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
