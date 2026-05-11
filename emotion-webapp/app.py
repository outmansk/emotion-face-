"""
Emotion Recognition - Web Interface
Backend Flask qui charge le modèle CNN et expose une API REST
pour prédire les émotions depuis des images uploadées.
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import base64
from io import BytesIO
from PIL import Image
import os
import sys

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB upload

# ============================================================
# CONFIGURATION — Chemins du modèle (ordre de priorité)
# ============================================================
# Calcul du chemin de base (dossier parent de emotion-webapp)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Chemin principal : le .h5 entraîné dans le notebook
MODEL_PATH = os.path.join(BASE_DIR, 'emotion projet jupyter', 'emotion_recognition_model.h5')
# Chemin alternatif : si vous sauvegardez depuis le notebook avec model.save(...)
ALT_MODEL_PATH = os.path.join(BASE_DIR, 'emotion projet jupyter', 'emotion_model.keras')

IMG_SIZE = 48
EMOTIONS = {
    0: {'name': 'Angry',    'emoji': '😠', 'color': '#FF4444', 'label_fr': 'Colère'},
    1: {'name': 'Disgust',  'emoji': '🤮', 'color': '#8B4513', 'label_fr': 'Dégoût'},
    2: {'name': 'Fear',     'emoji': '😨', 'color': '#9B59B6', 'label_fr': 'Peur'},
    3: {'name': 'Happy',    'emoji': '😊', 'color': '#2ECC71', 'label_fr': 'Joie'},
    4: {'name': 'Neutral',  'emoji': '😐', 'color': '#95A5A6', 'label_fr': 'Neutre'},
    5: {'name': 'Sad',      'emoji': '😢', 'color': '#3498DB', 'label_fr': 'Tristesse'},
    6: {'name': 'Surprise', 'emoji': '😲', 'color': '#F39C12', 'label_fr': 'Surprise'},
}

# ============================================================
# Chargement du modèle au démarrage
# ============================================================
model = None

def load_model():
    """Charge le modèle CNN depuis le disque. Essaie MODEL_PATH puis ALT_MODEL_PATH."""
    global model
    try:
        import tensorflow as tf

        # Sélectionner le premier chemin valide
        if os.path.exists(MODEL_PATH):
            path = MODEL_PATH
        elif os.path.exists(ALT_MODEL_PATH):
            path = ALT_MODEL_PATH
        else:
            print("[ATTENTION] Aucun fichier modele trouve.")
            print(f"   Chemin 1 verifie : {MODEL_PATH}")
            print(f"   Chemin 2 verifie : {ALT_MODEL_PATH}")
            print("   -> Dans le notebook, executez : model.save(<chemin ci-dessus>)")
            return False

        model = tf.keras.models.load_model(path)
        print(f"[SUCCES] Modele charge depuis : {path}")
        print(f"   Input shape  : {model.input_shape}")
        print(f"   Output shape : {model.output_shape}")
        return True
    except ImportError:
        print("[ERREUR] TensorFlow non installe — executez : pip install tensorflow")
        return False
    except Exception as e:
        print(f"[ERREUR] Erreur lors du chargement du modele : {e}")
        return False


# ============================================================
# Détection de visage avec OpenCV Haar Cascade
# ============================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def preprocess_image(pil_image):
    """
    Convertit une image PIL en tableau NumPy prêt pour le modèle CNN.
    1. Convertit en niveaux de gris
    2. Détecte les visages (si possible)
    3. Redimensionne à 48x48
    4. Normalise entre 0 et 1
    """
    # Conversion BGR pour OpenCV
    img_array = np.array(pil_image)
    
    # Gestion transparence (RGBA → RGB)
    if img_array.ndim == 3 and img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
    
    # Conversion en niveaux de gris
    if img_array.ndim == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    face_detected = False
    face_region = gray
    
    # Détection de visage
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(30, 30)
    )
    
    if len(faces) > 0:
        # Prendre le visage le plus grand
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces[0]
        # Petit padding autour du visage
        pad = int(0.1 * min(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(gray.shape[1], x + w + pad)
        y2 = min(gray.shape[0], y + h + pad)
        face_region = gray[y1:y2, x1:x2]
        
        # --- AMÉLIORATION : Normalisation de la luminosité et contraste ---
        # Égalisation d'histogramme pour mieux voir les traits (yeux, bouche)
        face_region = cv2.equalizeHist(face_region)
        
        # Réduction du bruit numérique
        face_region = cv2.GaussianBlur(face_region, (3, 3), 0)
        
        face_detected = True
    
    # Redimensionnement à 48x48
    resized = cv2.resize(face_region, (IMG_SIZE, IMG_SIZE))
    
    # Normalisation [0, 255] → [0.0, 1.0]
    normalized = resized.astype('float32') / 255.0
    
    # Ajout des dimensions batch et canal: (1, 48, 48, 1)
    input_tensor = normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)
    
    return input_tensor, face_detected


def predict_emotion(pil_image):
    """Prédit l'émotion et retourne les probabilités pour chaque classe."""
    if model is None:
        return None, "Modèle non chargé"
    
    try:
        input_tensor, face_detected = preprocess_image(pil_image)
        predictions = model.predict(input_tensor, verbose=0)[0]
        
        results = []
        for idx, prob in enumerate(predictions):
            emotion = EMOTIONS[idx]
            results.append({
                'id': idx,
                'name': emotion['name'],
                'label_fr': emotion['label_fr'],
                'emoji': emotion['emoji'],
                'color': emotion['color'],
                'probability': float(prob),
                'percentage': round(float(prob) * 100, 1)
            })
        
        # Tri par probabilité décroissante
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        return results, face_detected
    except Exception as e:
        return None, str(e)


# ============================================================
# Routes Flask
# ============================================================

@app.route('/')
def index():
    """Page principale de l'interface."""
    model_loaded = model is not None
    return render_template('index.html', model_loaded=model_loaded)


@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint pour la prédiction.
    Reçoit une image en base64 ou en multipart/form-data.
    Retourne JSON avec les probabilités par émotion.
    """
    if model is None:
        return jsonify({'error': 'Modèle non chargé. Vérifiez les logs du serveur.'}), 503
    
    try:
        # Récupération de l'image
        if 'image' in request.files:
            file = request.files['image']
            pil_image = Image.open(file.stream)
        elif request.json and 'image_b64' in request.json:
            img_data = base64.b64decode(request.json['image_b64'])
            pil_image = Image.open(BytesIO(img_data))
        else:
            return jsonify({'error': 'Aucune image fournie'}), 400
        
        # Prédiction
        results, face_detected = predict_emotion(pil_image)
        
        if results is None:
            return jsonify({'error': str(face_detected)}), 500
        
        return jsonify({
            'success': True,
            'face_detected': face_detected,
            'emotions': results,
            'top_emotion': results[0]
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/status')
def status():
    """Vérifie l'état du serveur et du modèle."""
    return jsonify({
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'emotions': list(EMOTIONS.values())
    })


# ============================================================
# Démarrage de l'application
# ============================================================
if __name__ == '__main__':
    print("=" * 50)
    print("  [Emotion Recognition Web App]")
    print("=" * 50)
    
    load_model()
    
    print("\n Interface disponible sur: http://localhost:5000")
    print("   Ctrl+C pour arreter\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
