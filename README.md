# Teachable Machine Python Environment

Eine Python-Umgebung zur Verwendung von Google Teachable Machine Modellen mit TensorFlow/Keras.

## 📋 Voraussetzungen

- Python 3.8 oder höher
- pip (Python Package Manager)

## 🚀 Installation

### 1. Repository klonen
```bash
git clone https://github.com/hanshubertusjoel-source/test.git
cd test
```

### 2. Dependencies installieren
```bash
pip install -r requirements.txt
```

### 3. Teachable Machine Modell exportieren

1. Gehe zu [https://teachablemachine.withgoogle.com/](https://teachablemachine.withgoogle.com/)
2. Öffne dein Modell (oder nutze: https://teachablemachine.withgoogle.com/models/Fzv9IaOY7/)
3. Klicke auf **Export Model** (oben rechts)
4. Wähle **TensorFlow → Keras** aus
5. Klicke **Download my model**
6. Entpacke die `.zip` Datei in den Projektordner

Nach dem Entpacken solltest du diese Dateien haben:
```
keras_model.h5      (das trainierte Modell)
labels.txt          (die Klassennamen)
```

## 📖 Verwendung

### Option 1: Einzelne Bilder klassifizieren

```bash
python main.py
```

Bearbeite `main.py` und ersetze `"test_image.jpg"` mit deinem Bild:

```python
result = classifier.predict("path/to/your/image.jpg")
print(f"Klasse: {result['predicted_class']}")
print(f"Konfidenz: {result['confidence']:.2%}")
```

### Option 2: Echtzeit-Klassifizierung mit Webcam

```bash
python webcam.py
```

**Tastenkombinationen:**
- `q` - Beenden
- `s` - Screenshot speichern

### Option 3: Mehrere Bilder gleichzeitig

```python
from main import TeachableMachineClassifier

classifier = TeachableMachineClassifier()
results = classifier.predict_batch("path/to/image/directory")

for result in results:
    print(f"{result['image_path']}: {result['predicted_class']} ({result['confidence']:.2%})")
```

## 📁 Projektstruktur

```
test/
├── keras_model.h5          # Trainiertes Modell (nach Export)
├── labels.txt              # Klassennamen (nach Export)
├── requirements.txt        # Python Dependencies
├── main.py                 # Hauptmodul für Bildklassifizierung
├── webcam.py               # Webcam Echtzeit-Klassifizierung
├── README.md               # Diese Datei
└── test_images/            # (Optional) Testbilder
```

## 🎯 Beispiel: Eigenes Skript

```python
from main import TeachableMachineClassifier

# Classifier initialisieren
classifier = TeachableMachineClassifier(
    model_path="keras_model.h5",
    labels_path="labels.txt"
)

# Single image
result = classifier.predict("image.jpg")
print(f"Vorhergesagt: {result['predicted_class']}")
print(f"Konfidenz: {result['confidence']:.2%}")
print(f"Alle Ergebnisse: {result['all_scores']}")

# Multiple images
results = classifier.predict_batch("test_images/")
```

## 🔧 Troubleshooting

### Error: "Model file not found"
- Stelle sicher, dass `keras_model.h5` und `labels.txt` im Projektordner sind
- Überprüfe die Dateipfade in deinem Skript

### Error: "Failed to read webcam"
- Überprüfe die Webcam-Verbindung
- Versuche `camera_index=1` statt `0` in `webcam.py`
- Stelle sicher, dass keine andere Anwendung die Webcam nutzt

### Langsame Vorhersagen
- Die erste Vorhersage kann länger dauern (Model Loading)
- Webcam-Version: Vorhersagen nur jeden 3. Frame für bessere Performance

## 📚 Weitere Ressourcen

- [Teachable Machine Dokumentation](https://teachablemachine.withgoogle.com/)
- [TensorFlow/Keras Dokumentation](https://www.tensorflow.org/)
- [OpenCV Dokumentation](https://docs.opencv.org/)

## 📝 Lizenz

Dieses Projekt steht unter der MIT-Lizenz.

## 💡 Tipps

- Für beste Ergebnisse: Trainiere dein Teachable Machine Modell mit vielen Beispielen jeder Klasse
- Nutze verschiedene Lichtsituationen beim Training
- Experimentiere mit den Hyperparametern im Teachable Machine Interface