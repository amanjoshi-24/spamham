import os
import logging
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
import pandas as pd

app = Flask(__name__)

# Initialize logging
logging.basicConfig(level=logging.INFO)

# Global variables for the model and vectorizer
Classifier = None
Vectorizer = None

def load_and_train_model():
    """Loads the dataset and trains the classifier."""
    global Classifier, Vectorizer
    try:
        data = pd.read_csv('spam.csv', encoding='latin-1')
        train_data = data[:4400]
        
        # Initialize vectorizer and classifier
        Vectorizer = TfidfVectorizer()
        Classifier = OneVsRestClassifier(SVC(kernel='linear', probability=True))
        
        # Train the model
        vectorize_text = Vectorizer.fit_transform(train_data['v2'])
        Classifier.fit(vectorize_text, train_data['v1'])
        logging.info("Model training completed successfully.")
    except Exception as e:
        logging.error(f"Error during model loading/training: {e}")
        raise RuntimeError("Failed to load and train the model.") from e

@app.route('/', methods=['GET'])
def index():
    """Handles the prediction requests."""
    message = request.args.get('message', 'Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030,').strip()
    if not message:
        return jsonify(error="No message provided.", predict="", predict_proba=[])

    try:
        # Vectorize input message
        vectorize_message = Vectorizer.transform([message])
        
        # Predict category and probabilities
        predict = Classifier.predict(vectorize_message)[0]
        predict_proba = Classifier.predict_proba(vectorize_message).tolist()
        return jsonify(message=message, predict=predict, predict_proba=predict_proba, error="")
    except Exception as e:
        logging.error(f"Error during prediction: {e}")
        return jsonify(error=str(e), predict="", predict_proba=[])

if __name__ == '__main__':
    try:
        load_and_train_model()
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port, debug=True, use_reloader=True)
    except Exception as e:
        logging.error(f"Application failed to start: {e}")
