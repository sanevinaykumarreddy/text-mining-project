from flask import Flask, render_template, request, jsonify
from spam_detector import SpamDetector
import os

app = Flask(__name__)

# Initialize the spam detector
detector = SpamDetector()

# Try to load pre-trained model, if not available, train it
if not detector.load_model():
    print("Training new model...")
    detector.train_model()
    detector.save_model()

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle email prediction request"""
    try:
        # Get email text from request
        email_text = request.form.get('email_text', '').strip()
        
        if not email_text:
            return jsonify({
                'error': 'Please enter email text for analysis'
            }), 400
        
        # Make prediction
        result = detector.predict(email_text)
        
        if result is None:
            return jsonify({
                'error': 'Unable to process the email. Please check your input.'
            }), 400
        
        return jsonify({
            'success': True,
            'prediction': result['prediction'],
            'confidence': f"{result['confidence']:.2f}",
            'spam_probability': f"{result['spam_probability']:.2f}",
            'ham_probability': f"{result['ham_probability']:.2f}",
            'email_text': email_text
        })
        
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/retrain', methods=['POST'])
def retrain_model():
    """Retrain the model with new data"""
    try:
        detector.train_model()
        detector.save_model()
        return jsonify({
            'success': True,
            'message': 'Model retrained successfully!'
        })
    except Exception as e:
        return jsonify({
            'error': f'Training failed: {str(e)}'
        }), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_trained': detector.is_trained
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
