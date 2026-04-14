import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import pickle
import os

class SpamDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = MultinomialNB()
        self.is_trained = False
        
        # Download NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
    
    def preprocess_text(self, text):
        """Preprocess email text for classification"""
        if isinstance(text, str):
            # Convert to lowercase
            text = text.lower()
            
            # Remove URLs
            text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
            
            # Remove email addresses
            text = re.sub(r'\S+@\S+', '', text)
            
            # Remove punctuation and numbers
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Tokenization and stop word removal
            stop_words = set(stopwords.words('english'))
            tokens = word_tokenize(text)
            tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
            
            return ' '.join(tokens)
        return ""
    
    def create_sample_dataset(self):
        """Create a sample dataset for demonstration"""
        sample_data = {
            'text': [
                "Congratulations! You've won a $1,000,000 lottery prize. Click here to claim now!",
                "URGENT: Your account has been suspended. Please verify your information immediately.",
                "Free Viagra pills! Limited time offer. Order now and get 50% discount!",
                "Meeting scheduled for tomorrow at 10 AM. Please confirm your attendance.",
                "Your monthly bank statement is now available for download.",
                "WINNER! You have been selected for a free iPhone 14. Claim your prize today!",
                "Dear customer, your order #12345 has been shipped and will arrive in 3 days.",
                "Breaking news: Stock market hits record high. Invest now for huge returns!",
                "Team lunch tomorrow at 12:30 PM. Please RSVP by today evening.",
                "Exclusive deal: 90% off on all products. Limited stock available!",
                "Project deadline extended to next Friday. Please update your schedules.",
                "You have received a package delivery notification. Track your shipment here.",
                "Make $5000 per week working from home. No experience required!",
                "Doctor appointment confirmed for Monday at 2:30 PM.",
                "Last chance to buy Bitcoin at lowest price. Don't miss this opportunity!",
                "Family reunion planned for next month. Please share your availability.",
                "Your subscription will expire soon. Renew now to continue service.",
                "Important security update required. Please update your password immediately.",
                "Birthday party invitation for Saturday. Hope you can join us!",
                "Get rich quick scheme revealed. Start earning money today!"
            ],
            'label': [
                'spam', 'spam', 'spam', 'ham', 'ham',
                'spam', 'ham', 'spam', 'ham', 'spam',
                'ham', 'ham', 'spam', 'ham', 'spam',
                'ham', 'spam', 'spam', 'ham', 'spam'
            ]
        }
        
        df = pd.DataFrame(sample_data)
        return df
    
    def train_model(self, dataset_path=None):
        """Train the spam detection model"""
        if dataset_path and os.path.exists(dataset_path):
            df = pd.read_csv(dataset_path)
        else:
            print("Using sample dataset for demonstration...")
            df = self.create_sample_dataset()
        
        # Preprocess text
        df['processed_text'] = df['text'].apply(self.preprocess_text)
        
        # Remove empty texts
        df = df[df['processed_text'].str.len() > 0]
        
        # Prepare features and labels
        X = df['processed_text']
        y = df['label'].map({'ham': 0, 'spam': 1})
        
        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Feature extraction
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Train model
        self.model.fit(X_train_tfidf, y_train)
        self.is_trained = True
        
        # Evaluate model
        y_pred = self.model.predict(X_test_tfidf)
        
        print("Model Training Complete!")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall: {recall_score(y_test, y_pred):.4f}")
        print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        
        return X_test_tfidf, y_test, y_pred
    
    def predict(self, email_text):
        """Predict if an email is spam or ham"""
        if not self.is_trained:
            print("Model is not trained yet. Please train the model first.")
            return None
        
        # Preprocess input text
        processed_text = self.preprocess_text(email_text)
        
        if not processed_text:
            print("Empty text after preprocessing. Please provide valid email content.")
            return None
        
        # Transform text using trained vectorizer
        text_vector = self.vectorizer.transform([processed_text])
        
        # Make prediction
        prediction = self.model.predict(text_vector)[0]
        probability = self.model.predict_proba(text_vector)[0]
        
        result = {
            'prediction': 'spam' if prediction == 1 else 'ham',
            'confidence': max(probability) * 100,
            'spam_probability': probability[1] * 100,
            'ham_probability': probability[0] * 100
        }
        
        return result
    
    def save_model(self, model_path='spam_model.pkl', vectorizer_path='vectorizer.pkl'):
        """Save the trained model and vectorizer"""
        if not self.is_trained:
            print("Model is not trained yet. Please train the model first.")
            return
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print(f"Model saved to {model_path}")
        print(f"Vectorizer saved to {vectorizer_path}")
    
    def load_model(self, model_path='spam_model.pkl', vectorizer_path='vectorizer.pkl'):
        """Load a pre-trained model and vectorizer"""
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            self.is_trained = True
            print("Model loaded successfully!")
            return True
        else:
            print("Model files not found. Please train the model first.")
            return False

def main():
    """Main function to demonstrate the spam detector"""
    detector = SpamDetector()
    
    print("=== Spam Email Detection System ===")
    print("\n1. Training the model...")
    detector.train_model()
    
    print("\n2. Testing with sample emails...")
    test_emails = [
        "Congratulations! You've won a free vacation to Hawaii. Click here to claim your prize!",
        "Meeting reminder: Tomorrow at 2 PM in conference room B.",
        "Limited time offer: Get 80% discount on all products. Buy now!",
        "Your package has been shipped. Track your delivery with the provided tracking number."
    ]
    
    for i, email in enumerate(test_emails, 1):
        print(f"\nTest Email {i}:")
        print(f"Text: {email}")
        result = detector.predict(email)
        if result:
            print(f"Prediction: {result['prediction'].upper()}")
            print(f"Confidence: {result['confidence']:.2f}%")
            print(f"Spam Probability: {result['spam_probability']:.2f}%")
    
    print("\n3. Saving the model...")
    detector.save_model()
    
    print("\n=== System Ready for Use ===")

if __name__ == "__main__":
    main()
