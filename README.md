# Spam Email Detection System Using Naive Bayes

A comprehensive machine learning system for detecting spam emails using Naive Bayes classification with text preprocessing and TF-IDF feature extraction.

## Features

- **Text Preprocessing**: Lowercasing, punctuation removal, tokenization, and stop-word removal
- **Feature Extraction**: TF-IDF vectorization for converting text to numerical features
- **Naive Bayes Classifier**: Probabilistic classification algorithm optimized for text data
- **Web Interface**: User-friendly Flask-based web application
- **Model Persistence**: Save and load trained models for reuse
- **Performance Metrics**: Accuracy, precision, recall, and F1-score evaluation

## System Requirements

### Hardware
- Processor: Basic dual-core processor
- RAM: 4 GB minimum
- Storage: 500 MB free space

### Software
- Operating System: Windows / Linux / macOS
- Programming Language: Python 3.7+
- Libraries: See requirements.txt

## Installation

1. Clone or download the project files
2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

Run the main spam detector script:

```bash
python spam_detector.py
```

This will:
- Train the model using sample data
- Test with sample emails
- Save the trained model

### Web Interface

Start the Flask web application:

```bash
python app.py
```

Then open your browser and navigate to:
```
http://localhost:5000
```

## Project Structure

```
spam-detection-system/
|-- spam_detector.py      # Main spam detection class and logic
|-- app.py               # Flask web application
|-- requirements.txt     # Python dependencies
|-- templates/
|   |-- index.html      # Web interface template
|-- spam_model.pkl      # Trained model (auto-generated)
|-- vectorizer.pkl      # TF-IDF vectorizer (auto-generated)
```

## API Endpoints

- `GET /` - Home page with email analysis form
- `POST /predict` - Analyze email text for spam detection
- `POST /retrain` - Retrain the model
- `GET /health` - Health check endpoint

## Algorithm Details

### Naive Bayes Classifier
The system uses Multinomial Naive Bayes, which is particularly effective for text classification tasks. It works based on Bayes' theorem with the "naive" assumption of conditional independence between features.

### Text Preprocessing Pipeline
1. Convert text to lowercase
2. Remove URLs and email addresses
3. Remove punctuation and numbers
4. Tokenize text
5. Remove stop words
6. Filter short words

### Feature Extraction
Uses TF-IDF (Term Frequency-Inverse Document Frequency) to convert text into numerical features:
- Maximum features: 5000
- English stop words removal
- Term frequency weighting

## Performance Metrics

The system evaluates model performance using:
- **Accuracy**: Overall correct predictions
- **Precision**: True positive rate for spam detection
- **Recall**: Ability to detect all spam emails
- **F1-Score**: Harmonic mean of precision and recall

## Sample Results

### Spam Email Example
```
Input: "Congratulations! You've won a $1,000,000 lottery prize. Click here to claim now!"
Prediction: SPAM
Confidence: 98.5%
Spam Probability: 98.5%
Legitimate Probability: 1.5%
```

### Legitimate Email Example
```
Input: "Meeting scheduled for tomorrow at 10 AM. Please confirm your attendance."
Prediction: HAM
Confidence: 96.2%
Spam Probability: 3.8%
Legitimate Probability: 96.2%
```

## Future Enhancements

- Integration with real email clients
- SMS spam detection
- Multi-class classification (promotions, social, updates)
- Advanced models (SVM, deep learning)
- Real-time email filtering
- Custom dataset training

## Academic Relevance

This project aligns with text mining course syllabus topics:
- Text classification techniques
- Probabilistic classifiers
- Naive Bayes implementation
- Feature selection and extraction
- Content-based spam detection

## Troubleshooting

### Common Issues

1. **NLTK Data Missing**: The script automatically downloads required NLTK data
2. **Model Not Found**: The system trains a new model if none exists
3. **Memory Issues**: Reduce `max_features` in TF-IDF vectorizer for large datasets

### Error Messages

- "Model is not trained yet": Run the training process first
- "Empty text after preprocessing": Check input email content
- "Unable to process the email": Verify input format and content

## License

This project is for educational purposes and academic demonstration.

## Author

**Sane Vinay Kumar Reddy**
Reg.No: 21MIC0133
