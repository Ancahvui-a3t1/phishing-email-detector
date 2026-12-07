
# Phishing Email Detection Using Machine Learning

## Project Overview

This project detects potentially phishing emails using
Machine Learning techniques implemented with Python
and Scikit-learn.

The model analyses email text, suspicious keywords
and URL-related features to classify emails as
Phishing or Safe.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Features

- Email text preprocessing
- TF-IDF feature extraction
- URL feature analysis
- Logistic Regression classification
- Accuracy calculation
- Confusion matrix visualization
- Interactive Streamlit interface

## Project Structure

phishing-email-detector/
- app.py
- train_model.py
- preprocessing.py
- feature_extraction.py
- evaluate_model.py
- dataset/
- models/
- requirements.txt
- README.md

## How to Run

1. Install the required libraries:

   pip install -r requirements.txt

2. Train the model:

   python train_model.py

3. Evaluate the model:

   python evaluate_model.py

4. Start the application:

   streamlit run app.py

## Output

The application classifies an email as:

- Phishing
- Safe

It also displays an estimated phishing probability.

## Disclaimer

This project is developed for educational purposes.
Predictions are not a guarantee of email safety.
