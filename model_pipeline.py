# model_pipeline.py

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 1. Prepare the data
def prepare_data(data_filename):
    """
    Load and preprocess the customer churn dataset.
    """

    # Load dataset
    df = pd.read_csv(data_filename)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Encode Gender (Male/Female) into numerical values
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Remove unnecessary columns
    columns_to_drop = ["Surname", "Geography", "RowNumber", "CustomerId"]

    df = df.drop(columns=columns_to_drop)

    # Separate features (X) and target (y)
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    print("Data preparation completed!")

    return X_train, X_test, y_train, y_test


# 2. Train the model
def train_model(X_train, y_train):
    """
    Train a Random Forest classification model.
    """

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    print("Model training completed!")

    return model


# 3. Evaluate the model
def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model using accuracy, classification report
    and confusion matrix.
    """

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:", accuracy * 100, "%")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    matrix = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(matrix)

    return accuracy, matrix


# 4. Save the trained model
def save_model(model, filename="classifier.joblib"):
    """
    Save the trained model using joblib.
    """

    joblib.dump(model, filename)

    print("Model saved successfully:", filename)


# 5. Load a saved model
def load_model(filename="classifier.joblib"):
    """
    Load a previously saved model.
    """

    model = joblib.load(filename)

    print("Model loaded successfully!")

    return model
