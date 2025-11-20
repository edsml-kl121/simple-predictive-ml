import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

def main():
    # Load the dataset
    try:
        df = pd.read_csv('predictive_maintenance.csv')
    except FileNotFoundError:
        print("Error: 'predictive_maintenance.csv' not found.")
        return

    # Preprocessing
    # Drop irrelevant columns
    # UDI and Product ID are identifiers. Failure Type is the specific failure, 
    # but Target is the binary indicator we likely want for a simple model.
    # If we keep Failure Type, it leaks the Target (since No Failure implies Target=0).
    df = df.drop(['UDI', 'Product ID', 'Failure Type'], axis=1)

    # Encode categorical 'Type' column
    le = LabelEncoder()
    df['Type'] = le.fit_transform(df['Type'])

    # Define features (X) and target (y)
    X = df.drop('Target', axis=1)
    y = df['Target']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    print("Training the model...")
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save the model and label encoder
    joblib.dump(model, 'model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("\nModel and label encoder saved successfully!")

if __name__ == "__main__":
    main()
