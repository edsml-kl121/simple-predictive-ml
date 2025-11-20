import pandas as pd
import joblib
import numpy as np

# Load and use the model for predictions
def load_and_predict():
    # Load the model and label encoder
    model = joblib.load('model.pkl')
    le = joblib.load('label_encoder.pkl')
    
    print("Model and label encoder loaded successfully!")
    
    # Create custom example data for predictions
    # Features: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]
    example_data = {
        'Type': ['M', 'L', 'H', 'L', 'L', 'H', 'M', 'L', 'H'],
        'Air temperature [K]': [298.1, 298.8, 298.0, 298.4, 298.3, 298.2, 298.0, 298.1, 298.2],
        'Process temperature [K]': [308.6, 308.9, 308.5, 308.2, 308.1, 308.7, 308.5, 308.6, 308.7],
        'Rotational speed [rpm]': [1500, 1455, 1600, 1282, 1412, 1400, 1500, 1480, 1520],
        'Torque [Nm]': [40.0, 41.3, 42.0, 60.7, 52.3, 46.0, 44.0, 42.5, 45.5],
        'Tool wear [min]': [0, 208, 10, 216, 218, 12, 2, 6, 15]
    }
    
    df_example = pd.DataFrame(example_data)
    
    # Encode the Type column using the label encoder
    df_example['Type'] = le.transform(df_example['Type'])
    
    # Make predictions
    predictions = model.predict(df_example)
    
    print("\nPredictions for custom examples:")
    for idx, pred in enumerate(predictions):
        # print(pred)
        status = "No" if pred == 0 else "Yes"
        print(f"Sample {idx + 1}: Maintenance Required = {status}")
    
    return predictions

if __name__ == "__main__":
    print("Loading the model and making predictions...")
    print("="*50)
    load_and_predict()

