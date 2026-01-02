import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import numpy as np

# Generate synthetic network traffic data
np.random.seed(42)
n_samples = 1000
n_features = 5
data = np.random.randn(n_samples, n_features)
# Introduce anomalies
anomalies = np.random.choice(n_samples, size=50, replace=False)
data[anomalies] += np.random.randn(50, n_features) * 3

df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(n_features)])

# Train model
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(df)

# Save model
joblib.dump(model, 'anomaly_detection_model.pkl')
print("Anomaly detection model trained and saved.")
