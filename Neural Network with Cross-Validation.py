import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier
import pickle

# Load the cleaned data
cleaned_flight_data = pd.read_csv('cleaned_flight.csv')

# Select features and target columns
X = cleaned_flight_data.drop(columns=['ArrDelay', 'DepDelay', 'ReasonForDelay'])
y = cleaned_flight_data[['ReasonForDelay']]  # Only use 'ReasonForDelay' for this example

# Encode categorical variables and scale numerical features
obj_columns = X.select_dtypes(include=['object']).columns
le = LabelEncoder()
encoders = {}

for col in obj_columns:
    X[col] = le.fit_transform(X[col])
    encoders[col] = {
        'encoder': le,
        'mapping': dict(zip(le.classes_, le.transform(le.classes_))),
        'inverse_mapping': {v: k for k, v in dict(zip(le.classes_, le.transform(le.classes_))).items()}
    }

std_scaler = StandardScaler()
num_columns = X.select_dtypes(include=['int64', 'float64']).columns
X[num_columns] = std_scaler.fit_transform(X[num_columns])

# Encode target variable
le_y = LabelEncoder()
y['ReasonForDelay'] = le_y.fit_transform(y['ReasonForDelay'])
encoders['ReasonForDelay'] = {
    'encoder': le_y,
    'mapping': dict(zip(le_y.classes_, le_y.transform(le_y.classes_))),
    'inverse_mapping': {v: k for k, v in dict(zip(le_y.classes_, le_y.transform(le_y.classes_))).items()}
}

# Convert y to a numpy array
y = y['ReasonForDelay'].values

# Define the neural network model
def create_model():
    model = Sequential()
    model.add(tf.keras.Input(shape=(X.shape[1],)))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(len(le_y.classes_), activation='softmax'))

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Create the KerasClassifier wrapper using scikeras
model = KerasClassifier(model=create_model, epochs=50, batch_size=64, verbose=0)

# Define the k-fold cross validator
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# Perform k-fold cross validation
results = cross_val_score(model, X, y, cv=kfold)

# Print the cross validation results
print(f'Cross-validation accuracy: {results.mean() * 100:.2f}% (± {results.std() * 100:.2f}%)')

# Train the final model on the entire dataset
model.fit(X, y)

# Save the final model to a pkl file for server deployment
with open('flight_delay_model.pkl', 'wb') as file:
    pickle.dump(model, file)
