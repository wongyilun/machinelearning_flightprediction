import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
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

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build a neural network model
model = Sequential()
model.add(tf.keras.Input(shape=(X_train.shape[1],)))
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dense(len(le_y.classes_), activation='softmax'))

# Compile the model
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=50, batch_size=64, validation_split=0.2, verbose=1)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f'Accuracy: {accuracy * 100:.2f}%')

# Make predictions
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Save the model to a pkl file for server deployment
with open('flight_delay_model.pkl', 'wb') as file:
    pickle.dump(model, file)

# Define a function to decode the encoded values back to original
def decode_category(col, encoded_value):
    return encoders[col]['inverse_mapping'].get(encoded_value, None)

df_result = pd.DataFrame({
    'Actual_ReasonForDelay': [decode_category('ReasonForDelay', row) for row in y_test],
    'Predicted_ReasonForDelay': [decode_category('ReasonForDelay', row) for row in y_pred_classes]
})

print(df_result.head())
