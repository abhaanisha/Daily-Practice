
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# Load the dataset
try:
    dataset = pd.read_csv('petrol_consumption.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: petrol_consumption.csv not found.")
    exit()

# Display first few rows
print(dataset.head())

# Prepare the data
# Attributes (Independent variables)
X = dataset[['Petrol_tax', 'Average_income', 'Paved_Highways', 'Population_Driver_licence(%)']]
# Labels (Dependent variable)
y = dataset['Petrol_Consumption']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Train the algorithm
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Retrieve the intercept and slope coefficients
print(f"\nIntercept: {regressor.intercept_}")
coeff_df = pd.DataFrame(regressor.coef_, X.columns, columns=['Coefficient'])
print("\nCoefficients:")
print(coeff_df)

# Make predictions
y_pred = regressor.predict(X_test)

# Compare actual vs predicted
df_compare = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print("\nActual vs Predicted (First 5):")
print(df_compare.head())

# Evaluate the algorithm
print("\nEvaluation Metrics:")
print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred))
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred))
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))
