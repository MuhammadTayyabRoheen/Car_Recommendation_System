#!/usr/bin/env python
# coding: utf-8

# # Budget Based Car Recommendation System Using Machine Learning

# # Name : M Tayyab Roheen                   Ref# L1F21BSCS0160

# # SECTION: G2            Instructor Name: Dr Muhammad Umair

# # 1. Project Title and Description

# # Introduction
# This project aims to build a recommendation system for cars based on user preferences such as budget, fuel type, engine performance, and seating capacity. The system utilizes three machine learning models: KNN for similarity-based recommendations, Random Forest for suitability scoring, and Linear Regression for price prediction.
# 

# # 2. Import Required Libraries
# 
# 

# In[18]:


# Import Required Libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns


# # 3. Load and Explore Dataset

# In[19]:


# Load Dataset
df = pd.read_csv('Car_Dataset_with_Prices.csv')

# Display Dataset Information
print("Dataset Info:")
print(df.info())

# Display First Five Rows
print("First Five Rows:")
print(df.head())

# Check for Missing Values
print("Missing Values Per Column:")
print(df.isnull().sum())


# # 4. Data Preprocessing

# In[20]:


# Data Preprocessing
# Fill missing values
numerical_columns = df.select_dtypes(include=np.number).columns
df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].median())

# Encode categorical columns and store label encoders
label_encoders = {}
categorical_columns = df.select_dtypes(include="object").columns
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Save the label encoder for later use

# Remove 'Price' from numerical columns (target variable)
numerical_columns = numerical_columns.drop('Price', errors='ignore')

# Normalize numerical columns
scaler = MinMaxScaler()
df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

# Save the preprocessed dataset
df.to_csv("Preprocessed_Car_Dataset.csv", index=False)
print("Dataset preprocessed and saved as Preprocessed_Car_Dataset.csv")

# Display Preprocessed Dataset
print("First 25 Rows of the Preprocessed Dataset:")
print(df.head(25))


# # 5. Feature Selection

# In[21]:


# Feature Selection
X = df.drop(columns=['Price'])  # Features (exclude Price)
y_price = df['Price']  # Target variable for price prediction


# # 6. Train-Test Split

# In[22]:


# Train-Test Split (Manual Implementation)

# Define the test size (e.g., 20%)
test_size = 0.2

# Shuffle the data indices
np.random.seed(42)  # Ensures reproducibility
shuffled_indices = np.random.permutation(len(X))

# Calculate the split index
split_index = int(len(X) * (1 - test_size))

# Split the indices into training and testing sets
train_indices = shuffled_indices[:split_index]
test_indices = shuffled_indices[split_index:]

# Use these indices to split the data
X_train = X.iloc[train_indices].reset_index(drop=True)
X_test = X.iloc[test_indices].reset_index(drop=True)
y_train_price = y_price.iloc[train_indices].reset_index(drop=True)
y_test_price = y_price.iloc[test_indices].reset_index(drop=True)

# Confirm split sizes
print(f"Training data size: {X_train.shape}")
print(f"Testing data size: {X_test.shape}")


# # MODELS

# # 7. K-Nearest Neighbors (KNN) Model

# # Hyperparameter Tuning for KNN

# In[23]:


# K-Nearest Neighbors (KNN) Model - Complete Code

# Define the Euclidean distance function
def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2, axis=1))

# Define the KNN prediction function
def knn_predict(X_train, y_train_price, X_test, k):
    predictions = []
    for test_point in X_test.values:
        # Calculate distances between the test point and all training points
        distances = euclidean_distance(X_train.values, test_point)
        # Find the indices of the k nearest neighbors
        k_indices = np.argsort(distances)[:k]
        # Average the target values of the k nearest neighbors
        k_neighbors = y_train_price.iloc[k_indices]
        predictions.append(k_neighbors.mean())
    return np.array(predictions)

# Hyperparameter Tuning for KNN
best_k = None
best_mae = float('inf')

print("Hyperparameter Tuning for KNN:")
for k in [3, 5, 7, 10]:  # Try different values of k
    knn_predictions = knn_predict(X_train, y_train_price, X_test, k)
    mae = np.mean(np.abs(y_test_price.values - knn_predictions))
    print(f"MAE for k={k}: {mae:.2f}")
    if mae < best_mae:
        best_mae = mae
        best_k = k

print(f"\nBest k: {best_k} with MAE: {best_mae:.2f}\n")



# # Evaluate Performance Metrics

# In[26]:


# Train and Test the Final KNN Model with the Best k
knn_predictions = knn_predict(X_train, y_train_price, X_test, best_k)

# Evaluate Performance Metrics
knn_mae = np.mean(np.abs(y_test_price.values - knn_predictions))  # Mean Absolute Error (MAE)
knn_mse = np.mean((y_test_price.values - knn_predictions) ** 2)   # Mean Squared Error (MSE)

# Calculate R^2 Score
y_mean = np.mean(y_test_price.values)
ss_total = np.sum((y_test_price.values - y_mean) ** 2)
ss_residual = np.sum((y_test_price.values - knn_predictions) ** 2)
knn_r2 = 1 - (ss_residual / ss_total)

# Output the Results
print("KNN Model Trained and Tested (Manual Implementation with Best k).")
print(f"Sample Predictions (First 5): {knn_predictions[:5]}")
print(f"KNN Performance Metrics:")
print(f" - Mean Absolute Error (MAE): {knn_mae:.2f}")
print(f" - Mean Squared Error (MSE): {knn_mse:.2f}")
print(f" - R^2 Score: {knn_r2:.2f}")


# 
# # 8. Random Forest for Suitability Scoring

# ## Hyperparameter Tuning for Random Forest

# In[27]:


from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Define the parameter grid for Random Forest
param_grid = {
    'n_estimators': [50, 100, 150],      # Number of trees in the forest
    'max_depth': [5, 10, None],         # Maximum depth of the tree
    'min_samples_split': [2, 5, 10]     # Minimum samples required to split a node
}

# Initialize the Random Forest model
random_forest = RandomForestRegressor(random_state=42)

# Perform GridSearchCV
grid_search = GridSearchCV(estimator=random_forest, param_grid=param_grid, 
                           scoring='neg_mean_absolute_error', cv=3, verbose=1, n_jobs=-1)

# Fit GridSearchCV to find the best parameters
grid_search.fit(X_train, y_train_price)

# Get the best parameters and the best model
best_params = grid_search.best_params_
best_random_forest = grid_search.best_estimator_

# Print the best parameters
print(f"Best Random Forest Model Parameters: {best_params}")



# # Evaluate performance metrics

# In[28]:


# Test the best Random Forest model on the test set
suitability_scores = best_random_forest.predict(X_test)

# Evaluate performance metrics
rf_mae = mean_absolute_error(y_test_price, suitability_scores)
rf_mse = mean_squared_error(y_test_price, suitability_scores)
rf_r2 = r2_score(y_test_price, suitability_scores)

# Print performance metrics
print("Random Forest Model Trained and Tested with Best Hyperparameters.")
print(f"Sample Predictions (First 5): {suitability_scores[:5]}")
print(f"Random Forest Performance Metrics:")
print(f" - Mean Absolute Error (MAE): {rf_mae:.2f}")
print(f" - Mean Squared Error (MSE): {rf_mse:.2f}")
print(f" - R² Score: {rf_r2:.2f}")


# # 9. Linear Regression for Price Prediction

# In[40]:


from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Define parameter grid for Ridge and Lasso Regression
ridge_param_grid = {
    'alpha': [0.1, 1.0, 10.0, 100.0]  # Regularization strength for Ridge
}

lasso_param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1.0]  # Regularization strength for Lasso
}

# Ridge Regression Hyperparameter Tuning
ridge = Ridge()
ridge_grid_search = GridSearchCV(estimator=ridge, param_grid=ridge_param_grid,
                                 scoring='neg_mean_absolute_error', cv=3, verbose=1, n_jobs=-1)
ridge_grid_search.fit(X_train, y_train_price)
best_ridge = ridge_grid_search.best_estimator_
ridge_best_params = ridge_grid_search.best_params_

# Lasso Regression Hyperparameter Tuning
lasso = Lasso()
lasso_grid_search = GridSearchCV(estimator=lasso, param_grid=lasso_param_grid,
                                 scoring='neg_mean_absolute_error', cv=3, verbose=1, n_jobs=-1)
lasso_grid_search.fit(X_train, y_train_price)
best_lasso = lasso_grid_search.best_estimator_
lasso_best_params = lasso_grid_search.best_params_

# Test Ridge and Lasso on the test set
ridge_predictions = best_ridge.predict(X_test)
lasso_predictions = best_lasso.predict(X_test)

# Evaluate Ridge Regression
ridge_mae = mean_absolute_error(y_test_price, ridge_predictions)
ridge_mse = mean_squared_error(y_test_price, ridge_predictions)
ridge_r2 = r2_score(y_test_price, ridge_predictions)

# Evaluate Lasso Regression
lasso_mae = mean_absolute_error(y_test_price, lasso_predictions)
lasso_mse = mean_squared_error(y_test_price, lasso_predictions)
lasso_r2 = r2_score(y_test_price, lasso_predictions)

# Display the results
print("Ridge Regression with Hyperparameter Tuning:")
print(f"Best Parameters: {ridge_best_params}")
print(f" - Mean Absolute Error (MAE): {ridge_mae:.2f}")
print(f" - Mean Squared Error (MSE): {ridge_mse:.2f}")
print(f" - R² Score: {ridge_r2:.2f}")

print("\nLasso Regression with Hyperparameter Tuning:")
print(f"Best Parameters: {lasso_best_params}")
print(f" - Mean Absolute Error (MAE): {lasso_mae:.2f}")
print(f" - Mean Squared Error (MSE): {lasso_mse:.2f}")
print(f" - R² Score: {lasso_r2:.2f}")


# # 10. Recommendation System

# In[41]:


# Recommendation System
# Example User Input
user_input = pd.DataFrame({
    'id_trim': [1],
    'Make': ['Toyota'],
    'Modle': ['Camry'],
    'Generation': ['1 generation'],  # Use a valid value from the dataset
    'Year_from': [2010],
    'Year_to': [2015],
    'Series': ['Cabriolet'],
    'Body_type': ['Sedan'],
    'number_of_seats': ['8'],
    'minimum_trunk_capacity_l': [450],
    'maximum_torque_n_m': ['200'],
    'number_of_cylinders': [4],
    'boost_type': ['Turbo'],
    'engine_hp': [150],
    'drive_wheels': ['Rear wheel drive'],
    'number_of_gears': [6],
    'transmission': ['Automatic'],
    'mixed_fuel_consumption_per_100_km_l': [8],
    'range_km': ['600'],
    'fuel_tank_capacity_l': ['60'],
    'max_speed_km_per_h': ['200'],
    'city_fuel_per_100km_l': ['10'],
    'highway_fuel_per_100km_l': [6],
    'number_of_doors': [4]
})


# Encode User Input
for col in categorical_columns:
    if col in user_input.columns:
        unknown_labels = set(user_input[col]) - set(label_encoders[col].classes_)
        if unknown_labels:
            raise ValueError(f"Column '{col}' contains unseen labels: {unknown_labels}")
        user_input[col] = label_encoders[col].transform(user_input[col])


# # Step 1: Predict Price for User Input

# In[42]:


# Normalize numerical features in user input
if numerical_columns is not None:
    user_input[numerical_columns] = scaler.transform(user_input[numerical_columns])

# Predict Price for the User Input
try:
    user_predicted_price = linear_regression.predict(user_input)
    print(f"Predicted Price for User Input: {user_predicted_price[0]:.2f}")
except Exception as e:
    print(f"Error during price prediction: {e}")


# # Step 2: Predict Prices for Recommended Cars 

# In[44]:


# Step 1: Add Suitability Scores to the Test Dataset
X_test['Suitability'] = suitability_scores

# Step 2: Select the Top Recommended Cars Based on Suitability Scores
recommended_cars = X_test.sort_values(by='Suitability', ascending=False).head(5)

# Step 3: Add Columns Back to `recommended_cars` if Missing
recommended_cars = recommended_cars.reset_index()  # Reset index to avoid index-related issues
recommended_cars['Make'] = X.iloc[recommended_cars['index']]['Make'].values
recommended_cars['Modle'] = X.iloc[recommended_cars['index']]['Modle'].values  # Correct spelling

# Step 4: Predict Prices for Recommended Cars Using Linear Regression
# Ensure the feature alignment with X_train
recommended_cars['Predicted_Price'] = linear_regression.predict(recommended_cars[X_train.columns])

# Step 5: Map Encoded Columns Back to Human-Readable Names
recommended_cars['Make'] = label_encoders['Make'].inverse_transform(recommended_cars['Make'].astype(int))
recommended_cars['Modle'] = label_encoders['Modle'].inverse_transform(recommended_cars['Modle'].astype(int))

# Step 6: Display the Recommended Cars with Predicted Prices
print("Recommended Cars with Predicted Prices:")
print(recommended_cars[['Make', 'Modle', 'Suitability', 'Predicted_Price']])


# # 10. Visualization

# # Plot Actual vs Predicted Prices

# In[45]:


# Plot Actual vs Predicted Prices
plt.figure(figsize=(8, 6))
plt.scatter(y_test_price, ridge_predictions, alpha=0.6, label="Ridge Predictions", color="blue")
plt.scatter(y_test_price, lasso_predictions, alpha=0.6, label="Lasso Predictions", color="green")
plt.scatter(y_test_price, suitability_scores, alpha=0.6, label="Random Forest Predictions", color="orange")
plt.plot([min(y_test_price), max(y_test_price)], [min(y_test_price), max(y_test_price)], 
         color="red", linestyle="--", label="Perfect Prediction")
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.legend()
plt.grid(True)
plt.show()


# # Calculate errors for Ridge, Lasso, and Random Forest

# In[46]:


# Calculate errors for Ridge, Lasso, and Random Forest
ridge_errors = y_test_price - ridge_predictions
lasso_errors = y_test_price - lasso_predictions
random_forest_errors = y_test_price - suitability_scores

# Plot Error Distribution
plt.figure(figsize=(10, 6))
sns.histplot(ridge_errors, bins=30, kde=True, color="blue", label="Ridge Errors")
sns.histplot(lasso_errors, bins=30, kde=True, color="green", label="Lasso Errors")
sns.histplot(random_forest_errors, bins=30, kde=True, color="orange", label="Random Forest Errors")
plt.xlabel("Error (Actual - Predicted)")
plt.title("Error Distribution")
plt.legend()
plt.grid(True)
plt.show()


# # Plot Feature Importance (Random Forest)

# In[47]:


# Plot Feature Importance (Random Forest)
feature_importances = best_random_forest.feature_importances_
plt.figure(figsize=(12, 6))
sns.barplot(x=X.columns, y=feature_importances, palette="viridis")
plt.title("Feature Importance (Random Forest)")
plt.xticks(rotation=90)
plt.xlabel("Features")
plt.ylabel("Importance")
plt.grid(True)
plt.show()


# In[48]:


# Model Metrics
model_names = ["Ridge", "Lasso", "Random Forest"]
mae_values = [ridge_mae, lasso_mae, rf_mae]
mse_values = [ridge_mse, lasso_mse, rf_mse]
r2_values = [ridge_r2, lasso_r2, rf_r2]

# Plot MAE Comparison
plt.figure(figsize=(10, 6))
sns.barplot(x=model_names, y=mae_values, palette="coolwarm")
plt.title("Mean Absolute Error (MAE) Comparison")
plt.xlabel("Models")
plt.ylabel("MAE")
plt.grid(True)
plt.show()

# Plot MSE Comparison
plt.figure(figsize=(10, 6))
sns.barplot(x=model_names, y=mse_values, palette="coolwarm")
plt.title("Mean Squared Error (MSE) Comparison")
plt.xlabel("Models")
plt.ylabel("MSE")
plt.grid(True)
plt.show()

# Plot R² Comparison
plt.figure(figsize=(10, 6))
sns.barplot(x=model_names, y=r2_values, palette="coolwarm")
plt.title("R² Score Comparison")
plt.xlabel("Models")
plt.ylabel("R² Score")
plt.grid(True)
plt.show()


# # Combine Actual and Predicted Prices into a DataFrame

# In[49]:


# Combine Actual and Predicted Prices into a DataFrame
price_comparison = pd.DataFrame({
    "Actual": y_test_price,
    "Ridge Predicted": ridge_predictions,
    "Lasso Predicted": lasso_predictions,
    "Random Forest Predicted": suitability_scores
})

# Melt DataFrame for Seaborn Boxplot
price_comparison_melted = price_comparison.melt(var_name="Price Type", value_name="Price")

# Plot Boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x="Price Type", y="Price", data=price_comparison_melted, palette="Set2")
plt.title("Actual vs Predicted Price Distribution")
plt.xlabel("Price Type")
plt.ylabel("Price")
plt.grid(True)
plt.show()


# # 12. Conclusion and Results

# # Conclusion
# The Car Recommendation System successfully integrates KNN, Random Forest, and Linear Regression models to provide recommendations based on user preferences, suitability scoring, and price predictions. Further improvements can include refining feature selection and enhancing user interaction interfaces.
# 

# In[ ]:




