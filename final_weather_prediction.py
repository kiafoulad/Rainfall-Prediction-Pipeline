git initimport pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt
import time

# Load the dataset
file_path = 'C:\Dataset.csv'  # Ensure the file path is correct
data = pd.read_csv(file_path)

# Check for missing values
missing_values = data.isnull().sum()
print("Missing values:\n", missing_values[missing_values > 0])

# Convert 'Rain the day after' to binary values
data['Rain the day after'] = data['Rain the day after'].map({'No': 0, 'Yes': 1})

# Drop rows with NaN values in the target variable
data = data.dropna(subset=['Rain the day after'])

# Drop columns with no observed values
data = data.drop(columns=['Date', 'Rain that day'])

# Convert categorical features to numerical
label_encoders = {}

# Label encode 'Weather Station'
label_encoders['Weather Station'] = LabelEncoder()
data['Weather Station'] = label_encoders['Weather Station'].fit_transform(data['Weather Station'].astype(str))

# Label encode 'Gust Trajectory', 'Gust Trajectory at  9 AM', 'Gust Trajectory at  3 PM'
for col in ['Gust Trajectory', 'Gust Trajectory at  9 AM', 'Gust Trajectory at  3 PM']:
    label_encoders[col] = LabelEncoder()
    data[col] = label_encoders[col].fit_transform(data[col].astype(str))

# List of numerical features to standardize
numerical_features = [
    'Minimum Temperature', 'Maximum Temperature', 'Rainfall', 'Evaporation',
    'Sunshine', 'Air Velocity', 'Air Velocity at  9 AM', 'Air Velocity at  3 PM',
    'Moisture Level at 9 AM', 'Moisture Level at 3 PM', 'Atmospheric Pressure at 9 AM',
    'Atmospheric Pressure at 3 PM', 'Cloudiness at 9 AM', 'Cloudiness at 3 PM',
    'Recorded Temperature at 9 AM', 'Recorded Temperature at 3 PM'
]

# Initialize the scaler
scaler = StandardScaler()

# Standardize the numerical features
data[numerical_features] = scaler.fit_transform(data[numerical_features])

# Ensure all columns are numeric
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = pd.to_numeric(data[col], errors='coerce')

# Print data info after ensuring numeric columns
print("Data info after converting to numeric:")
print(data.info())

# Impute missing values with the mean
imputer = SimpleImputer(strategy='mean')
data[data.columns] = imputer.fit_transform(data)

# Print data info after imputation
print("Data info after imputation:")
print(data.info())

# Remove non-numeric columns for correlation matrix calculation
data_for_corr = data.drop(['Unnamed: 0'], axis=1)

# Compute the correlation matrix and plot the heatmap
correlation_matrix = data_for_corr.corr()
plt.figure(figsize=(15, 10))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.show()
plt.close()

# Print progress message
print("Correlation heatmap displayed.")

# Define the target variable and features
X = data.drop(['Rain the day after', 'Unnamed: 0'], axis=1)
y = data['Rain the day after']

# Print the shape of the feature matrix and target vector
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ensure there are no string values in X
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

# Print the shape of the training and testing sets
print("Shape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of y_test:", y_test.shape)

# Ensure there are no NaNs in the training data
print("Checking for NaNs in training data...")
print(X_train.isnull().sum().sum(), "NaNs in X_train")
print(y_train.isnull().sum().sum(), "NaNs in y_train")

# Define simplified parameter grids for each model
param_grid_knn = {
    'n_neighbors': [3, 5],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

param_grid_svm = {
    'C': [1, 10],
    'gamma': [0.01],  # Reduced gamma range to minimize search space
    'kernel': ['rbf']  # Using only RBF kernel to minimize search space
}

param_grid_tree = {
    'criterion': ['gini'],
    'max_depth': [10],  # Simplified depth to reduce search space
    'min_samples_split': [2]  # Default values to reduce search space
}

# Initialize Grid Search for each model
grid_search_knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=3, scoring='f1', verbose=3)
grid_search_svm = GridSearchCV(SVC(), param_grid_svm, cv=3, scoring='f1', verbose=3)
grid_search_tree = GridSearchCV(DecisionTreeClassifier(), param_grid_tree, cv=3, scoring='f1', verbose=3)

# Fit Grid Search for KNN
print("Starting KNN Grid Search...")
start_time = time.time()
grid_search_knn.fit(X_train, y_train)
print("KNN Grid Search completed in {:.2f} seconds.".format(time.time() - start_time))

# Fit Grid Search for SVM
print("Starting SVM Grid Search...")
start_time = time.time()
grid_search_svm.fit(X_train, y_train)
print("SVM Grid Search completed in {:.2f} seconds.".format(time.time() - start_time))

# Fit Grid Search for Decision Tree
print("Starting Decision Tree Grid Search...")
start_time = time.time()
grid_search_tree.fit(X_train, y_train)
print("Decision Tree Grid Search completed in {:.2f} seconds.".format(time.time() - start_time))

# Best parameters and best scores
best_params_knn = grid_search_knn.best_params_
print("Best parameters for KNN:", best_params_knn)
best_params_svm = grid_search_svm.best_params_
print("Best parameters for SVM:", best_params_svm)
best_params_tree = grid_search_tree.best_params_
print("Best parameters for Decision Tree:", best_params_tree)

# Initialize SMOTE and apply to the training data
print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("SMOTE applied.")

# Initialize models with the best parameters
knn_best = KNeighborsClassifier(**best_params_knn)
svm_best = SVC(**best_params_svm)
tree_best = DecisionTreeClassifier(**best_params_tree)

# Train models with balanced data
print("Training KNN with balanced data...")
start_time = time.time()
knn_best.fit(X_train_res, y_train_res)
print("KNN training completed in {:.2f} seconds.".format(time.time() - start_time))

print("Training SVM with balanced data...")
start_time = time.time()
svm_best.fit(X_train_res, y_train_res)
print("SVM training completed in {:.2f} seconds.".format(time.time() - start_time))

print("Training Decision Tree with balanced data...")
start_time = time.time()
tree_best.fit(X_train_res, y_train_res)
print("Decision Tree training completed in {:.2f} seconds.".format(time.time() - start_time))

# Predict on test set
print("Predicting with KNN...")
y_pred_knn_best = knn_best.predict(X_test)
print("Predicting with SVM...")
y_pred_svm_best = svm_best.predict(X_test)
print("Predicting with Decision Tree...")
y_pred_tree_best = tree_best.predict(X_test)

# Evaluate models
def evaluate_model(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return accuracy, precision, recall, f1, cm

accuracy_knn_best, precision_knn_best, recall_knn_best, f1_knn_best, cm_knn_best = evaluate_model(y_test, y_pred_knn_best)
accuracy_svm_best, precision_svm_best, recall_svm_best, f1_svm_best, cm_svm_best = evaluate_model(y_test, y_pred_svm_best)
accuracy_tree_best, precision_tree_best, recall_tree_best, f1_tree_best, cm_tree_best = evaluate_model(y_test, y_pred_tree_best)

# Print evaluation results
print("KNN Best - Accuracy:", accuracy_knn_best, "Precision:", precision_knn_best, "Recall:", recall_knn_best, "F1 Score:", f1_knn_best)
print("SVM Best - Accuracy:", accuracy_svm_best, "Precision:", precision_svm_best, "Recall:", recall_svm_best, "F1 Score:", f1_svm_best)
print("Decision Tree Best - Accuracy:", accuracy_tree_best, "Precision:", precision_tree_best, "Recall:", recall_tree_best, "F1 Score:", f1_tree_best)

# Function to plot confusion matrix
def plot_confusion_matrix(cm, title):
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    plt.close()

# Plot confusion matrices
plot_confusion_matrix(cm_knn_best, 'Confusion Matrix - KNN')
plot_confusion_matrix(cm_svm_best, 'Confusion Matrix - SVM')
plot_confusion_matrix(cm_tree_best, 'Confusion Matrix - Decision Tree')

print("Confusion matrices plotted.")
