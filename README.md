# Rainfall Prediction with Machine Learning

This project walks through a complete machine learning workflow to predict whether it will rain the next day based on Australian weather data. The focus is on building a robust, reusable data preprocessing pipeline and scientifically comparing the performance of different classification models.

## Key Features

- **End-to-End Data Pipeline:** Features a professional preprocessing pipeline using Scikit-learn's `ColumnTransformer` to handle missing values, scale numerical features, and encode categorical features.
- **Hyperparameter Tuning:** Implements `GridSearchCV` to systematically find the optimal hyperparameters for each model (KNN, SVM, Decision Tree), maximizing their performance.
- **Imbalanced Data Handling:** Uses the SMOTE technique to create a balanced training set, leading to a more accurate and reliable predictive model.
- **Comprehensive Evaluation:** Compares models using a full suite of metrics (Accuracy, Precision, Recall, F1-Score) and visualizes results with confusion matrices.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- imblearn (for SMOTE)
- Matplotlib
- Seaborn

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/rainfall-prediction.git](https://github.com/your-username/rainfall-prediction.git)
    ```
2.  **Navigate to the project directory:**
    ```bash
    cd rainfall-prediction
    ```
3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Execute the main script to run the data preprocessing, model tuning, training, and evaluation:
```bash
python your_script_name.py
```
*(Note: Replace `your_script_name.py` with the actual name of your Python file.)*

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.