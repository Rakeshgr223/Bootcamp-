import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import os

# category_encoders is needed for Target Encoding
try:
    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder = None
    print("Warning: category_encoders not installed. Target Encoding will not be used")

def main():
    print("Loading Datasets...")
    file_path = os.path.join(os.path.dirname(__file__), "data.csv")

    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found")
        return

    df = pd.read_csv(file_path)
    print(f"Dataset Loaded Successfully.\nRows:{df.shape[0]}\nFeatures:{df.shape[1]}")

    # Handling missing values
    print("\n--- Handling Missing Values ---")
    print("Artificially deleting some 'Hits'(H) data demonstrate.")

    df.loc[0:25, 'H'] = np.nan
    imputer = SimpleImputer(strategy='median')

    df['H'] = imputer.fit_transform(df[['H']])
    print(f"Imputation complete. 'Hits' (H) now has {df['H'].isnull().sum()}")

    # SKEWED Distribution
    print("Evaluating the skewness of the Runs(R) distribution...")

    # Apply np.log1p (logarithmic + 1) to compress the distribution of numbers
    df['LogRuns'] = np.log1p(df['R'])
    print(f"Log Transformation applied. New skewness:{df['LogRuns'].skew():.2f}(closer to 0 is perfectly balanced).\n")

    # High Cardinality

    # Creating high cardinality Manually
    df['Team_id'] = ["Team_" + str(np.random.randint(1, 150)) for _ in range(len(df))]

    if TargetEncoder is not None:
        print("Applying Target Encoder")
        encoder = TargetEncoder()
        df['Team_id_encoded'] = encoder.fit_transform(df['Team_id'], df['W'])
    else:
        print("Category encoder not installed.")

    # Feature Selection
    features_to_test = ['R', 'HR', 'SO', 'SB']

    x_features = df[features_to_test].fillna(0)
    y_target = df['W']

    selector = SelectKBest(score_func=mutual_info_regression, k=2)
    selector.fit(x_features, y_target)

    winning_features = selector.get_support()
    best_features = x_features.columns[winning_features]
    print("Best Features:", best_features)

    #Splitting Data 
    X= df[best_features] 
    Y=df["W"]

    X_train,X_test,Y_train,Y_test=train_test_split(X,Y, test_size=0.2, random_state=42)
    
    print(f"Training Data Size:{X_train.shape}")
    print(f"Testing Data Size: {X_test.shape}")

    #Training model

    model=LinearRegression()
    model.fit(X_train,Y_train)

    predictions=model.predict(X_test)
    print(predictions)
if __name__ == '__main__':
    main()
