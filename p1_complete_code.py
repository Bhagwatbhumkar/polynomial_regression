# ============================================================
# LINEAR REGRESSION - PUNE REAL ESTATE PRICE PREDICTION
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_excel(
    "Linear_Regression_Real_Estate_Pune_Project.xlsx"
)

print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())


# ============================================================
# 2. DATA INFORMATION
# ============================================================

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())


# ============================================================
# 3. CHECK MISSING VALUES
# ============================================================

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# 4. HANDLE MISSING VALUES
# ============================================================

numeric_columns = [
    "Area_sqft",
    "Bedrooms",
    "Bathrooms",
    "Age_Years",
    "Floor",
    "Total_Floors",
    "Parking_Spaces",
    "Distance_to_Metro_km",
    "Distance_to_IT_Park_km",
    "Amenities_Count"
]

for col in numeric_columns:

    df[col] = df[col].fillna(
        df[col].median()
    )


df["Furnished_Status"] = df[
    "Furnished_Status"
].fillna(
    df["Furnished_Status"].mode()[0]
)


# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================

print(
    "\nDuplicate Records:",
    df.duplicated().sum()
)

df = df.drop_duplicates()

print(
    "Shape After Removing Duplicates:",
    df.shape
)


# ============================================================
# 6. EDA
# ============================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Price_Lakh"],
    kde=True
)

plt.title("Property Price Distribution")

plt.show()


# Area vs Price

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Area_sqft",
    y="Price_Lakh"
)

plt.title("Area vs Property Price")

plt.show()


# ============================================================
# 7. FEATURES AND TARGET
# ============================================================

X = df.drop(
    columns=[
        "Price_Lakh",
        "Property_ID"
    ]
)

y = df["Price_Lakh"]


# ============================================================
# 8. CATEGORICAL FEATURES
# ============================================================

categorical_features = [
    "Locality",
    "Property_Type",
    "Furnished_Status"
]


# ============================================================
# 9. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_features
        )

    ],

    remainder="passthrough"
)


# ============================================================
# 10. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ============================================================
# 11. CREATE MODEL
# ============================================================

model = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "regressor",
            LinearRegression()
        )

    ]
)


# ============================================================
# 12. TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)

print("\nModel Training Completed")


# ============================================================
# 13. PREDICTION
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# 14. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)


print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print("MAE  :", mae)

print("MSE  :", mse)

print("RMSE :", rmse)

print("R2 Score :", r2)


# ============================================================
# 15. ACTUAL VS PREDICTED
# ============================================================

result = pd.DataFrame({

    "Actual_Price":
        y_test.values,

    "Predicted_Price":
        y_pred

})

print("\nActual vs Predicted:")
print(result.head(10))


# ============================================================
# 16. ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel(
    "Actual Price"
)

plt.ylabel(
    "Predicted Price"
)

plt.title(
    "Actual vs Predicted Price"
)

plt.show()


# ============================================================
# 17. NEW PROPERTY PREDICTION
# ============================================================

new_property = pd.DataFrame({

    "Locality": ["Baner"],

    "Property_Type": [
        "Apartment"
    ],

    "Area_sqft": [1500],

    "Bedrooms": [3],

    "Bathrooms": [3],

    "Age_Years": [5],

    "Floor": [8],

    "Total_Floors": [15],

    "Parking_Spaces": [1],

    "Distance_to_Metro_km": [1.2],

    "Distance_to_IT_Park_km": [3.0],

    "Amenities_Count": [8],

    "Furnished_Status": [
        "Semi-Furnished"
    ]

})


predicted_price = model.predict(
    new_property
)


print("\n==============================")
print("NEW PROPERTY PREDICTION")
print("==============================")

print(
    "Predicted Price:",
    round(predicted_price[0], 2),
    "Lakh"
)