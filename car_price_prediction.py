# ==========================================================
# Car Price Prediction Project
# Step1 & Step2 - Load Dataset and Basic Data Analysis
# ==========================================================

# Import Library
import pandas as pd
import matplotlib.pyplot as plt

# Load Dataset
car_data = pd.read_csv("C:/Users/VIDHI SOLANKI/OneDrive/Desktop/PROJECT/Car-Price-Prediction/CAR DETAILS FROM CAR DEKHO.csv")


# Function for Heading
def heading(title):
    print("\n" + "=" * 60)
    print(title.center(60))
    print("=" * 60)


# ==========================================================
# STEP 1 : DATASET OVERVIEW
# ==========================================================

heading("CAR PRICE PREDICTION PROJECT")

heading("FIRST 5 ROWS")
print(car_data.head())

heading("LAST 5 ROWS")
print(car_data.tail())

heading("DATASET SHAPE")

rows, columns = car_data.shape
print(f"Total Rows    : {rows}")
print(f"Total Columns : {columns}")

heading("DATASET INFORMATION")
car_data.info()

heading("STATISTICAL SUMMARY")
print(car_data.describe())


# ==========================================================
# STEP 2 : DATA ANALYSIS
# ==========================================================

heading("COLUMN NAMES")

for i, column in enumerate(car_data.columns, start=1):
    print(f"{i}. {column}")

heading("MISSING VALUES")
print(car_data.isnull().sum())

heading("DUPLICATE ROWS")
print("Total Duplicate Rows :", car_data.duplicated().sum())

heading("FUEL TYPES")
print(car_data["fuel"].value_counts())

heading("SELLER TYPES")
print(car_data["seller_type"].value_counts())

heading("TRANSMISSION TYPES")
print(car_data["transmission"].value_counts())

heading("OWNER TYPES")
print(car_data["owner"].value_counts())

heading("PROJECT STATUS")
print(" Dataset Loaded Successfully")
print(" Basic Data Analysis Completed")
print(" Ready for Data Cleaning")

# ==========================================================
# STEP 3 : DATA CLEANING & FEATURE ENGINEERING
# ==========================================================

heading("STEP 3 : DATA CLEANING")

# Check Shape Before Removing Duplicates
print("Shape Before Removing Duplicates :", car_data.shape)

# Remove Duplicate Rows
car_data = car_data.drop_duplicates()

# Check Shape After Removing Duplicates
print("Shape After Removing Duplicates  :", car_data.shape)

heading("FEATURE ENGINEERING")

# Create New Column (Car Age)
current_year = 2025

car_data["car_age"] = current_year - car_data["year"]

print("New Column Created Successfully : car_age")

heading("UPDATED DATASET")

# Remove Year Column
car_data = car_data.drop("year", axis=1)

print("\nYear Column Removed Successfully!")

heading("FINAL DATASET")
print(car_data.head())

# ==========================================================
# STEP 4 : DATA VISUALIZATION
# ==========================================================

heading("DATA VISUALIZATION")

# ----------------------------------------------------------
# Graph 1 : Fuel Type Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

car_data["fuel"].value_counts().plot(kind="bar")

plt.title("Fuel Type Distribution")
plt.xlabel("Fuel Type")
plt.ylabel("Number of Cars")

plt.show()
# ----------------------------------------------------------
# Graph 2 : Transmission Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

car_data["transmission"].value_counts().plot(kind="bar")

plt.title("Transmission Distribution")
plt.xlabel("Transmission")
plt.ylabel("Number of Cars")

plt.show()


# ----------------------------------------------------------
# Graph 3 : Seller Type Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

car_data["seller_type"].value_counts().plot(kind="bar")

plt.title("Seller Type Distribution")
plt.xlabel("Seller Type")
plt.ylabel("Number of Cars")

plt.show()


# ----------------------------------------------------------
# Graph 4 : Owner Type Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

car_data["owner"].value_counts().plot(kind="bar")

plt.title("Owner Type Distribution")
plt.xlabel("Owner")
plt.ylabel("Number of Cars")

plt.show()


# ----------------------------------------------------------
# Graph 5 : Car Age Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

plt.hist(car_data["car_age"], bins=20)

plt.title("Car Age Distribution")
plt.xlabel("Car Age")
plt.ylabel("Number of Cars")

plt.show()


# ----------------------------------------------------------
# Graph 6 : Selling Price Distribution
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

plt.hist(car_data["selling_price"], bins=30)

plt.title("Selling Price Distribution")
plt.xlabel("Selling Price")
plt.ylabel("Number of Cars")

plt.show()

# ==========================================================
# STEP 5 : DATA PREPROCESSING
# ==========================================================

heading("STEP 5 : DATA PREPROCESSING")

# Import Required Libraries
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Create Label Encoder Object
label_encoder = LabelEncoder()

# Encode Fuel Column
car_data["fuel"] = label_encoder.fit_transform(car_data["fuel"])

# Encode Seller Type
car_data["seller_type"] = label_encoder.fit_transform(car_data["seller_type"])

# Encode Transmission
car_data["transmission"] = label_encoder.fit_transform(car_data["transmission"])

# Encode Owner
car_data["owner"] = label_encoder.fit_transform(car_data["owner"])

heading("ENCODED DATASET")

print(car_data.head())

# ==========================================================
# FEATURES AND TARGET
# ==========================================================

heading("FEATURES AND TARGET")

# Input Features
X = car_data.drop(["name", "selling_price"], axis=1)

# Output(Target)
y = car_data["selling_price"]

print("Features Shape :", X.shape)
print("Target Shape   :", y.shape)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

heading("TRAIN TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Data :", X_train.shape)
print("Testing Data  :", X_test.shape)

# ==========================================================
# STEP 6 : MACHINE LEARNING MODEL
# ==========================================================

heading("STEP 6 : MACHINE LEARNING MODEL")

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# Prediction
y_pred = model.predict(X_test)

# Accuracy
score = r2_score(y_test, y_pred)

heading("MODEL ACCURACY")

print("R2 Score :", round(score, 2))

# ==========================================================
# STEP 7 : FEATURE ENGINEERING (COMPANY NAME)
# ==========================================================

heading("STEP 7 : FEATURE ENGINEERING")

# Extract Company Name
car_data["company"] = car_data["name"].str.split().str[0]

print("Company Name Column Created Successfully!")

heading("UPDATED DATASET")

print(car_data[["name", "company"]].head(10))

# ==========================================================
# STEP 8 : RANDOM FOREST REGRESSOR
# ==========================================================

heading("STEP 8 : RANDOM FOREST REGRESSOR")

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Create Company Encoder
company_encoder = LabelEncoder()

# Encode Company Column
car_data["company"] = company_encoder.fit_transform(car_data["company"])

# Features
X = car_data.drop(["name", "selling_price"], axis=1)

# Target
y = car_data["selling_price"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create Model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train Model
rf_model.fit(X_train, y_train)

# Prediction
rf_prediction = rf_model.predict(X_test)

# Accuracy
rf_score = r2_score(y_test, rf_prediction)

heading("RANDOM FOREST RESULT")

print("Random Forest Accuracy (R2 Score) :", round(rf_score,3))
