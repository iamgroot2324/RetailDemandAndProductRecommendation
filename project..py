# ==============================
# 1 Import Libraries
# ==============================

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# ==============================
# 2 Load Dataset
# ==============================

df = pd.read_csv("mobile_laptop_sales_data.csv")

# Remove duplicates
df = df.drop_duplicates()

# ==============================
# 3 Handle Missing Values
# ==============================

# Strategy: Median for numerical, Mode for categorical, Domain-specific (0/Unknown)

# Numeric Features: Impute with Median
numeric_cols = ['Price', 'Quantity']
for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

# Categorical Features: Impute with Mode
categorical_cols = ['Brand', 'Region', 'Product', 'Customer Name']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

# Hardware Features: Domain-specific imputation ('0GB' or 'Unknown')
df['Core Specification'] = df['Core Specification'].fillna("Unknown")
df['SSD'] = df['SSD'].fillna("0GB")
df['RAM'] = df['RAM'].fillna("0GB")
df['ROM'] = df['ROM'].fillna("0GB")

# Dates: Drop rows with missing dates as they are critical for 'Delivery_Days' and can't be well-imputed
df = df.dropna(subset=['Inward Date', 'Dispatch Date'])

# Convert dates
df['Inward Date'] = pd.to_datetime(df['Inward Date'])
df['Dispatch Date'] = pd.to_datetime(df['Dispatch Date'])

# Delivery time feature
df['Delivery_Days'] = (df['Dispatch Date'] - df['Inward Date']).dt.days

# ==============================
# 4 Clean Hardware Columns
# ==============================

# Strip any unexpected whitespaces before replacing words and casting to int
df['RAM'] = df['RAM'].astype(str).str.replace(" ", "", regex=False).str.replace("GB", "", regex=False).astype(int)

df['ROM'] = df['ROM'].astype(str).str.replace(" ", "", regex=False).str.replace("GB", "", regex=False)
df['ROM'] = df['ROM'].str.replace("TB", "000", regex=False).astype(int)

df['SSD'] = df['SSD'].astype(str).str.replace(" ", "", regex=False).str.replace("GB", "", regex=False)
df['SSD'] = df['SSD'].str.replace("TB", "000", regex=False).astype(int)

# ==============================
# 5 Collaborative Filtering
# Product Recommendation
# ==============================

user_product_matrix = df.pivot_table(
    index='Customer Name',
    columns='Product',
    values='Quantity',
    aggfunc='sum',
    fill_value=0
)

# Only calculate similarity if the matrix is valid
if not user_product_matrix.empty:
    similarity_matrix = cosine_similarity(user_product_matrix)
    
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=user_product_matrix.index,
        columns=user_product_matrix.index
    )
else:
    similarity_df = pd.DataFrame()

def recommend_products(customer, top_n=5):
    if customer not in similarity_df.index:
        return "Customer not found."
        
    # Get top 5 similar users (excluding the user themselves)
    similar_users = similarity_df[customer].sort_values(ascending=False)[1:6]
    
    recommended_products = user_product_matrix.loc[
        similar_users.index
    ].sum().sort_values(ascending=False)
    
    return recommended_products.head(top_n)

# Example:
# print(recommend_products("Customer_1"))

# ==============================
# 6 Customer Segmentation
# K-Means Clustering
# ==============================

# Aggregate stats by Customer so we cluster actual 'Customers' and not raw transactions
customer_metrics = df.groupby('Customer Name').agg({
    'Quantity': 'sum',
    'Price': 'mean',
    'RAM': 'mean',
    'ROM': 'mean',
    'SSD': 'mean',
    'Delivery_Days': 'mean'
}).fillna(0)

scaler = StandardScaler()

if not customer_metrics.empty:
    X_segment = scaler.fit_transform(customer_metrics)
    kmeans = KMeans(n_clusters=4, random_state=42)
    customer_metrics['Customer_Segment'] = kmeans.fit_predict(X_segment)
    
    # Merge segments back to the main DataFrame
    df = df.merge(customer_metrics[['Customer_Segment']], on='Customer Name', how='left')
else:
    df['Customer_Segment'] = -1

# ==============================
# 7 Demand Prediction
# Random Forest Regression
# ==============================

# Extract predictor features (X) and target variable (y)
X = df[['Price', 'RAM', 'ROM', 'SSD', 'Brand', 'Region', 'Delivery_Days']].copy()
y = df['Quantity']

# Encode categorical variables using One-Hot Encoding (Better for Scikit-Learn Trees)
X = pd.get_dummies(X, columns=['Brand', 'Region'], drop_first=True)

# Ensure no NaNs are left before train_test_split, otherwise RandomForest will crash
valid_indices = X.dropna().index
X = X.loc[valid_indices]
y = y.loc[valid_indices]

if len(X) > 0:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
    
    rf.fit(X_train, y_train)
    predictions = rf.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"Demand Prediction RMSE: {rmse:.2f}")
else:
    print("Not enough valid data to run Demand Prediction.")

# ==============================
# 8 Product Popularity
# ==============================

df['Popularity'] = df.groupby('Product')['Quantity'].transform('sum')

# ==============================
# 9 Hybrid Weighted Scoring Model
# ==============================

df['Decision_Score'] = (
      0.4 * df['Popularity']
    + 0.25 * df['RAM']
    + 0.20 * df['ROM']
    - 0.15 * df['Delivery_Days']
)

# Top products for recommendation / stocking
top_products = df.sort_values(
    by='Decision_Score',
    ascending=False
)[['Product', 'Decision_Score']].drop_duplicates()

print("\nTop Recommended Products:")
print(top_products.head(10))

# ==============================
# 10 Final Output
# ==============================

if 'Customer_Segment' in customer_metrics.columns:
    print("\nCustomer Segments Distribution (Customer Level):")
    print(customer_metrics['Customer_Segment'].value_counts())