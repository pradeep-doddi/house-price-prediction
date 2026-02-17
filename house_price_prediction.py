import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("housing.csv")

# Handle missing values (only numeric columns)
numeric_cols = df.select_dtypes(include=['number'])
df[numeric_cols.columns] = numeric_cols.fillna(numeric_cols.median())

# Convert categorical columns using one-hot encoding
df = pd.get_dummies(df, drop_first=True)

# Features & target
X = df.drop("price", axis=1)
y = df["price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))
