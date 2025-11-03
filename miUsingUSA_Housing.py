import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
plt.rcParams["figure.figsize"] = [10, 5]
warnings.simplefilter(action="ignore", category=FutureWarning)
pd.set_option('display.max_rows', 8)
pd.set_option('display.max_columns', None)

# Load the dataset
full_data = pd.read_csv(r'C:\Users\hamda\Desktop\USA_Housing.csv')

# Print basic information about the dataset
# print(full_data.shape)
# print(full_data.head(5))
# print(full_data.info())

# Visualize missing data
sns.heatmap(full_data.isnull(), yticklabels=False, cbar=False, cmap='tab20c_r')
plt.title("Missing Data: Training Set")
plt.show()

# Drop unnecessary columns and rows with missing values
full_data.drop('Address', axis=1, inplace=True)
full_data.dropna(inplace=True)

# Prepare features and target variable
x = full_data.drop('Price', axis=1)
y = full_data['Price']

# Check if the features are numeric and encode if necessary
# print(x.dtypes)

# Ensure there are no categorical data in features
x = pd.get_dummies(x, drop_first=True)

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=101)

# Train the model
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(x_train, y_train)

# Predict on the test set
y_pred = lin_reg.predict(x_test)

# Print diagnostic information
# print("y_pred head:", pd.Series(y_pred).head(2))
# print("Any NaN in y_test:", y_test.isna().any())
# print("Any NaN in y_pred:", pd.Series(y_pred).isna().any())
# print("Any Inf in y_test:", np.isinf(y_test).any())
# print("Any Inf in y_pred:", np.isinf(y_pred).any())

# Ensure y_test and y_pred have the same length
assert len(y_test) == len(y_pred), "Length mismatch between y_test and y_pred"

# Plot actual vs predicted values
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred, color='blue', label='Actual Data Points')

# Plot the ideal line
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', label='Ideal Line')

# Adding labels and title
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Actual vs Predicted Prices')
plt.legend()
plt.grid(True)

# Show plot
plt.show()
results = np.column_stack([y_test,y_pred])
print("Actual Values  | Predicted Values")
print("-------------------------------------")
for actual,predicted in results:
    print(f"{actual : 14.2f} | {predicted :12.2f}")

residual = actual -y_pred.reshape(-1)
# print(residual)
sns.histplot(residual, bins=30, color='blue', label='Residuals', kde=False)

# Add KDE plot
sns.kdeplot(residual, color='red', label='KDE')

plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals with KDE')
plt.legend()
plt.grid(True)
plt.show()
from sklearn.metrics import mean_squared_error
print("Linear Regression Model")
print('--'*30)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print("Mean Squared Error : ",mse)
print("Root Mean Squared Error : ",rmse)
