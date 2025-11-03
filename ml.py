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
full_data = pd.read_csv(r'C:\Users\hamda\Desktop\USA_Housing.csv')
# print(full_data.shape)
# prt(full_data.head(5))
# print(full_data.info())

# sns.heatmap(full_data.isnull(), yticklabels=False, cbar=False, cmap='tab20c_r')
# plt.title("Missing Data: Training Set")
# plt.show()
full_data.drop('Address', axis=1, inplace=True)
full_data.dropna(inplace=True)
# print(full_data)
# print("desription",full_data.describe())
# print("shape",full_data.shape)
x = full_data.drop('Price', axis=1)
y = full_data['Price']

from sklearn import preprocessing
pre_process = preprocessing.StandardScaler().fit(x)
x_transform = pre_process.fit_transform(x)
# print(x_transform.shape)
# print(x_transform)

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_transform, y, test_size=0.10, random_state=101)

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

lin_reg = LinearRegression()
lin_reg.fit(x_train ,y_train)

y_pred= lin_reg.predict(x_test)
# print(y_pred.shape)
# print(y_pred)

sns.scatterplot(x=y_test, y=y_pred, color='blue', label='Actual Data Points')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', label='Ideal Line')
plt.legend()
# plt.show()

results = np.column_stack([y_test,y_pred])
# print("Actual Values  | Predicted Values")
# print("-------------------------------------")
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
# plt.show()

from sklearn.metrics import mean_squared_error
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
# print("MSV :",mse)
# print("RMSV :",rmse)

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

dt_regressor = DecisionTreeRegressor()
dt_regressor.fit(x_train,y_train)

y_pred_dt = dt_regressor.predict(x_test)

DTr = mean_squared_error(y_pred_dt,y_test)
print("Decision Tree Regressor :",DTr)
rf_regressor = RandomForestRegressor()
rf_regressor.fit(x_train,y_train)

y_pred_rf=rf_regressor.predict(x_test)
RFr = mean_squared_error(y_pred_rf ,y_test)
print("Randon Forest  Regression :",RFr)
from sklearn.ensemble import GradientBoostingRegressor

gb_regressor= GradientBoostingRegressor()
gb_regressor.fit(x_train ,y_train)

y_pred_gb = gb_regressor.predict(x_test)

GBr=mean_squared_error(y_pred_gb,y_test)
print("Gradient Boosting  Regression :",GBr)

model_scores={
    'Liner Regression': 98399522411.801708,
    "Decision Tree ": 31540083078.019875,
    "Randon Forest"  : 14310991052.61605,
    "Gradient Boosting"  : 12063621912.298006

}

sorted_scores =  sorted(model_scores.items(), key=lambda x: x[1])
print("Model Rankings (lower values are better):")
for rank,(model_name,score)in enumerate(sorted_scores,start=1):
    print(f"{rank} . {model_name} : {score}")









