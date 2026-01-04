import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

np.random.seed(42)

df = pd.DataFrame({
    'area_sqft': np.random.randint(400, 2500, 500),
    'bedrooms': np.random.randint(1, 5, 500),
    'distance_to_metro_km': np.round(np.random.uniform(0.5, 10, 500), 1),
    'floor': np.random.randint(0, 20, 500),
    'age_of_the_building': np.random.randint(0, 25, 500)
})

#lets define how well the factors contribute to price
base_rent = 5000
rent_per_sqft = 15
rent_per_bedroom = 3000
rent_reduction_per_km = 800
rent_per_floor = 200
rent_reduction_per_year = 300


df['rents'] = (
    base_rent
    + rent_per_sqft * df['area_sqft']
    + rent_per_bedroom * df['bedrooms']
    - rent_reduction_per_km * df['distance_to_metro_km']
    + rent_per_floor * df['floor']
    - rent_reduction_per_year * df['age_of_the_building']
    )

#print(df.head())

x = df[['area_sqft']]
y = df['rents']
#80 % to train the data and 20% to test the data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("Simple Linear Regression Model")
print(f"Rent = {model.coef_[0]:.2f} * Area (sqft) + {model.intercept_:.2f}")

plt.scatter(x_test, y_test, color='blue', label='Actual Rents', alpha=0.6)
plt.plot(x_test.sort_values('area_sqft'), model.predict(x_test.sort_values('area_sqft')), color='red', label='Predicted Rents')
plt.xlabel('Area (sqft)')
plt.ylabel('Rents')
plt.title('Rents vs Area (sqft)')
plt.legend()
plt.grid(True, alpha=0.3)   
plt.show()



#multiple linear regression
x = df[['area_sqft', 'bedrooms', 'distance_to_metro_km', 'floor', 'age_of_the_building']]
y = df['rents']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("\nMultiple Linear Regression Model")
print(f"Rent = {model.intercept_:.0f}")
for feature, coef in zip(x.columns, model.coef_):
    print(f"       + ({coef:.2f} * {feature})")

plt.scatter(y_test, y_pred, color='green', alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Rents')
plt.ylabel('Predicted Rents')   
plt.title('Actual vs Predicted Rents')
plt.show()
