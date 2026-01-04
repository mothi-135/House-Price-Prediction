import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

np.random.seed(42) #everytime we run the code, we get the same random numbers

df = pd.DataFrame({
    'area_sqft': np.random.randint(400, 2500, 500),
    'bedrooms': np.random.randint(1, 5, 500),
    'distance_to_metro_km': np.round(np.random.uniform(0.5, 10, 500), 1),
    'floor': np.random.randint(0, 20, 500),
    'age_of_the_building': np.random.randint(0, 25, 500)
})


base_rent = 5000
rent_per_sqft = 5
rent_per_sqft_sqaured = 0.01
rent_per_bedroom = 3000
rent_reduction_per_km = 800
rent_per_floor = 200
rent_reduction_per_year = 300


df['rents'] = (
    base_rent
    + rent_per_sqft * df['area_sqft']
    + rent_per_sqft_sqaured * (df['area_sqft'] ** 2)
    + rent_per_bedroom * df['bedrooms']
    - rent_reduction_per_km * df['distance_to_metro_km']
    + rent_per_floor * df['floor']
    - rent_reduction_per_year * df['age_of_the_building']
    )


#prep data to train

x = df['area_sqft'].values.reshape(-1, 1)
y = df['rents'].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


linear_model = LinearRegression()
linear_model.fit(x_train, y_train)

y_linear_pred = linear_model.predict(x_test)  

print("\nLinear Regression Model")
print(f"Rent = {linear_model.coef_[0]:.2f} * Area (sqft) + {linear_model.intercept_:.2f}")
#polynomial regression
poly = PolynomialFeatures(degree=2, include_bias=False)

#data preperation or tranform the data accordingly to square
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)

poly_model = LinearRegression()
poly_model.fit(x_train_poly, y_train)   

print("Polynomial Features")
print(f"Original data: {x_train[0][0]:.0f}")
print(f"Transformed data: {x_train_poly[0]:.0f}, Area Squared = {x_train_poly[0][1]:.0f}")

y_poly_predict = poly_model.predict(x_test_poly)


print("\nPolynomial Regression Model")
print(f"Rent = {poly_model.intercept_:.2f} + {poly_model.coef_[0]:.2f} * Area (sqft) + {poly_model.coef_[1]:.4f} * Area (sqft)^2");

