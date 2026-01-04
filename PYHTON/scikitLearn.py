# from sklearn.model_selection import train_test_splitfrom
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_squared_error, r2_score

# #create model
# model = LinearRegression()

# #train the model with the data provided

# model.fit(x_train, y_train)




# goal: create a rent prediction model in hyd

#stepl: import all the necessary libraries and functions

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# step2: data collection and preparation

house_size = [500, 700, 900, 1100, 1300, 1500, 1700, 1900, 2100, 2300]
house_rent = [15000, 18000, 22000, 26000, 30000, 34000, 38000, 42000, 46000, 50000]


#step3: convert the data into numpy arrays and reshape them

x = np.array(house_size).reshape(-1, 1)  #vertical array
y = np.array(house_rent)

#step4: create the model and train the model with the data provided

model = LinearRegression()  
model.fit(x, y)


#step5: make predictions
new_house_size = 1200
predicted_rent = model.predict([[new_house_size]])

print(f"House size {new_house_size}sqft is predicted to have rent: {predicted_rent[0]:.0f}")

#step6: visualize the results
plt.figure(figsize=(10, 6))
plt.scatter(house_size, house_rent, color='purple', label='Actual Data', s=100)
plt.plot(house_size, model.predict(x), color='yellow', label='Predicted values')
plt.scatter(new_house_size, predicted_rent, color='red', label='Prediction for 1200 sqft', s=200, marker='*')
plt.xlabel('House size in sqft')
plt.ylabel('House rent in rupees')
plt.title('House rents in hyderabad')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('house_rent_prediction.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nModel training completed.")



























