import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# lets make data
common_interest = [1, 3, 6, 2, 5, 7, 4, 8, 9, 10]
response_time = [3, 2, 6, 4, 5, 7, 5, 8, 9, 5]
age_compatibility = [2, 4, 5, 3, 6, 7, 5, 8, 9, 7]

#i want to predict the match score for each couple out of 100
match_score = [20, 30, 60, 46, 50, 74, 55, 88, 90, 85]

#model creation
x = np.array([common_interest, response_time, age_compatibility]).T
y = np.array(match_score)

print("Our features")
print("intrests | response time | age compatibility")
print(x)

print("\nShape: {x.shape} -> 10 samples with 3 features each\n")

model = LinearRegression()
model.fit(x, y)

print("----------- what model had learned -----------")
print(f"Coefficicents: {model.coef_.round(2)}")

print(f" -> Common Intrest contribute: {model.coef_[0]:.2f} to the match score")
print(f" -> Response Time contribute: {model.coef_[1]:.2f} to the match score")
print(f" -> Age Compatibility contribute: {model.coef_[2]:.2f} to the match score")

new_couple = [[7, 8, 6]] #the scikit expects data in 2d format
predicted_score = model.predict(new_couple)

print("\n----------- Prediction for a new couple -----------")
print("Common Interest: 7/10")
print("Response Time: 8/10")
print("Age Compatibility: 6/10")
print(f"Predicted Match Score: {predicted_score[0]:.1f}/100")

fig, axis = plt.subplots(1, 3, figsize =(14, 4))
features = [common_interest, response_time, age_compatibility]
names = ['Common Interest', 'Response Time', 'Age Compatibility']
colors = ['blue', 'green', 'orange']

for i, (feature, name, color) in enumerate(zip(features, names, colors)):
    axis[i].scatter(feature, match_score, color=color, s=100, alpha=0.7)
    axis[i].set_xlabel(name)
    axis[i].set_ylabel('Match Score')
    axis[i].set_title(f'Match Score vs {name}')
    axis[i].grid(True, alpha=0.3)

plt.suptitle("Match compatability - MLR Model", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("Match.png", dpi=150, bbox_inches='tight')
plt.show()

print("\nPlot saved as 'Match.png'")