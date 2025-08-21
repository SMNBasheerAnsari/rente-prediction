import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Features: Size, Bedrooms, Location Score
X = np.array([
    [1400, 3, 8],
    [1600, 3, 7],
    [1700, 4, 9],
    [1875, 4, 6],
    [1100, 2, 6]
])

# Target: Price in 1000s
y = np.array([300, 320, 360, 400, 245])

# Model
model = LinearRegression()
model.fit(X, y)

# Predict price for a new house
def predict_house_rent(area=1500,bedrooms=3,score=7):
    new_house=[area, bedrooms, score]
    pred_price = model.predict([new_house])
    print(f"Predicted rent for house: ${pred_price[0]:.2f}")

predict_house_rent(1500, 3, 7)
predict_house_rent(1100, 1, 9)

print()
print()
print()
# Coefficients
print("Model coefficients:", model.coef_)
print("Intercept:", model.intercept_)

y_pred = model.predict(X)
print("MAE:", mean_absolute_error(y, y_pred))
print("R² Score:", r2_score(y, y_pred))