import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([5, 15, 25, 35, 45, 55]).reshape((-1,1))
y = np.array([5, 20, 14, 32, 22, 38])

model = LinearRegression()
model.fit(x,y)

print('intercep:', model.intercept_)
print('slope:', model.coef_)

y_pred = model.predict(x)
print('predicted response:', y_pred, sep = '\n')

x1 = [[0, 1], [5, 1], [15, 2], [25, 5], [35, 11], [45, 15], [55, 34], [60, 35]]
y1 = [4, 5, 20, 14, 32, 22, 38, 43]
x1, y1 = np.array(x1), np.array(y1)

model1 = LinearRegression().fit(x1, y1)
r_squ = model1.score(x1, y1)
print('coefficient of determination:', r_squ)
print('intercept:', model1.intercept_)
print('slope:', model1.coef_)

print("finished")
