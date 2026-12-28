import pandas as pd
import numpy as np
from sklearn.model_selection  import train_test_split
from sklearn.preprocessing import (StandardScaler, PolynomialFeatures)
class model():
    def __init__(self, degree):
        self.x, self.y, self.df, self.degree  = None, None, None, degree
        self.w, self.b= None, 0
        self.scaler = None
    def get_df(self):return self.df
    def get_x(self): return self.x
    def get_y(self):  return self.y
    def preprocessing(self, test):
        x_train, x_test, y_train, y_test = train_test_split(
            self.x, self.y,
            test_size=test,
            shuffle=True
        )
        self.poly = PolynomialFeatures(
            degree=self.degree,
            include_bias=False
        )
        x_train = self.poly.fit_transform(x_train)
        x_test = self.poly.transform(x_test)
        scaler = StandardScaler()
        self.scaler = scaler
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
        return  x_train, x_test, y_train, y_test
    def read_data(self, path):
        df = pd.read_excel(path)
        self.df = df
    def x_y_collect(self, column_x):
        self.x = np.asarray(self.df.iloc[:,:column_x])
        self.y = np.asarray(self.df.iloc[:,-1])
    def fit(self, x, y, rate=0.2):
        w, b, lear_rate = np.zeros(x.shape[1]), 0, rate
        m,n = x.shape
        for i in range(10000):
            y_h = x @ w + b
            dw = (2/m)*(x.T@(y_h-y))
            db = (2/m)*np.sum(y_h-y)
            w -= dw*lear_rate
            b -= db*lear_rate
        self.w = w
        self.b = b
    def predict(self, x):
        x = np.asarray(x).reshape(-1, self.x.shape[1])
        x = self.poly.transform(x)
        x = self.scaler.transform(x)
        return x@self.w + self.b
    def predict_excel(self, path, column_x):
        df = pd.read_excel(path)
        x = df.iloc[:, :column_x].to_numpy()
        y_pred = self.predict(x)
        df['Y_predict'] = y_pred
        df.to_excel(path, index=False)
        return y_pred
degree = int(input("bậc 1: ax + b, bậc  2: ax1^2  + bx1x2 + cx2^2 + d: "))
model = model(degree=degree)
model.read_data(path='input.xlsx')
column = int(input("X có bao nhiêu cột: "))
model.x_y_collect(column_x=column)
x_train, x_test, y_train, y_test = model.preprocessing(test=0.01)
model.fit(x_train, y_train, rate=0.01)
model.predict_excel(path='output.xlsx', column_x=column)
