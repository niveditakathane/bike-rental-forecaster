import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
print("all library importte successfully")
df=pd.read_csv("day.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull())
print(df.shape)
df=df.drop_duplicates()
print(df.isnull().sum())
print("Data cleaning done successfully ")

sns.barplot(x='season',y='cnt',data=df)
plt.title("bike rental by season")
plt.xlabel("Season")
plt.ylabel("total rental")
plt.show()

sns.barplot(x='mnth',y='cnt',data=df)
plt.title("bike rental by month")
plt.xlabel("Month")
plt.ylabel("total rental")
plt.show()
sns.barplot(x='weekday',y='cnt',data=df)
plt.title("bike rental by weekday") 
plt.xlabel("Weekday")
plt.ylabel("total rental")
plt.show()
plt.scatter(df['temp'],df['cnt'])
plt.title("bike rental vs temperature")
plt.xlabel("Temperature")
plt.ylabel("total rental")
plt.show()
sns.barplot(x='workingday',y='cnt',data=df)
plt.title("working day vs bike rental")
plt.show()
X =df.drop(['instant','dteday','casual','registered','cnt'],axis=1)
y=df['cnt']
print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

from sklearn.linear_model import LinearRegression
model=LinearRegression()    
model.fit(X_train,y_train)
y_pred=model.predict(X_test)    
print(y_pred)
print(y_test)
print("Model training done successfully")
print("Model evaluation started")
print("Model evaluation done successfully")
print("Model evaluation metrics")
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
mse=mean_squared_error(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print("Mean Squared Error:",mse)
print("Mean Absolute Error:",mae)
print("R2 Score:",r2)
from sklearn.ensemble import RandomForestRegressor
rf_model=RandomForestRegressor( n_estimators=100, random_state=42) 
rf_model.fit(X_train,y_train)
rf_y_pred=rf_model.predict(X_test)
print("Random Forest Model evaluation metrics")
rf_mse=mean_squared_error(y_test,rf_y_pred)
rf_mae=mean_absolute_error(y_test,rf_y_pred)
rf_r2=r2_score(y_test,rf_y_pred)
print("Random Forest Mean Squared Error:",rf_mse)
print("Random Forest Mean Absolute Error:",rf_mae)
print("Random Forest R2 Score:",rf_r2)

print("Model comparison")
if rf_r2>r2:
    print("Random Forest model is better than Linear Regression model") 

importance = rf_model.feature_importances_
plt.barh(X.columns, importance) 
feature = X.columns
plt.figure(figsize=(10,6))
sns.barplot(x=importance,y=feature)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()
import joblib
joblib.dump(rf_model,'bike_rental_model.pkl')
print("Model saved successfully")


    
