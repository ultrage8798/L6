#random forest

import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = pd.read_csv("student-mat.csv")

print(data.info())

from sklearn.preprocessing import LabelEncoder
LE = LabelEncoder()

data["school"] = LE.fit_transform(data["school"])
data["sex"] = LE.fit_transform(data["sex"])
data["famsize"] = LE.fit_transform(data["famsize"])
data["Pstatus"] = LE.fit_transform(data["Pstatus"])
data["Mjob"] = LE.fit_transform(data["Mjob"])
data["Fjob"] = LE.fit_transform(data["Fjob"])
data["reason"] = LE.fit_transform(data["reason"])
data["guardian"] = LE.fit_transform(data["guardian"])
data["schoolsup"] = LE.fit_transform(data["schoolsup"])
data["famsup"] = LE.fit_transform(data["famsup"])
data["paid"] = LE.fit_transform(data["paid"])
data["activities"] = LE.fit_transform(data["activities"])
data["nursery"] = LE.fit_transform(data["nursery"])
data["higher"] = LE.fit_transform(data["higher"])
data["internet"] = LE.fit_transform(data["internet"])
data["romantic"] = LE.fit_transform(data["romantic"])

data.drop('G1', axis = 1, inplace = True)
data.drop('G2', axis = 1, inplace = True)

x = data[["school", "sex", "age", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]]
y = data["G3"]

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2,random_state = 5)

from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(n_estimators = 100)
classifier.fit(x_train,y_train)
y_predict = classifier.predict(x_test)

from sklearn.metrics import confusion_matrix, accuracy_score
matrix = confusion_matrix(y_test,y_predict)
sns.heatmap(matrix,annot = True, fmt = "d")

plt.title("Student-mat Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

