import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

df_train = pd.read_csv('train.csv')

# print(df_train.info())  

# print(df_train.describe())

df_train = df_train.drop(columns=['Cabin'], axis=1)

df_train['Age'] = df_train['Age'].fillna(df_train['Age'].mean())

df_train['Embarked'] = df_train['Embarked'].fillna(df_train['Embarked'].mode()[0])
# print(df_train.isnull().sum())

# sns.set()

# print(df_train['Survived'].value_counts())
# sns.countplot(x='Survived', data=df_train)
# plt.show()

# print(df_train['Sex'].value_counts())
# sns.countplot(x='Sex', data=df_train)
# plt.show()

# sns.countplot(x='Sex', hue='Survived', data=df_train)
# plt.show()

# print(df_train['Pclass'].value_counts())
# sns.countplot(x='Pclass', data=df_train)
# plt.show()

# sns.countplot(x='Pclass', hue='Survived', data=df_train)
# plt.show()

print(df_train['Sex'].value_counts())
print(df_train['Embarked'].value_counts())

df_train.replace({'Sex': {'male':0,'female':1}, 'Embarked': {'S':0, 'C':1, 'Q':2}}, inplace=True)

print(df_train.head(5))

X = df_train.drop(columns = ['PassengerId', 'Survived', 'Name', 'Ticket'], axis=1)
y = df_train['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state=2)

# model = LogisticRegression()
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

X_train_prediction = model.predict(X_train)
print(X_train_prediction)

training_data_accuracy = accuracy_score(y_train, X_train_prediction)
print("Training data accuracy:", training_data_accuracy)

X_test_prediction = model.predict(X_test)
print(X_test_prediction)

test_data_accuracy = accuracy_score(y_test, X_test_prediction)
print("Test data accuracy:", test_data_accuracy)

