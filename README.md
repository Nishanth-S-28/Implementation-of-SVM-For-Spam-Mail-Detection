# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Detect File Encoding: Use chardet to determine the dataset's encoding.

Load Data: Read the dataset with pandas.read_csv using the detected encoding.

Inspect Data: Check dataset structure with .info() and missing values with .isnull().sum().

Split Data: Extract text (x) and labels (y) and split into training and test sets using train_test_split.

Convert Text to Numerical Data: Use CountVectorizer to transform text into a sparse matrix.

Train SVM Model: Fit an SVC model on the training data.

Predict Labels: Predict test labels using the trained SVM model.

Evaluate Model: Calculate and display accuracy with metrics.accuracy_score. 

## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: AJIN A
RegisterNumber:  212224230011
*/
```
```
import chardet
file='spam.csv'
with open(file, 'rb') as rawdata:
    result = chardet.detect (rawdata.read(100000))
result
import pandas as pd
data=pd.read_csv('spam.csv', encoding='Windows-1252')
data.info()
data.isnull().sum()
x=data["v1"].values
y=data["v2"].values
from sklearn.model_selection import train_test_split
x_train, x_test, y_train,y_test=train_test_split(x,y,test_size=0.2, random_state=0)
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()
x_train=cv.fit_transform(x_train)
x_test=cv.transform(x_test)
from sklearn.svm import SVC
svc=SVC()
svc.fit(x_train, y_train)
y_pred=svc.predict(x_test)
y_pred
from sklearn import metrics
accuracy=metrics.accuracy_score(y_test,y_pred)
accuracy
```

## Output:

<img width="882" height="180" alt="image" src="https://github.com/user-attachments/assets/461f6062-c2a2-4730-bec3-c2a97e564cf5" />

<img width="895" height="242" alt="image" src="https://github.com/user-attachments/assets/149c54e2-e847-4862-ab5c-a07617dbede5" />

<img width="497" height="285" alt="image" src="https://github.com/user-attachments/assets/44d934cc-8f89-4898-acba-8a519ca0611b" />

<img width="257" height="150" alt="image" src="https://github.com/user-attachments/assets/14f4b49a-9cd5-4dd8-a37a-08238fd44730" />

<img width="257" height="150" alt="image" src="https://github.com/user-attachments/assets/01e960b8-e7c9-441f-a9de-1642e1795c63" />


<img width="802" height="87" alt="image" src="https://github.com/user-attachments/assets/b167314e-7ba3-407a-9c36-498091f769d9" />



## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
