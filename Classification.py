import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from lazypredict.Supervised import LazyClassifier, LazyRegressor
data= pd.read_csv("diabetes.csv")
#profile = ProfileReport(data,title="Profiling Report",explorative=True)
#profile.to_file("Report.html")
#data split
target="Outcome"
x=data.drop(target,axis=1)#independence variable
y=data[target]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
#x_train, x_val, y_train, y_val = train_test_split(x_train,y_train,test_size=0.25)
#data pre-processing
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
#fit ko được đụng tới test và validate
#train model
#model=SVC()
#model.fit(x_train,y_train)

#y_predict=model.predict(x_test)
#print(y_predict)
#print(y_test.values)
#for i,j in zip(y_test,y_predict):
#    print("Prediction:{}.Actual:{}".format(j,i))
#print(classification_report(y_test,y_predict))
param = {
    "n_estimators":[100,200,300,400,500,600,700],
    "criterion":["gini","entropy","log_loss"],
}
#grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=100), param_grid=param, cv=5,scoring="recall", verbose=2)
#grid_search.fit(x_train,y_train)
#print(grid_search.best_params_)
#print(grid_search.best_score_)
#print(grid_search.best_estimator_)
clf = LazyClassifier(predictions=True)
models, predictions = clf.fit(x_train, x_test, y_train, y_test)