import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("student-mat.csv",sep=";")
print(df.head(5))
print(df.shape)
print(df[["G2","G3"]].describe())

X = df[["age","studytime","failures","absences","school","guardian","internet","sex","G1","G2"]]
Y = df["G3"]

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].hist(df["G3"], bins=11, edgecolor="black")
axes[0].set_title("Final Grade Distribution")
axes[0].set_xlabel("Final Grade")
axes[0].set_ylabel("Students")

axes[1].scatter(df["G2"], df["G3"], alpha=0.6)
axes[1].set_title("G2 vs G3")
axes[1].set_xlabel("G2")
axes[1].set_ylabel("G3")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=300, bbox_inches="tight")
plt.show()

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2,random_state=42)

categorical = X.select_dtypes(include= "object").columns
numerical = X.select_dtypes(include = np.number).columns

preprocessor = ColumnTransformer([("cate",OneHotEncoder(handle_unknown="ignore"),categorical),
                                  ("num","passthrough",numerical)])

model = Pipeline([
    ("preprocessor",preprocessor),
    ("regression",LinearRegression())
])

model.fit(X_train,Y_train)

predictions = model.predict(X_test)

print("MAE : ",mean_absolute_error(Y_test,predictions))
print("RMSE : ",np.sqrt(mean_squared_error(Y_test,predictions)))
print("R2 : ",  r2_score(Y_test,predictions))


minimum = min(Y_test.min(),predictions.min())
maximum = max(Y_test.max(),predictions.max())

plt.figure(figsize=[8,6])
plt.scatter(Y_test,predictions,color="blue",label="Predictions")
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual Grades vs Predicted Grades")
plt.plot([minimum,maximum],
         [minimum,maximum],
         color = "red",
         linestyle = "--",
         label = "Perfect Prediction")
plt.legend()
plt.grid(True)
plt.savefig(
    "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
