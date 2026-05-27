import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

iris = load_iris()

X = iris.data
y = iris.target

@st.cache_resource
def train_model():

    model = LogisticRegression(max_iter=200)

    model.fit(X, y)

    return model

model = train_model()

predictions = model.predict(X)

accuracy = accuracy_score(y, predictions)

st.title("🌸 Iris Flower Classification App")

st.write(
    "Enter flower measurements to predict the iris species."
)

with st.expander("View Dataset"):

    df = pd.DataFrame(
        X,
        columns=iris.feature_names
    )

    df["species"] = y

    st.dataframe(df)

st.subheader("Input Features")

sepal_length = st.slider(
    "Sepal Length (cm)",
    0.1,
    10.0,
    5.1
)

sepal_width = st.slider(
    "Sepal Width (cm)",
    0.1,
    5.0,
    3.5
)

petal_length = st.slider(
    "Petal Length (cm)",
    1.0,
    7.0,
    1.4
)

petal_width = st.slider(
    "Petal Width (cm)",
    0.1,
    3.0,
    0.2
)

input_data = pd.DataFrame({
    "sepal length (cm)": [sepal_length],
    "sepal width (cm)": [sepal_width],
    "petal length (cm)": [petal_length],
    "petal width (cm)": [petal_width]
})

prediction = model.predict(input_data)

prediction_proba = model.predict_proba(input_data)

species = iris.target_names[prediction[0]]

st.subheader("Prediction Result")

st.success(
    f"Predicted Flower Species: {species.capitalize()}"
)

st.subheader("Prediction Probabilities")

probability_df = pd.DataFrame(
    prediction_proba,
    columns=iris.target_names
)

st.bar_chart(probability_df.T)

st.subheader("Model Accuracy")

st.info(f"Accuracy: {accuracy * 100:.2f}%")

st.subheader("Input Summary")

st.write(input_data)

st.subheader("Species Information")

if species == "setosa":

    st.write("""
    Setosa flowers are usually small with short petals.
    They are the easiest species to classify.
    """)

elif species == "versicolor":

    st.write("""
    Versicolor flowers are medium-sized and have moderate petal length.
    """)

else:

    st.write("""
    Virginica flowers are larger and have longer petals.
    """)

st.markdown("---")

st.caption("Built with Streamlit and Scikit-learn")