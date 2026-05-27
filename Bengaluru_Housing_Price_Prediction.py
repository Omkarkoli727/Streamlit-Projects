# Import Libraries 
import streamlit as st 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression 

# Load Dataset 
data = pd.read_csv("dataset/Bengaluru_House_Data.csv") 
# Data Preprocessing 
# Drop missing values 
data = data.dropna() 
# Convert total_sqft to numeric (handle ranges if present) 
def convert_sqft(x): 
    try: 
        if '-' in str(x): 
            nums = x.split('-') 
            return (float(nums[0]) + float(nums[1])) / 2 
        return float(x) 
    except: 
        return None 
data['total_sqft'] = data['total_sqft'].apply(convert_sqft) 
data = data.dropna() 
# Extract BHK from 'size' column 
data['bhk'] = data['size'].str.extract('(\d+)').astype(int) 
# Select relevant features 
data = data[['total_sqft', 'bath', 'bhk', 'price']] 
data.columns = ['Area', 'Bathrooms', 'Bedrooms', 'Price'] 
# Prepare Data 
X = data[['Area', 'Bedrooms', 'Bathrooms']] 
y = data['Price'] 
# Train Regression Model 
model = LinearRegression() 
model.fit(X, y) 
# Create User Interface 
st.title(" Bengaluru Housing Price Prediction") 
st.write("Enter property details to estimate price.") 

# Input Widgets 
area = st.number_input("Area (sq. ft)", 500, 10000, 1000) 
bedrooms = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5]) 
bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4]) 
# Prediction 
input_data = pd.DataFrame([[area, bedrooms, bathrooms]], 
columns=['Area', 'Bedrooms', 'Bathrooms']) 
prediction = model.predict(input_data)[0] 
# Display Result 
st.subheader("Predicted Price") 
st.success(f"Estimated Price: ₹ {prediction:.2f} Lakhs") 
# Visualization 
st.subheader("Prediction Visualization") 
fig, ax = plt.subplots() 
ax.bar(["Predicted Price"], [prediction]) 
ax.set_ylabel("Price (Lakhs)") 
st.pyplot(fig)