import streamlit as st
import pickle
import pandas as pd
import numpy as np
from streamlit_option_menu import option_menu

with open("cat_ohe.pkl","rb")as f:
    ohe_encoding=pickle.load(f)

with open("num_scaler.pkl","rb")as f:
    scaler=pickle.load(f)

with open("hist_gradian_model.pkl","rb")as f:
    hgbr=pickle.load(f)

with open("towm_names.pkl","rb")as f:
    town_list=pickle.load(f)
with open("flat_types.pkl","rb")as f:
    flat_lists=pickle.load(f)
with open("flat_models.pkl","rb")as f:
    flat_model_list=pickle.load(f)

st.title("Singapoore Resle Flat price Prediction")
#st.sidebar.title("MENU")
selected=option_menu("select option",["Price Prediction"])
#input from the user
town=st.selectbox("select town",town_list)
flat_types=st.selectbox("select FlatType",flat_lists)
flat_model=st.selectbox("select flat model",flat_model_list)
floor_area_sqm=st.number_input("Floor Area sqm",min_value=20.0)
resale_year=st.number_input("Resale Year",min_value=1990,max_value=2025,value=2024)
remaining_lease_months=st.number_input("Remaining_lease_month",min_value=0,value=600)
floor_start=st.number_input("Floor Starts",min_value=1,value=1)
floor_end=st.number_input("Floor End",min_value=2,value=2)
storey_mid=st.number_input("Storey mid",min_value=2,value=2)
input_data=pd.DataFrame({"town":[town],
                        "flat_type":[flat_types],
                        "flat_model":[flat_model],
                        "floor_area_sqm":[floor_area_sqm],
                        "resale_year":[resale_year],
                        "remaining_lease_months":[remaining_lease_months],
                        "floor_start":[floor_start],
                        "floor_end":[floor_end],
                        "storey_mid":[storey_mid]})
cat_cols=["town","flat_type","flat_model"]
cat_encoded=ohe_encoding.transform(input_data[cat_cols])
num_cols=["floor_area_sqm","resale_year","remaining_lease_months",
         "floor_start","floor_end","storey_mid"]
scaled_num=scaler.transform(input_data[num_cols])
x_input = np.hstack([cat_encoded,scaled_num])
if st.button("flat price prediction"):
    pred_log_price=hgbr.predict(x_input)
    actual_price=np.expm1(pred_log_price)
    st.success(f"predict flat price{actual_price[0]:,.2f}")

