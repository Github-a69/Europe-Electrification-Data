import pandas as pd
import streamlit as st
import plotly.express as px
import joblib
import category_encoders 
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from category_encoders import BinaryEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline


# setting up streamlit dashboard and loading the data and the model 

st.set_page_config(layout='wide',page_title='Europe Electrificatio')

extra_trees = joblib.load('extra_trees.pkl')
