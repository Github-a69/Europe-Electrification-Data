import pandas as pd
import streamlit as st
from streamlit_extras.radial_menu import *
import plotly.express as px
import joblib
import category_encoders 
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from category_encoders import BinaryEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline


# setting up streamlit dashboard and loading the data and the model 

st.set_page_config(layout='wide',page_title='Europe Electrification')

# loading the clean dataset

df = pd.raed_csv('europe_data_clean.csv',index_col = False)
extra_trees = joblib.load('extra_trees.pkl')



# overview page


menu = radial_menu(options={ 'Overview': '📌', 'Analysis':'📊'  ,'Prediction': '📈', key ='menu',)

st.write(f"**Selected:** `{result['selection']}`")


if page == 'Overview':
    st.dataframe(df)


    
    # explaining features meaning
    cols = { '**consumption_twh**':' the final energy consumption in terawatt hours.',
            '**share_of_consumption_pct**' : 'the percentage share of the sector’s total final energy consumption accounted for by each fuel, across all fuels, within the same sector and year.',
            '**fuel**' : 'the type of fuel'}
                    
    for col, meaning in cols.items():
        with st.sidebar.expander(col):
            st.info(meaning)



    # General KPIs
    col1, col2, col3 , col4 ,col5= st.columns(4)


    avg_consumption = round(df['consumption_twh'].mean())
    avg_share= round(df['share_of_consumption_pct'].mean())
    total_sectors = len(df['sector_name'].unique())
    total_fuel = len(df['fuel'].unique())
   


    with col1:
        with st.container(border=True):
             st.metric("Tota Countries", 29)


    with col2:
        with st.container(border=True):
             st.metric("Total Sectors",total_sectors)

  with col3:
    with st.container(border=True):
         st.metric('Total Fuel Types',total_fuel)
    
    with col4:
        with st.container(border=True):
             st.metric('Average Exports Amount',avg_consumption, ' TWH')

    
    with col5:
        with st.container(border=True):
            st.metric("Average Fuel share", avg_share, "%")
























    
