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

df = pd.read_csv('europe_data_clean.csv',index_col = False)

import os
import traceback
import joblib

model_path = os.path.join(os.getcwd(), "extra_trees.pkl")

st.write("Model path:", model_path)
st.write("Exists:", os.path.isfile(model_path))
st.write("Size:", os.path.getsize(model_path))

try:
    extra_trees = joblib.load(model_path)
    st.success("Model loaded successfully!")

except Exception:
    st.code(traceback.format_exc())
    st.stop()
try:
    extra_trees = joblib.load('extra_trees.pkl')

except Exception as e:
    st.error(f"Exception type: {type(e).__name__}")
    st.code(repr(e))
    st.stop()




# overview page


menu = radial_menu(options={ 'Overview': '📌', 'Analysis':'📊'  ,'Prediction': '📈'})

st.write(f"**Selected:** `{result['selection']}`")


if menu == 'Overview':
    st.dataframe(df)


    
    # explaining features meaning
    cols = { '**consumption_twh**':' the final energy consumption in terawatt hours.',
            '**share_of_consumption_pct**' : 'the percentage share of the sector’s total final energy consumption accounted for by each fuel, across all fuels, within the same sector and year.',
            '**fuel**' : 'the type of fuel'}
                    
    for col, meaning in cols.items():
        with st.sidebar.expander(col):
            st.info(meaning)



    # General KPIs
    col1, col2, col3  = st.columns(4)


    avg_consumption = round(df['consumption_twh'].mean())
    avg_share= round(df['share_of_consumption_pct'].mean())
    
   


    with col1:
        with st.container(border=True):
             st.metric("Tota Countries", 29)


    
    with col2:
        with st.container(border=True):
             st.metric('Average Exports Amount',avg_consumption, ' TWH')

    
    with col3:
        with st.container(border=True):
             st.metric("Average Fuel share", avg_share, "%")




    st.info("""This dataset tracks how quickly electricity is replacing fossil fuels in final energy use across 29 European countries.
    It contains final energy consumption by sector and subsector, the share of electricity in that consumption, domestic heat pump sales and stock, electric vehicle deployment, 
    and the fossil fuel use avoided by electrification.""")



# analysis and visualization page

elif menu == 'Analysis' :
    tab1,tab2,tab3,tab4,tab5 = st.tabs(['Time Series','Energy by Sector','Energy by Fuel Type','Sector vs. Fuel', 'Summary'])

    with tab1 :
         with col6 :
              year_fuel = df[df['fuel']!= 'Other'].groupby(['year', 'fuel'])['consumption_twh'].mean().reset_index()

              line = px.line(year_fuel,x='year',y='consumption_twh',color='fuel',color_discrete_map={'Renewables': 'mediumvioletred', 'Electricity':'fuchsia','Heat':'deeppink',
                'Oil': 'skyblue','Coal':'yellowgreen','Gas':'dodgerblue','Other fossil':'deepskyblue'},
              title='Average Energy Consumption by Fuel Type Over Time',markers= True)
              st.plotly_chart(line,container_width=True)

    

    with tab2:
         with col7:
              sector_group_2 = df[df['sector_name'] != 'All sectors' ].groupby('sector_name')['share_of_consumption_pct'].sum().reset_index().sort_values('share_of_consumption_pct',
                                                                                                                                  ascending=False)
              bar_2 = px.bar(sector_group_2,x = 'sector_name', y = 'share_of_consumption_pct', title = 'Share of Consumption By Sector',
                  color_discrete_sequence=['cornflowerblue'],barmode = 'group' )
              st.plotly_chart(bar_2,container_width=True)






    with tab3:
         with col8:
              fuel_group = df[df['fuel'] != 'Other' ].groupby('fuel')['consumption_twh'].mean().reset_index().sort_values('consumption_twh',ascending=False)
              bar_3 = px.bar(fuel_group,x = 'fuel', y = 'consumption_twh', title = 'Average Energy Consumption By Fuel',
                      color_discrete_sequence=['lightskyblue'],barmode = 'group' )

              st.plotly_chart(bar_3,container_width=True)



    with tab4:
         with col9:
             
              fuel_map = {'Coal':'Nonrenewables','Gas':'Nonrenewables','Other fossil':'Nonrenewables','Oil':'Nonrenewables',
                       'Heat':'Renewables','Electricity':'Renewables'}
              df_fuel = df.replace(fuel_map)
            
              sector_fuel =  df_fuel[(df_fuel['sector_name'] != 'All sectors' ) &(df_fuel['fuel']!= 'Other')].groupby(['sector_name', 'fuel']).size().reset_index(name='count')
              bar_4 = px.bar(sector_fuel,x = 'sector_name',  y='count', color ='fuel', title = ' Sector vs. Fuel Type',
                            color_discrete_map={'Renewables': 'mediumvioletred', 'Nonrenewables': 'skyblue'},  barmode = 'group' )
              st.plotly_chart(bar_4,container_width=True)



    
    with tab5:
         st.success(""" """)
               

 # prediction page

else:
    st.image("https://www.istockphoto.com/photo/renewable-energy-concept-with-hand-holding-wooden-battery-icon-glowing-at-sunset-gm2254314376-667635911?utm_source=unsplash&utm_medium=affiliate&utm_campaign=srp_photos_bottom&utm_content=https%3A%2F%2Funsplash.com%2Fs%2Fphotos%2Felectrificaion&utm_term=electrificaion%3A%3A%3A%3Aac87b2de-8892-446f-b150-a485fd6797d8")
    

  
    

    # Filters

    st.sidebar.header('Filters')

    country = st.sidebar.selectbox('**Country**',df['country_or_region'].unique())
    sector=st.sidebar.selectbox('**Sector**',df['sector_name'].unique())
    fuel =st.sidebar.selectbox('**Fuel**',df['fuel'].unique())


    consumption = st.sidebar.slider('consumption_twh',min_value=float(df['consumption_twh)'].min()),
                                                    max_value= float(df['consumption_twh'].max()))


    year = st.sidebar.number_input("Year",min_value=2000,max_value=2027,value=2027,step=1)




    
    # Prediction

    if st.button("**Share of Energy Estimate**"):
        df_prediction = pd.DataFrame(data= [[year,country,sector,fuel,consumption]],
                    columns=df.drop( 'share_of_consumption_pct',axis=1).columns)
        try:
            st.table(df_prediction)
            result = extra_trees.predict(df_prediction)[0]
            prediction = extra_trees.predict(df_prediction)
            st.success(f" Estimated Share of Energy :{prediction[0]} % ")
        except Exception as e:
            st.error(f"Prediction Error: {e}")


















    
