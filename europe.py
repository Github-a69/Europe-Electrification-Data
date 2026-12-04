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

st.set_page_config(layout='wide',page_title='Europe Electrification')
st.title('Europe Electrification - Energy Ember')

# loading the clean dataset and the model

@st.cache_data  # loading and keeping dataset in memory instead of recreating it every time the app runs
def load_data():
    return pd.read_csv('europe_electrification_clean.csv',index_col = False)

df = load_data()



@st.cache_resource  # loading and keeping model resource in memory instead of recreating it every time the app runs
def load_model():
    return joblib.load('extra_trees.pkl')

extra_trees = load_model()

# overview page


page =st.sidebar.radio("Select",[ 'Overview', 'Analysis'  ,'Prediction'])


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
    col1, col2, col3  = st.columns(3)


    avg_consumption = round(df['consumption_twh'].mean())
    avg_share= round(df['share_of_consumption_pct'].mean())
    
   


    with col1:
        with st.container(border=True):
             st.metric("Tota Countries", 29)


    
    with col2:
        with st.container(border=True):
             st.metric('Average Energy Usage',avg_consumption, ' TWH')

    
    with col3:
        with st.container(border=True):
             st.metric("Average Fuel share", avg_share, "%")




    st.success("""This dataset tracks how quickly electricity is replacing fossil fuels in final energy use across 29 European countries.
    It contains final energy consumption by sector and subsector, the share of electricity in that consumption, domestic heat pump sales and stock, electric vehicle deployment, 
    and the fossil fuel use avoided by electrification.""")



# analysis and visualization page

elif page == 'Analysis' :
    tab1,tab2,tab3,tab4,tab5 = st.tabs(['Time Series','Energy by Sector','Energy by Fuel Type','Sector vs. Fuel', 'Summary'])

    with tab1 :
         year_fuel = df[df['fuel']!= 'Other'].groupby(['year', 'fuel'])['consumption_twh'].mean().reset_index()

         line = px.line(year_fuel,x='year',y='consumption_twh',color='fuel',color_discrete_map={'Renewables': 'mediumvioletred', 'Electricity':'fuchsia','Heat':'deeppink',
                'Oil': 'skyblue','Coal':'yellowgreen','Gas':'dodgerblue','Other fossil':'deepskyblue'},
         title='Average Energy Consumption by Fuel Type Over Time',markers= True)
         st.plotly_chart(line,use_container_width=True)

    

    with tab2:

        col4,col5=st.columns(2)

        sector_group = df[df['sector_name'] != 'All sectors' ].groupby('sector_name')['consumption_twh'].mean().reset_index().sort_values('consumption_twh',
                                                                                                                                  ascending=False)
        bar_1 = px.bar(sector_group,x = 'sector_name', y = 'consumption_twh', title = 'Average Energy Consumption By Sector',
                  color_discrete_sequence=['deepskyblue'],barmode = 'group' )
        st.plotly_chart(bar_1,use_container_width=True)

        
        sector_group_2 = df[df['sector_name'] != 'All sectors' ].groupby('sector_name')['share_of_consumption_pct'].sum().reset_index().sort_values('share_of_consumption_pct',
                                                                                                                                  ascending=False)
        bar_2 = px.bar(sector_group_2,x = 'sector_name', y = 'share_of_consumption_pct', title = 'Share of Consumption By Sector',
                  color_discrete_sequence=['cornflowerblue'],barmode = 'group' )
        st.plotly_chart(bar_2,use_container_width=True)






    with tab3:
         fuel_group = df[df['fuel'] != 'Other' ].groupby('fuel')['consumption_twh'].mean().reset_index().sort_values('consumption_twh',ascending=False)
         bar_3 = px.bar(fuel_group,x = 'fuel', y = 'consumption_twh', title = 'Average Energy Consumption By Fuel',
                      color_discrete_sequence=['lightskyblue'],barmode = 'group' )

         st.plotly_chart(bar_3,use_container_width=True)



    with tab4:
         fuel_map = {'Coal':'Nonrenewables','Gas':'Nonrenewables','Other fossil':'Nonrenewables','Oil':'Nonrenewables',
                       'Heat':'Renewables','Electricity':'Renewables'}
         df_fuel = df.replace(fuel_map)
            
         sector_fuel =  df_fuel[(df_fuel['sector_name'] != 'All sectors' ) &(df_fuel['fuel']!= 'Other')].groupby(['sector_name', 'fuel']).size().reset_index(name='count')
         bar_4 = px.bar(sector_fuel,x = 'sector_name',  y='count', color ='fuel', title = ' Sector vs. Fuel Type',
                            color_discrete_map={'Renewables': 'mediumvioletred', 'Nonrenewables': 'skyblue'},  barmode = 'group' )
         st.plotly_chart(bar_4,use_container_width=True)



    
    with tab5:
         st.write("**Key Insights**")
         st.info('Renewable Energy usage has incresed over time across Europe but it did not replace fossil fuel significantly and did not help decrease dependency on fossil fuels.')
         st.info('Oil and Gas still are the most adopted energy sources across europe despite the rise of different kinds and technologies of clean energy')
         st.info('Industry sector has the highest share of Energ usage.')
         st.info('European countries adoption for renewable energy is quite similar , they do not vary in a notable way.')

         
               

 # prediction page

else:

    # Filters

    st.sidebar.header('Filters')

    country = st.sidebar.selectbox('**Country**',df['country_or_region'].unique())
    sector=st.sidebar.selectbox('**Sector**',df['sector_name'].unique())
    fuel =st.sidebar.selectbox('**Fuel**',df['fuel'].unique())


    consumption = st.sidebar.slider('consumption_twh',min_value=float(df['consumption_twh'].min()),
                                                    max_value= float(df['consumption_twh'].max()))


    year = st.sidebar.number_input("Year",min_value=2000,max_value=2027,value=2027,step=1)




    
    # Prediction

    if st.button("**Share of Energy Estimate**"):
        df_prediction = pd.DataFrame(data= [[year,country,sector,fuel,consumption]],columns=df.drop( 'share_of_consumption_pct',axis=1).columns)
        
        
        try:
            st.table(df_prediction)
            result = extra_trees.predict(df_prediction)[0]
            

            prediction = extra_trees.predict(df_prediction)
            st.success(f" Estimated Share of Energy :{prediction[0]} % ")
        except Exception as e:
            st.error(f"Prediction Error: {e}")


















    
