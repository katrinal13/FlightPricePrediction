 # Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec
import streamlit as st

def train_domestic_feature(feature):
    X = dfD[["nsmiles"]]
    y = dfD[feature]
    model = LinearRegression()
    model.fit(X,y)
    return model

# Starting streamlit page
st.title("Flight Price Predictor (Domestic & International)")

domestic = st.file_uploader("Domestic", type=["csv"])
international = st.file_uploader("International", type=["csv"])

if domestic is not None and international is not None:
    dfD = pd.read_csv(domestic)
    dfI = pd.read_csv(international)
    
    view = st.radio("Select data type:", ["Domestic", "International"], horizontal=True)
    if view == "Domestic":
    
        st.subheader("Domestic Data Preview")
        st.dataframe(dfD.head())
        
        st.subheader("Null Values")
        st.write("Domestic:", dfD.isnull().sum())
        
        # Drop null values
        dfD.dropna()

        # Filling in missing values
        dfD['lf_ms'] = dfD['lf_ms'].fillna(dfD['lf_ms'].mean())
        dfD['fare_low'] = dfD['fare_low'].fillna(dfD['fare_low'].mean())
    
        st.header("Domestic Flights")

        # plt.figure(figsize=(15,10))
        # gs = gridspec.GridSpec(2,2)

        fig1, ax1 = plt.subplots()
        # ax1 = plt.subplot(gs[0,0])
        sns.histplot(dfD['fare'], bins=10, kde=True, ax=ax1)
        ax1.set_title("Distribution of Domestic Prices")
        ax1.set_xlabel("Price ($)")
        ax1.set_ylabel("Frequency")
        st.pyplot(fig1)

        fig2, ax2 = plt.subplots()
        # ax2 = plt.subplot(gs[0,1])
        sns.scatterplot(x='nsmiles', y='fare', hue='Year', data=dfD, s=50, ax=ax2)
        ax2.set_title("Scatter Plot: Miles vs. Price")
        ax2.set_xlabel("Miles")
        ax2.set_ylabel("Price ($)")
        st.pyplot(fig2)

        fig3, ax3 = plt.subplots()
        # ax3 = plt.subplot(gs[1,0])
        sns.countplot(x='Year', data=dfD, ax=ax3)
        ax3.set_title("Count of Flights by Year")
        ax3.set_xlabel("Year")
        ax3.set_ylabel("Number of Flights")
        ax3.set_xticks(range(0, len(dfD['Year'].unique()), 4))
        st.pyplot(fig3)

        fig4, ax4 = plt.subplots()
        # ax4 = plt.subplot(gs[1,1])
        sns.boxplot(x='Year', y='fare', data=dfD, ax=ax4)
        ax4.set_title("Box Plot: Price by Year")
        ax4.set_xlabel("Year")
        ax4.set_ylabel("Price ($)")
        ax4.set_xticks(range(0, len(dfD['Year'].unique()), 4)) 
        st.pyplot(fig4)

        # plt.figure(figsize=(15,10))
        # gs = gridspec.GridSpec(2,2)
        
        # Start training domestic flights
        # Splitting data into features (X) and target (y)
        st.header("Training Domestic Data")
        X = dfD[["nsmiles", "Year", "quarter", "passengers", "fare_lg", "fare_low", "large_ms"]]
        y = dfD["fare"]

        # Splitting into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        st.subheader("Domestic Model Data")
        st.metric("Mean Squared Error", f"{mse:.2f}")
        st.metric("R-squared (R²)", f"{r2:.3f}")

        # print(f"Mean Squared Error: {mse}")
        # print(f"R-squared: {r2}")

        st.subheader("Domestic Raw Prediction Data")
        fig, ax = plt.subplots()
        sns.regplot(x='nsmiles', y='fare', data=dfD)
        ax.set_title("Miles vs Fare Prediction Model")
        st.pyplot(fig)
        
        st.subheader("Domestic Prediction Model")
        fig, ax = plt.subplots()
        ax.scatter(y_test, y_pred, alpha=0.6)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
        ax.set_title("Random Forest: Actual vs Predicted Fare")
        ax.set_xlabel("Actual Fare")
        ax.set_ylabel("Predicted Fare")
        ax.grid(True)
        st.pyplot(fig)
        
        st.subheader("Predict Domestic Flight Price")
        
        # Find relationship between miles and variables customers don't know
        fare_lg = train_domestic_feature("fare_lg")
        fare_low = train_domestic_feature("fare_low")
        large_ms = train_domestic_feature("large_ms")
        passengers = train_domestic_feature("passengers")
        
        nsmiles = st.slider("Distance (miles)", min_value=int(dfD["nsmiles"].min()), max_value=int(dfD["nsmiles"].max()), value=int(dfD["nsmiles"].median()), step=10)
        year = st.number_input("Year", min_value=int(dfD["Year"].min()), max_value=int(dfD["Year"].max()), value=int(dfD["Year"].median()), step=1)
        quarter = st.selectbox("Quarter of Year", options=[1, 2, 3, 4], index=0)
        
        miles = pd.DataFrame({"nsmiles": [nsmiles]})
        fare_lg = fare_lg.predict(miles)[0]
        fare_low = fare_low.predict(miles)[0]
        large_ms = large_ms.predict(miles)[0]
        passengers = passengers.predict(miles)[0]
        
        user_input = pd.DataFrame({
            "nsmiles": [nsmiles],
            "Year": [year],
            "quarter": [quarter],
            "passengers": [passengers],
            "fare_lg": [fare_lg],
            "fare_low": [fare_low],
            "large_ms": [large_ms]
        })
        
        predicted_fare = model.predict(user_input)[0]
        st.success(f"Predicted Domestic Fare: ${predicted_fare:.2f}")
        
    if view == "International":
        
        st.subheader("International Data Preview")
        st.dataframe(dfI.head())
        
        st.subheader("Null Values")
        st.write("International:", dfI.isnull().sum())

        # Drop null values
        dfI.dropna()

        # Converting price column to number type
        dfI['AvgTicketPrice'] = dfI['AvgTicketPrice'].str.replace('$', '', regex=False)
        dfI['AvgTicketPrice'] = dfI['AvgTicketPrice'].str.replace(',', '', regex=False)
        dfI['AvgTicketPrice'] = dfI['AvgTicketPrice'].astype('float64')
        dfI['DistanceMiles'] = dfI['DistanceMiles'].str.replace(',', '', regex=False)
        dfI['DistanceMiles'] = dfI['DistanceMiles'].astype('float64')
        dfI['FlightTimeMin'] = pd.to_numeric(dfI['FlightTimeMin'], errors='coerce')
        
        st.header("International Flights")
        fig5, ax1 = plt.subplots()
        # ax1 = plt.subplot(gs[0,0])
        sns.histplot(dfI['AvgTicketPrice'], bins=10, kde=True, ax=ax1)
        ax1.set_title("Distribution of International Prices")
        ax1.set_xlabel("Price ($)")
        ax1.set_ylabel("Frequency")
        st.pyplot(fig5)

        fig6, ax2 = plt.subplots()
        # ax2 = plt.subplot(gs[0,1])
        sns.scatterplot(x='FlightTimeMin', y='AvgTicketPrice', hue='DestCountry', data=dfI, s=100, ax=ax2)
        ax2.set_title("Scatter Plot: FlightTime vs. Price")
        ax2.set_xlabel("Duration (Minutes)")
        ax2.set_ylabel("Price ($)")
        ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        st.pyplot(fig6)

        fig7, ax3 = plt.subplots()
        # ax3 = plt.subplot(gs[1,0])
        sns.countplot(x='hour_of_day', data=dfI, ax=ax3)
        ax3.set_title("Count of Flights by Departure Hour")
        ax3.set_xlabel("Hour of Day")
        ax3.set_ylabel("Number of Flights")
        st.pyplot(fig7)

        fig8, ax4 = plt.subplots()
        # ax4 = plt.subplot(gs[1,1])
        sns.boxplot(x='hour_of_day', y='AvgTicketPrice', data=dfI, ax=ax4)
        ax4.set_title("Box Plot: Price by Hour")
        ax4.set_xlabel("Hour of Day")
        ax4.set_ylabel("Price ($)")
        st.pyplot(fig8)

        
        # Start training international flights
        # Splitting data into features (X) and target (y)
        st.header("Training International Data")
        X = dfI[["DistanceMiles", "FlightTimeMin", "dayOfWeek", "hour_of_day", "DestCountry", "OriginCountry", "DestRegion", "OriginRegion", "DestAirportID", "DestCityName", "Origin"]]
        
        # Encoding country for RandomForest
        X = pd.get_dummies(X, columns=["DestCountry", "OriginCountry", "DestRegion", "OriginRegion", "DestAirportID", "DestCityName", "Origin"])
        y = dfI["AvgTicketPrice"]

        # Splitting into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        st.subheader("International Model Data")
        st.metric("Mean Squared Error", f"{mse:.2f}")
        st.metric("R-squared (R²)", f"{r2:.3f}")

        # print(f"Mean Squared Error: {mse}")
        # print(f"R-squared: {r2}")

        st.subheader("International Raw Prediction Data")
        fig, ax = plt.subplots()
        sns.regplot(x='DistanceMiles', y='AvgTicketPrice', data=dfI)
        ax.set_title("Miles vs Fare Prediction Model")
        st.pyplot(fig)
        
        st.subheader("International Prediction Model")
        fig, ax = plt.subplots()
        ax.scatter(y_test, y_pred, alpha=0.6)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
        ax.set_title("Random Forest: Actual vs Predicted Fare")
        ax.set_xlabel("Actual Fare")
        ax.set_ylabel("Predicted Fare")
        ax.grid(True)
        st.pyplot(fig)
        
        st.subheader("Predict International Flight Price")

        miles = st.slider("Distance (Miles)", int(dfI["DistanceMiles"].min()), int(dfI["DistanceMiles"].max()), 3000, step=100)
        duration = st.slider("Flight Duration (Minutes)", 30, 1440, 600, step=10)
        hour_of_day = st.slider("Departure Hour", 0, 23, 12)
        day_of_week = st.selectbox("Day of Week (0=Mon, 6=Sun)", list(range(7)))

        dest_country = st.selectbox("Destination Country", sorted(dfI["DestCountry"].dropna().unique()))
        origin_country = st.selectbox("Origin Country", sorted(dfI["OriginCountry"].dropna().unique()))
        dest_region = st.selectbox("Destination Region", sorted(dfI["DestRegion"].dropna().unique()))
        origin_region = st.selectbox("Origin Region", sorted(dfI["OriginRegion"].dropna().unique()))
        dest_airport = st.selectbox("Destination Airport ID", sorted(dfI["DestAirportID"].dropna().unique()))
        dest_city = st.selectbox("Destination City", sorted(dfI["DestCityName"].dropna().unique()))
        origin = st.selectbox("Origin Airport ID", sorted(dfI["Origin"].dropna().unique()))
        
        user_input = pd.DataFrame({
            "DistanceMiles": [miles],
            "FlightTimeMin": [duration],
            "hour_of_day": [hour_of_day],
            "dayOfWeek": [day_of_week],
            "DestCountry": [dest_country],
            "OriginCountry": [origin_country],
            "DestRegion": [dest_region],
            "OriginRegion": [origin_region],
            "DestAirportID": [dest_airport],
            "DestCityName": [dest_city],
            "Origin": [origin]
        })
        
        # Encoding named values into numeric values
        enc = pd.get_dummies(user_input)
        
        # Filling missing columns with 0
        enc = enc.reindex(columns=X.columns, fill_value=0)
        
        predicted_price = model.predict(enc)[0]
        st.success(f"Predicted International Fare: ${predicted_price:.2f}")
else:
    st.warning("Please upload files to proceed.")