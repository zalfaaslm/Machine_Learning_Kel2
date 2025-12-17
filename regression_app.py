import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Prediksi Produksi Daging Unggas",
    page_icon="🐔",
    layout="wide"
)

# =============================
# LOAD DATA & MODEL
# =============================
@st.cache_data
def load_data():
    return pd.read_csv('dataset_final.csv')

@st.cache_resource
def load_model():
    with open('regression_model.pkl', 'rb') as file:
        return pickle.load(file)

try:
    df = load_data()
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat data atau model: {e}")
    st.stop()

# =============================
# SIDEBAR
# =============================
st.sidebar.title("Menu")
menu = st.sidebar.radio(
    "Pilih Halaman",
    ["🏠 Beranda", "📊 EDA", "🤖 Prediksi"]
)

# =============================
# HALAMAN BERANDA
# =============================
if menu == "🏠 Beranda":
    st.title("🐔 Aplikasi Prediksi Produksi Daging Unggas")
    st.write("""""
    Aplikasi ini menggunakan **model Regresi Linear** untuk memprediksi total produksi daging unggas
    berdasarkan populasi unggas (ayam kampung, ayam pedaging, dan itik).
    """)

    st.subheader("Fitur Model")
    st.markdown("""
    - Populasi Ayam Kampung  
    - Populasi Ayam Pedaging  
    - Populasi Itik
    """)

    st.subheader("Tujuan")
    st.write("Membantu memberikan estimasi produksi daging unggas berdasarkan data populasi.")

# =============================
# HALAMAN EDA
# =============================
elif menu == "📊 EDA":
    st.title("📊 Exploratory Data Analysis (EDA)")

    # -------- Line Plot --------
    st.subheader("Tren Produksi dan Populasi")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        df.groupby('tahun')['total_produksi_daging'].sum().plot(ax=ax, marker='o')
        ax.set_title('Tren Total Produksi Daging per Tahun')
        ax.set_xlabel('Tahun')
        ax.set_ylabel('Total Produksi')
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        df.groupby('tahun')['ayam_pedaging'].sum().plot(ax=ax, marker='o', color='orange')
        ax.set_title('Tren Populasi Ayam Pedaging per Tahun')
        ax.set_xlabel('Tahun')
        ax.set_ylabel('Populasi')
        st.pyplot(fig)

    # -------- Box Plot --------
    st.subheader("Distribusi Data")
    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots()
        sns.boxplot(y=df['ayam_pedaging'], ax=ax)
        ax.set_title('Distribusi Populasi Ayam Pedaging')
        st.pyplot(fig)

    with col4:
        fig, ax = plt.subplots()
        sns.boxplot(y=df['total_produksi_daging'], ax=ax)
        ax.set_title('Distribusi Total Produksi Daging')
        st.pyplot(fig)

    # -------- Pie Chart --------
    st.subheader("Proporsi Populasi Unggas")
    total_pop = {
        'Ayam Kampung': df['ayam_kampung'].sum(),
        'Ayam Pedaging': df['ayam_pedaging'].sum(),
        'Itik': df['itik'].sum()
    }

    fig, ax = plt.subplots()
    ax.pie(
        total_pop.values(),
        labels=total_pop.keys(),
        autopct='%1.1f%%',
        startangle=140
    )
    ax.set_title('Proporsi Total Populasi Unggas')
    st.pyplot(fig)

    # -------- Correlation Matrix --------
    st.subheader("Matriks Korelasi")
    df_corr = df.drop(columns=['bps_nama_kecamatan'])
    corr = df_corr.corr()

    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    ax.set_title('Matriks Korelasi Fitur dan Target')
    st.pyplot(fig)

# =============================
# HALAMAN PREDIKSI
# =============================
elif menu == "🤖 Prediksi":
    st.title("🤖 Prediksi Produksi Daging Unggas")

    st.write("Masukkan nilai populasi unggas untuk mendapatkan estimasi produksi daging.")

    col1, col2, col3 = st.columns(3)

    with col1:
        ayam_kampung = st.number_input("Populasi Ayam Kampung", min_value=0.0, step=1000.0)
    with col2:
        ayam_pedaging = st.number_input("Populasi Ayam Pedaging", min_value=0.0, step=1000.0)
    with col3:
        itik = st.number_input("Populasi Itik", min_value=0.0, step=1000.0)

    if st.button("Prediksi"):
        input_data = np.array([[ayam_kampung, ayam_pedaging, itik]])
        prediction = model.predict(input_data)

        st.success(f"Estimasi Total Produksi Daging Unggas: {prediction[0]:,.2f}")

st.markdown("---")
st.caption("Model: Linear Regression | Aplikasi Streamlit Produksi Daging Unggas")