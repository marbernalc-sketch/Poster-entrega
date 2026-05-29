#Poster econometría 2#
#Metodología Box Jenkins

# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from scipy.stats import jarque_bera, probplot
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ===============================

# 2. Base de datos
def cargar_datos():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "datos"
    data_path = DATA_DIR / "dato_posterIPC.csv"
    df = pd.read_csv(data_path, header=0, names=['Fecha', 'Valor'], parse_dates=['Fecha'],)
    df.set_index('Fecha', inplace=True)
    print(df.head())
    return df
# %%==============================
# índice de precios al consumidor- USA

# 3. Gráfico de la serie original
def graficar_serie(df_ipc):
    BASE_DIR = Path(__file__).resolve().parent
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    plt.figure(figsize=(12, 6))
    plt.plot(df_ipc.index, df_ipc['Valor'], label='Índice de Precios al Consumidor en EE.UU (1955-presente) ')
    plt.xlabel('Año')
    plt.ylabel('Variación Mensual del IPC (%)')
    plt.title('Serie Temporal del Índice de Precios al Consumidor - EE.UU')
    plt.gca().xaxis.set_major_locator(mdates.YearLocator(10))   
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.xticks(rotation=0)  
    plt.xlim(df_ipc.index.min(), df_ipc.index.max())
    plt.savefig(BASE_DIR / "serie_original.png")  
    plt.close()  


#  Gráficos FAC y FACP de la serie original 
def graficar_fac_facp(serie, sufijo="", archivo="fac_facp.png"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    BASE_DIR = Path(__file__).resolve().parent
    plot_acf(serie, ax=axes[0], lags=40, title="Función de Autocorrelación (ACF)")
    plot_pacf(serie, ax=axes[1], lags=40, title="Función de Autocorrelación Parcial (PACF)")
    plt.tight_layout()
    plt.savefig(BASE_DIR / archivo)
    plt.close()
    print(f"Guardada: {archivo}")

#ETAPA: Identificación del modelo ARIMA

#Comentario sobre la serie original: La serie en general no parece tener una tendencia clara, aunque en la mayoria de periodos parece variar alrededor de un valor constante entre 0 y 0.5. Sin embargo, se observan picos y caidas significativas en ciertos periodos y la varianza no parece ser constante. Los graficos de FAC y FACP muestran autocorrelaciones significativas con un decaimiento medianamente lento y oscilatorio en FAC y un poco más rápido en FACP, por tanto es posible inferir presencia de autocorrelación en la serie original de IPC.
# Comentario sobre la varianza de la serie original: La varianza de la serie original no parece ser constante a lo largo del tiempo estudiado (1955- 2024), lo que podría corregirse aplicando una transformación logarítmica a la serie (de acuerdo con lo estudiado en la clase)
# ===============================

#  Logaritmo de la serie
def logaritmo_y_graficar(df_ipc):
    # Elimina ceros antes de aplicar logaritmo
    df_sin_ceros = df_ipc[df_ipc['Valor'] > 0]
    ipc_serie_log = np.log(df_sin_ceros['Valor'])
    
    # Gráfica de la serie logarítmica
    BASE_DIR = Path(__file__).resolve().parent
    plt.figure(figsize=(12, 6))
    plt.plot(ipc_serie_log.index, ipc_serie_log, label='Serie Logarítmica')
    plt.xlabel('Fecha')
    plt.ylabel('Valor (log)')
    plt.title('Serie Temporal Logarítmica')
    plt.legend()
    plt.savefig(BASE_DIR / "serie_logaritmica.png")
    plt.close()
    
    # FAC, FACP de la serie logarítmica
    graficar_fac_facp(ipc_serie_log.dropna().reset_index(drop=True), "Logarítmica", "fac_facp_log.png")
    return ipc_serie_log

# 5. Prueba de estacionariedad (ADF)
def prueba_adf(serie, nombre="Serie"):
    result = adfuller(serie.dropna())
    print(f"\n── ADF: {nombre} ──")
    print(f"Estadístico: {result[0]:.4f}")
    print(f"p-valor:     {result[1]:.4f}")
    print(f"Lags:        {result[2]}")
    print("Valores críticos:")
    for key, val in result[4].items():
        print(f"  {key}: {val:.4f}")
#Aquí utilizamos la función por defecto de la prueba de ADF para la serie original, que incluye una constante pero no una tendencia. Esto se debe al analisis inicial sobre la media de la serie distinta a cero y la poca evidencia grafica de una tendencia clara.
#Como se observa en los resultados de la prueba ADF, el estadistico de prueba es menor al p-value al nivel de significancia del 5%, por tanto se rechaza la H0 a favor de la Hi, y podriamos concluir que la serie original es estacionaria (no tiene raíz unitaria).

# Prueba de estacionariedad (KPSS)
def prueba_kpss(serie, nombre="Serie"):
    kpss_result = kpss(serie, regression='c', nlags='auto')
    print(f"\n=== Test KPSS: {nombre} ===")
    print("Estadístico KPSS:", kpss_result[0])
    print("p-valor:", kpss_result[1])
    print("Rezagos usados:", kpss_result[2])
    print("Valores críticos:")
    for nivel, valor in kpss_result[3].items():
        print(f"{nivel}: {valor}")

#Considerando las limitaciones de la prueba ADF, utilizamos la prueba KPSS para complementar el análisis de estacionariedad de la serie original.

if __name__ == "__main__":
    df_ipc = cargar_datos()
    graficar_serie(df_ipc)
    graficar_fac_facp(df_ipc['Valor'], "Original", "fac_facp_original.png")
    prueba_adf(df_ipc['Valor'], "Original")
    prueba_kpss(df_ipc['Valor'], "Original")
    ipc_serie_log = logaritmo_y_graficar(df_ipc)
    from pathlib import Path
    print(Path(__file__).resolve().parent)
    
    #Tabla comparación pruebas de estacionariedad
    print("\nTabla de comparación de pruebas de estacionariedad:")
    print(f"{'Prueba':<20} {'Estadístico':<15} {'p-valor':<10} {'Conclusión'}")
    adf_result = adfuller(df_ipc['Valor'].dropna())     
    kpss_result = kpss(df_ipc['Valor'].dropna(), regression='c', nlags='auto')
    conclusion_adf = "Rechaza H0 (Estacionaria)" if adf_result[1] < 0.05 else "No rechaza H0 (No estacionaria)"
    conclusion_kpss = "Rechaza H0 (No estacionaria)" if kpss_result[1] < 0.05 else "No rechaza H0 (Estacionaria)"
    print(f"{'ADF':<20} {adf_result[0]:<15.4f} {adf_result[1]:<10.4f} {conclusion_adf}")
    print(f"{'KPSS':<20} {kpss_result[0]:<15.4f} {kpss_result[1]:<10.4f} {conclusion_kpss}")              

tabla_comparacion = pd.DataFrame({
    "Prueba": ["ADF", "KPSS"],
    "Estadístico": [adf_result[0], kpss_result[0]],
    "p-valor": [adf_result[1], kpss_result[1]],
    "Conclusión": [conclusion_adf, conclusion_kpss]
})
serie = df_ipc['Valor'].dropna()
tabla_comparacion = pd.DataFrame({
    "Prueba": ["ADF", "KPSS"],
    "Estadístico": [adf_result[0], kpss_result[0]],
    "p-valor": [adf_result[1], kpss_result[1]],
    "Conclusión": [conclusion_adf, conclusion_kpss]
})

BASE_DIR = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(8, 2))
ax.axis('off')
tabla_img = ax.table(cellText=tabla_comparacion.values,
                     colLabels=tabla_comparacion.columns,
                     cellLoc='center',
                     loc='center')
tabla_img.auto_set_font_size(False)
tabla_img.set_fontsize(10)
tabla_img.scale(1.2, 1.2)

plt.savefig(BASE_DIR / "tabla_comparacion_estacionariedad.png", bbox_inches='tight')
plt.close(fig)


# Identificar el modelo ARIMA --------------------------------
# Usando los criterios de información AIC y BIC para seleccionar el mejor modelo ARIMA
 
 # El modelo con el menor AIC y BIC, considerando los valores de p y q

modelo_final = ARIMA(serie, order=(1,0,2)).fit()
print(modelo_final.summary())

#----------------------------------------
# ETAPA: Validación de supuestos del modelo ARIMA
resid = modelo_final.resid

#Pruebas de normalidad, homocedasticidad y autocorrelación de los residuos:

#Pruebas de normalidad
jb_stat, jb_p = stats.jarque_bera(resid)

#Prueba ljung-box para autocorrelación de los residuos
lb_test = acorr_ljungbox(resid, lags=[10], return_df=True)

#Prueba ARCH para heterocedasticidad de los residuos
arch_test = het_arch(resid)

tabla_pruebas = pd.DataFrame({
        "Prueba": ["Jarque-Bera", "Ljung-Box (10)", "ARCH"],
        "Estadístico": [jb_stat, lb_test["lb_stat"].values[0], arch_test[0]],
        "p-valor": [jb_p, lb_test["lb_pvalue"].values[0], arch_test[1]]
    })

print("\n=== Tabla resumen de pruebas de diagnóstico ===")
print(tabla_pruebas.to_string(index=False))


tabla_supuestos = pd.DataFrame({
    "Prueba": ["Jarque-Bera", "Ljung-Box (10)", "ARCH"],
    "Estadístico": [jb_stat, lb_test["lb_stat"].values[0], arch_test[0]],
    "p-valor": [jb_p, lb_test["lb_pvalue"].values[0], arch_test[1]],
    "Conclusión": [
        "Normalidad" if jb_p > 0.05 else "No normalidad",
        "No autocorrelación" if lb_test["lb_pvalue"].values[0] > 0.05 else "Autocorrelación",
        "Homocedasticidad" if arch_test[1] > 0.05 else "Heterocedasticidad"
    ]
})

BASE_DIR = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(9, 2.5))
ax.axis('off')
tabla_img = ax.table(cellText=tabla_supuestos.values,
                     colLabels=tabla_supuestos.columns,
                     cellLoc='center',
                     loc='center')
tabla_img.auto_set_font_size(False)
tabla_img.set_fontsize(10)
tabla_img.scale(1.2, 1.2)

plt.savefig(BASE_DIR / "tabla_validacion_supuestos.png", bbox_inches='tight')
plt.close(fig)


# ETAPA: Pronóstico con el modelo ARIMA seleccionado


