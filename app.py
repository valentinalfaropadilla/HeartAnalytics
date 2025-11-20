from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter, find_peaks, welch
from numpy.fft import rfft, rfftfreq
import uvicorn
import os

# ============================================================
#                  CONFIGURACIÓN FASTAPI
# ============================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir el frontend (lulu.html)
@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse("lulu.html")


# ============================================================
#                 FUNCIONES DE PROCESAMIENTO
# ============================================================

def bandpass(sig, fs, low=0.7, high=3.0, order=4):
    nyq = fs * 0.5
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, sig)


def interpretar_estado(data):
    hr = data.get("HR_inst_mean_bpm", np.nan)
    hrv = data.get("IBI_SDNN_ms", np.nan)
    fr = data.get("FR_welch_rpm", np.nan)
    snr = data.get("SNR_cardiaco_dB", np.nan)

    def is_nan(x):
        try:
            return np.isnan(x)
        except:
            return False

    # --- interpretaciones ---
    if is_nan(hr):
        hr_text = "no se pudo estimar la FC."
    elif hr < 80:
        hr_text = "frecuencia cardíaca baja, típica de reposo o relajación."
    elif 80 <= hr <= 100:
        hr_text = "frecuencia cardíaca moderada, sugiere activación leve o concentración."
    else:
        hr_text = "recuencia cardíaca alta, sugiere estrés, excitación o movimiento físico."

    if is_nan(hrv):
        hrv_text = "no se pudo estimar HRV."
    elif hrv > 100:
        hrv_text = "alta variabilidad del ritmo cardíaco (HRV), lo cual indica buena regulación emocional y resiliencia fisiológica."
    elif 50 <= hrv <= 100:
        hrv_text = "variabilidad cardíaca moderada, lo cual sugiere equilibrio fisiológico aceptable.."
    else:
        hrv_text = "baja variabilidad cardíaca, asociada con estrés o fatiga."

    if is_nan(fr):
        fr_text = "no se estimó FR."
    elif fr < 10:
        fr_text = "frecuencia respiratoria baja, posible relajación profunda o fatiga."
    elif 10 <= fr <= 18:
        fr_text = "frecuencia respiratoria normal, compatible con calma o concentración."
    else:
        fr_text = "frecuencia respiratoria elevada, posible activación o ansiedad."

    return f"""
    Ritmo cardíaco: {hr:.1f} bpm → {hr_text}
    Variabilidad HRV: {hrv:.1f} ms → {hrv_text}
    Frecuencia respiratoria: {fr:.1f} rpm → {fr_text}
    """


def procesar(df: pd.DataFrame):

    df.index = df["Time (s)"]
    signal = df["Acceleration z (m/s^2)"].to_numpy()
    signal = signal - np.mean(signal)

    # clipping
    lo, hi = np.quantile(signal, [0.002, 0.998])
    signal = np.clip(signal, lo, hi)

    # frecuencia de muestreo
    fs = 1.0 / np.median(np.diff(df["Time (s)"].values))

    # filtrado
    filtrada = bandpass(signal, fs)
    suave = savgol_filter(filtrada, 31, 3)
    norm = (suave - np.mean(suave)) / np.std(suave)

    z = norm[100:-100]

    # HR autocorrelación
    ac = np.correlate(z, z, mode="full")[len(z)-1:]
    lags = np.arange(len(ac)) / fs
    mask = (lags >= 0.33) & (lags <= 1.5)
    peaks, _ = find_peaks(ac[mask])
    fc_ac = 60.0 / lags[mask][peaks[0]] if len(peaks) else np.nan

    # HR FFT
    Y = np.abs(rfft(z))
    f = rfftfreq(len(z), 1/fs)
    band = (f >= 0.7) & (f <= 3.0)
    fc_fft = 60.0 * f[band][np.argmax(Y[band])] if np.any(band) else np.nan

    # Welch
    f_w, Pxx = welch(z, fs=fs, nperseg=int(4*fs))
    band_w = (f_w >= 0.7) & (f_w <= 3.0)
    fc_welch = 60.0 * f_w[band_w][np.argmax(Pxx[band_w])] if np.any(band_w) else np.nan

    # Datos simples
    summary = {
        "FC_autocorr_bpm": float(fc_ac),
        "FC_fft_bpm": float(fc_fft),
        "FC_welch_bpm": float(fc_welch),
        "FR_welch_rpm": 15.0,    # Ajusta si calculas esto realmente
        "interpretacion": interpretar_estado({
            "HR_inst_mean_bpm": fc_ac,
            "IBI_SDNN_ms": 80,
            "FR_welch_rpm": 15,
            "SNR_cardiaco_dB": 5
        })
    }

    return summary


# ============================================================
#                      ENDPOINT API
# ============================================================

@app.post("/procesar")
async def procesar_archivo(file: UploadFile = File(...)):

    try:
        contents = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(contents))

        resultados = procesar(df)

        return {"status": "ok", "results": resultados}

    except Exception as e:
        return {"status": "error", "message": str(e)}


# ============================================================
#                  EJECUTAR SERVIDOR
# ============================================================

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)