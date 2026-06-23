from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

import parselmouth
from parselmouth.praat import call
import librosa
import numpy as np
import tempfile
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Voice Stress Backend Running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/analyze")
async def analyze(audio_file: UploadFile = File(...)):

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
            temp.write(await audio_file.read())
            temp_path = temp.name

        # Load audio
        audio, sr = librosa.load(temp_path, sr=None)

        duration = len(audio) / sr

        # ==========================
        # WAVEFORM
        # ==========================

        time_axis = np.linspace(0, duration, len(audio))

        max_points = 3000
        step = max(1, len(audio) // max_points)

        waveform_time = time_axis[::step].tolist()
        waveform_amp = audio[::step].tolist()

        # ==========================
        # ZCR
        # ==========================

        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        zcr_times = librosa.times_like(zcr, sr=sr)

        # ==========================
        # SPECTRAL CENTROID
        # ==========================

        centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )[0]

        centroid_times = librosa.times_like(
            centroid,
            sr=sr
        )

        # ==========================
        # F0 / PITCH
        # ==========================

        f0, voiced_flag, voiced_prob = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7')
        )

        pitch_times = librosa.times_like(f0, sr=sr)

        valid_f0 = f0[~np.isnan(f0)]

        if len(valid_f0) > 0:
            pitch_mean = float(np.mean(valid_f0))
            pitch_min = float(np.min(valid_f0))
            pitch_max = float(np.max(valid_f0))
            pitch_std = float(np.std(valid_f0))
        else:
            pitch_mean = 0
            pitch_min = 0
            pitch_max = 0
            pitch_std = 0

        f0_values = np.nan_to_num(f0, nan=0.0)

        # ==========================
        # FORMANTS (F1, F2, F3)
        # ==========================

        sound = parselmouth.Sound(temp_path)

        formant = sound.to_formant_burg()

        formant_times = np.arange(
            0,
            sound.duration,
            0.01
        )

        f1 = []
        f2 = []
        f3 = []

        for t in formant_times:
            try:
                f1_val = formant.get_value_at_time(1, t)
                f2_val = formant.get_value_at_time(2, t)
                f3_val = formant.get_value_at_time(3, t)

                f1.append(0 if np.isnan(f1_val) else f1_val)
                f2.append(0 if np.isnan(f2_val) else f2_val)
                f3.append(0 if np.isnan(f3_val) else f3_val)

            except:
                f1.append(0)
                f2.append(0)
                f3.append(0)

        valid_f1 = [x for x in f1 if x > 0]
        valid_f2 = [x for x in f2 if x > 0]
        valid_f3 = [x for x in f3 if x > 0]

        mean_f1 = float(np.mean(valid_f1)) if valid_f1 else 0
        mean_f2 = float(np.mean(valid_f2)) if valid_f2 else 0
        mean_f3 = float(np.mean(valid_f3)) if valid_f3 else 0
        # ==========================
        # HNR
        # ==========================

        harmonicity = sound.to_harmonicity_cc(
            time_step=0.01,
            minimum_pitch=75
        )

        hnr_values = []

        for t in formant_times:

            try:

                hnr = harmonicity.get_value(t)

                if np.isnan(hnr):
                    continue

                if hnr < -10:
                    continue

                if hnr > 50:
                    continue

                hnr_values.append(float(hnr))

            except:
                pass

        mean_hnr = (
            float(np.mean(hnr_values))
            if len(hnr_values) > 0
            else 0
        )
        print("HNR Count:", len(hnr_values))

        if len(hnr_values) > 0:
            print("HNR Min:", np.min(hnr_values))
            print("HNR Max:", np.max(hnr_values))
            print("HNR Mean:", mean_hnr)
        
        # ==========================
        # JITTER & SHIMMER
        # ==========================

        point_process = call(
            sound,
            "To PointProcess (periodic, cc)",
            60,
            400
        )

        jitter_local = call(
            point_process,
            "Get jitter (local)",
            0,
            0,
            0.0001,
            0.02,
            1.3
        )

        shimmer_local = call(
            [sound, point_process],
            "Get shimmer (local)",
            0,
            0,
            0.0001,
            0.02,
            1.3,
            1.6
        )

        if np.isnan(jitter_local):
            jitter_local = 0

        if np.isnan(shimmer_local):
            shimmer_local = 0

        jitter_percent = float(jitter_local * 100)
        shimmer_percent = float(shimmer_local * 100)
 
        # ==========================
        # STRESS ANALYSIS
        # ==========================

        pitch_score = min(
            pitch_std / 50,
            1.0
        )

        hnr_score = min(
            max((20 - mean_hnr) / 20, 0),
            1.0
        )

        zcr_score = min(
            float(np.mean(zcr)) / 0.20,
            1.0
        ) 

        centroid_score = min(
            float(np.mean(centroid)) / 7000,
            1.0
        )

        jitter_score = min(
            jitter_percent / 2.0,
            1.0
        )

        shimmer_score = min(
            shimmer_percent / 8.0,
            1.0
        )

        stress_score = (
            0.20 * pitch_score +
            0.15 * hnr_score +
            0.15 * zcr_score +
            0.15 * centroid_score +
            0.15 * jitter_score +
            0.20 * shimmer_score
        )

        stress_score = round(
            stress_score * 100,
            1
        )
        
        # ==========================
        # STRESS LEVEL
        # ==========================

        if stress_score < 35:
            stress_level = "Low Stress"

        elif stress_score < 65:
            stress_level = "Moderate Stress"

        else:
            stress_level = "High Stress"

        # ==========================
        # STRESS REGIONS
        # ==========================

        stress_regions = []

        frame_times = pitch_times

        for i in range(len(frame_times)):

            local_score = 0

            if i < len(f0_values):
                local_score += min(f0_values[i] / 250, 1.0)

            if i < len(zcr):
                local_score += min(zcr[i] / 0.2, 1.0)

            if i < len(centroid):
                local_score += min(centroid[i] / 7000, 1.0)

            local_score /= 3

            if local_score > 0.7:

                stress_regions.append({
                    "start": float(frame_times[i]),
                    "end": float(frame_times[i] + 0.05),
                    "intensity": float(local_score)
                })

        # ==========================
        # SUMMARY
        # ==========================

        summary = {
            "sample_rate": sr,
            "duration": round(duration, 2),
            "zcr_mean": float(np.mean(zcr)),
            "spectral_centroid_mean": float(np.mean(centroid)),
            "pitch_mean": pitch_mean,
            "pitch_min": pitch_min,
            "pitch_max": pitch_max,
            "pitch_variability": pitch_std,
            "mean_f1": mean_f1,
            "mean_f2": mean_f2,
            "mean_f3": mean_f3,
            "hnr_mean": mean_hnr,
            "jitter_percent": jitter_percent,
            "shimmer_percent": shimmer_percent,
            "stress_score": stress_score,
            "stress_level": stress_level,
        }

        return {

            "summary": summary,

            "waveform": {
                "time": waveform_time,
                "amplitude": waveform_amp
            },

            "zcr": {
                "timestamps": zcr_times.tolist(),
                "values": zcr.tolist(),
                "mean": float(np.mean(zcr))
            },

            "spectral_centroid": {
                "timestamps": centroid_times.tolist(),
                "values": centroid.tolist(),
                "mean": float(np.mean(centroid))
            },

            "pitch": {
                "timestamps": pitch_times.tolist(),
                "values": f0_values.tolist(),
                "mean": pitch_mean,
                "min": pitch_min,
                "max": pitch_max,
                "variability": pitch_std
            },

            "formants": {
                "timestamps": formant_times.tolist(),
                "f1": f1,
                "f2": f2,
                "f3": f3,
                "mean_f1": mean_f1,
                "mean_f2": mean_f2,
                "mean_f3": mean_f3
            },

            "hnr": {
                "timestamps": formant_times.tolist(),
                "values": hnr_values,
                "mean": mean_hnr
            },

            "jitter": {
                "local_percent": jitter_percent
            },

            "shimmer": {
                "local_percent": shimmer_percent
            },

            "stress_analysis": {
                "score": stress_score,
                "level": stress_level,

                "regions": stress_regions,

                "feature_contributions": {
                    "pitch_variability": pitch_score,
                    "hnr": hnr_score,
                    "zcr": zcr_score,
                    "spectral_centroid": centroid_score,
                    "jitter": jitter_score,
                    "shimmer": shimmer_score
                }
            }
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)