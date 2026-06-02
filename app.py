from flask import Flask, render_template, request, jsonify

import numpy as np
import matplotlib.pyplot as plt

import base64
import io
import wave

import librosa
import soundfile as sf

from scipy.signal import spectrogram

from model import (
    solve_meend,
    SWARAS,
    RAGA_LIBRARY
)

app = Flask(__name__)

# =========================================================
# Utility
# =========================================================

def plot_to_base64(fig):

    buf = io.BytesIO()

    fig.savefig(
        buf,
        format='png',
        bbox_inches='tight',
        facecolor='#111111'
    )

    buf.seek(0)

    return base64.b64encode(
        buf.getvalue()
    ).decode()

# =========================================================
# Timbre Profiles
# =========================================================

TIMBRE_LIBRARY = {

    "Yaman": {"warmth": 1.1},
    "Bhairav": {"warmth": 1.4},
    "Darbari": {"warmth": 1.8},
    "Bageshree": {"warmth": 1.3},
    "Malkauns": {"warmth": 2.0},
    "Todi": {"warmth": 1.5},
    "Desh": {"warmth": 1.1},
    "Kafi": {"warmth": 1.4}
}

# =========================================================
# Dynamic Swara Attraction
# =========================================================

def swara_snap_curve(
    pitch,
    allowed,
    base_strength=0.12,
    edge_strength=0.38
):

    snapped = np.copy(pitch)

    N = len(pitch)

    for i in range(N):

        p = pitch[i]

        # stronger attraction near edges
        edge_factor = (
            np.exp(-i/(0.12*N))
            +
            np.exp(-(N-i)/(0.15*N))
        )

        strength = (
            base_strength
            +
            edge_strength * edge_factor
        )

        strength = min(strength, 0.42)

        distances = np.abs(
            allowed - p
        )

        nearest = allowed[
            np.argmin(distances)
        ]

        snapped[i] = (
            (1-strength)*p
            +
            strength*nearest
        )

    return snapped

# =========================================================
# Lowpass Filter
# =========================================================

def lowpass(signal, alpha=0.987):

    out = np.zeros_like(signal)

    out[0] = signal[0]

    for i in range(1, len(signal)):

        out[i] = (
            alpha * out[i-1]
            +
            (1-alpha) * signal[i]
        )

    return out

# =========================================================
# Simple Reverb
# =========================================================

def simple_reverb(
    signal,
    delay=3200,
    decay=0.22
):

    out = np.copy(signal)

    N = len(signal)

    for i in range(delay, N):

        # ============================================
        # gradually reduce reverb toward end
        # ============================================

        time_factor = (
            1.0 -
            (i / N)
        )

        adaptive_decay = (
            decay *
            (0.35 + 0.65*time_factor)
        )

        out[i] += (
            adaptive_decay *
            out[i-delay]
        )

    return out

# =========================================================
# SAMPLE-BASED CONTINUOUS MEEND RENDERER
# =========================================================

def sample_based_meend(
    p_audio,
    fs,
    sample_path="clean-flute-c3.wav"
):

    y, sr = librosa.load(
        sample_path,
        sr=fs,
        mono=True
    )

    # normalize
    y = y / np.max(np.abs(y))

    output = np.zeros(len(p_audio))

    ptr = 0.0

    for i in range(len(p_audio)):

        cents = p_audio[i]

        ratio = 2 ** (cents / 1200)

        idx0 = int(ptr) % len(y)
        idx1 = (idx0 + 1) % len(y)

        frac = ptr - int(ptr)

        sample = (
            (1-frac)*y[idx0]
            +
            frac*y[idx1]
        )

        output[i] = sample

        # correct pitch traversal
        ptr += ratio

    # =====================================================
    # smoothing
    # =====================================================

    smooth = np.copy(output)

    for i in range(2, len(output)-2):

        smooth[i] = (
            0.08 * output[i-2] +
            0.22 * output[i-1] +
            0.40 * output[i] +
            0.22 * output[i+1] +
            0.08 * output[i+2]
        )

    output = smooth

    # =====================================================
    # reduce excessive airiness
    # =====================================================

    output = lowpass(
        output,
        alpha=0.987
    )

    output /= np.max(np.abs(output))

    return output

# =========================================================
# Routes
# =========================================================

@app.route('/')
def index():

    return render_template(
        "index.html",
        swaras=SWARAS,
        ragas=RAGA_LIBRARY
    )

# =========================================================
# Compute
# =========================================================

@app.route('/compute', methods=['POST'])
def compute():

    data = request.json

    s0 = SWARAS[data['start']]
    sf = SWARAS[data['end']]

    T = float(data['T'])
    gamma = float(data['gamma'])

    raga_name = data['raga']

    permitted = np.array([
        SWARAS[s]
        for s in RAGA_LIBRARY[raga_name]
    ])

    # =====================================================
    # Solve trajectory
    # =====================================================

    sol = solve_meend(
        permitted,
        s0,
        sf,
        T,
        gamma
    )

    t = np.linspace(
        0,
        T,
        400
    )

    p = sol.sol(t)[0]
    v = sol.sol(t)[1]

    # =====================================================
    # Plot 1 : Pitch Trajectory
    # =====================================================

    fig1, ax1 = plt.subplots(
        figsize=(6,4),
        facecolor="#111111"
    )

    ax1.set_facecolor("#111111")

    ax1.plot(
        t,
        p,
        linewidth=2.5,
        color="#c5a880"
    )

    ax1.grid(alpha=0.15)

    ax1.set_title(
        "Pitch Trajectory",
        color="white"
    )

    ax1.tick_params(colors='white')

    # =====================================================
    # Plot 2 : Phase Portrait
    # =====================================================

    fig2, ax2 = plt.subplots(
        figsize=(6,4),
        facecolor="#111111"
    )

    ax2.set_facecolor("#111111")

    ax2.plot(
        p,
        v,
        linewidth=2,
        color="#8884d8"
    )

    ax2.grid(alpha=0.15)

    ax2.set_title(
        "Phase Portrait",
        color="white"
    )

    ax2.tick_params(colors='white')

    # =====================================================
    # AUDIO
    # =====================================================

    fs = 44100

    t_audio = np.linspace(
        0,
        T,
        int(fs*T)
    )

    # =====================================================
    # Base trajectory
    # =====================================================

    p_core = sol.sol(t_audio)[0]

    # =====================================================
    # Strong sustained nyas
    # =====================================================

    start_hold = int(
        1.15 * len(p_core)
    )

    end_hold = int(
        1.45 * len(p_core)
    )

    start_section = np.full(
        start_hold,
        p_core[0]
    )

    middle_section = p_core

    end_section = np.full(
        end_hold,
        p_core[-1]
    )

    p_audio = np.concatenate([
        start_section,
        middle_section,
        end_section
    ])

    # =====================================================
    # Dynamic swara attraction
    # =====================================================

    p_audio = swara_snap_curve(
        p_audio,
        permitted,
        base_strength=0.12,
        edge_strength=0.38
    )

    # =====================================================
    # Smooth pitch contour
    # =====================================================

    smooth_pitch = np.copy(p_audio)

    for i in range(2, len(p_audio)-2):

        smooth_pitch[i] = (
            0.05 * p_audio[i-2] +
            0.2  * p_audio[i-1] +
            0.5  * p_audio[i] +
            0.2  * p_audio[i+1] +
            0.05 * p_audio[i+2]
        )

    p_audio = smooth_pitch

    # =====================================================
    # SAMPLE-BASED RENDERING
    # =====================================================

    signal = sample_based_meend(
        p_audio,
        fs
    )

    # =====================================================
    # Resonant harmonic reinforcement
    # =====================================================

    t_sig = np.linspace(
        0,
        len(signal)/fs,
        len(signal)
    )

    body = (
        0.10 *
        np.sin(
            2*np.pi*130.81*t_sig
        )
    )

    air = (
        0.035 *
        np.sin(
            2*np.pi*261.62*t_sig
        )
    )

    signal += body
    signal += air

    # =====================================================
    # Timbre warmth
    # =====================================================

    warmth = TIMBRE_LIBRARY.get(
        raga_name,
        {"warmth": 1.3}
    )["warmth"]

    # =====================================================
    # Tanpura Drone
    # =====================================================

    SA_FREQ = 130.81

    tanpura = np.zeros(len(signal))

    sa = SA_FREQ

    pa = SA_FREQ * (
        2 ** (700/1200)
    )

    sa_upper = SA_FREQ * 2

    drone_freqs = [
        sa,
        sa,
        pa,
        sa_upper
    ]

    pluck_interval = int(
        fs * 0.42
    )

    for k, freq in enumerate(drone_freqs):

        start_idx = k * pluck_interval

        while start_idx < len(signal):

            duration = int(
                fs * 0.38
            )

            end_idx = min(
                len(signal),
                start_idx + duration
            )

            t_pluck = np.linspace(
                0,
                (end_idx-start_idx)/fs,
                end_idx-start_idx
            )

            pluck = (

                0.16 * np.sin(
                    2*np.pi*freq*t_pluck
                )

                +

                0.065 * np.sin(
                    2*np.pi*2*freq*t_pluck
                )

                +

                0.022 * np.sin(
                    2*np.pi*3*freq*t_pluck
                )

                +

                0.01 * np.sin(
                    2*np.pi*4*freq*t_pluck
                )
            )

            decay = np.exp(
                -3.5 * t_pluck
            )

            pluck *= decay

            tanpura[
                start_idx:end_idx
            ] += pluck

            start_idx += (
                4 * pluck_interval
            )

    # =====================================================
    # Mix melody + tanpura
    # =====================================================

    signal = (
        0.88 * signal +
        0.22 * tanpura
    )

    # =====================================================
    # Reverb
    # =====================================================

    signal = simple_reverb(
        signal,
        delay=3200,
        decay=0.22
    )

    # =====================================================
    # Final smoothing
    # =====================================================

    smoothed = np.copy(signal)

    for i in range(2, len(signal)-2):

        smoothed[i] = (
            0.05 * signal[i-2] +
            0.2  * signal[i-1] +
            0.5  * signal[i] +
            0.2  * signal[i+1] +
            0.05 * signal[i+2]
        )

    signal = smoothed

    # =====================================================
    # Final warmth saturation
    # =====================================================

    signal = np.tanh(
        1.35 * warmth * signal
    )

    # =====================================================
    # Normalize
    # =====================================================

    signal /= np.max(
        np.abs(signal)
    )

    # =====================================================
    # Pseudo Stereo
    # =====================================================

    left = signal

    right = np.roll(signal, 120)

    stereo = np.vstack([
        left,
        right
    ]).T

    stereo /= np.max(np.abs(stereo))

    # =====================================================
    # WAV Encode
    # =====================================================

    audio_buffer = io.BytesIO()

    audio_int16 = (
        stereo * 32767
    ).astype(np.int16)

    with wave.open(
        audio_buffer,
        'wb'
    ) as wf:

        wf.setnchannels(2)

        wf.setsampwidth(2)

        wf.setframerate(fs)

        wf.writeframes(
            audio_int16.tobytes()
        )

    # =====================================================
    # Spectrogram
    # =====================================================

    f, tt, Sxx = spectrogram(
        signal,
        fs
    )

    fig3, ax3 = plt.subplots(
        figsize=(6,4),
        facecolor="#111111"
    )

    ax3.set_facecolor("#111111")

    ax3.pcolormesh(
        tt,
        f,
        10*np.log10(Sxx + 1e-10),
        shading='gouraud',
        cmap='magma'
    )

    ax3.set_ylim(0, 3000)

    ax3.set_title(
        "Spectrogram",
        color="white"
    )

    ax3.tick_params(
        colors='white'
    )

    # =====================================================
    # Return
    # =====================================================

    return jsonify({

        "trajectory":
            plot_to_base64(fig1),

        "phase":
            plot_to_base64(fig2),

        "spectrogram":
            plot_to_base64(fig3),

        "audio":
            base64.b64encode(
                audio_buffer.getvalue()
            ).decode(),

        "t":
            t.tolist(),

        "p":
            p.tolist()
    })

# =========================================================
# Run
# =====================================================

if __name__ == "__main__":

    app.run(debug=True)