import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from scipy.io import wavfile
import os

def call_amongus(contrast=1):
    fs, audio = wavfile.read("amongus.wav")

    frequencies, times, Sxx = signal.spectrogram(
        audio,
        fs,
        nperseg=1024,
        noverlap=512
    )

    Sxx_dB = contrast * 10 * np.log10(Sxx + 1e-12)

    #plt.figure(figsize=(12, 6))
    #plt.pcolormesh(times, frequencies, Sxx_dB, shading="gouraud", cmap="magma")

    #plt.colorbar(label="Power/Frequency (dB/Hz)")
    #plt.xlabel("Time (s)")
    #plt.ylabel("Frequency (Hz)")
    #plt.title("Spectrogram of amongus.wav")
    #plt.tight_layout()
    #plt.show()
    return Sxx_dB