import sympy as sp
sp.init_printing()
import scipy.fft as fft
import scipy.signal as sig
import numpy as np
import scipy as sc
from scipy.io import wavfile
import matplotlib.pyplot as plt 
import scipy.fft as fft
from scipy.spatial import distance


def find_f0_hps(pos_freqs, pos_amplitudes, n_harm=4, fmin=25, fmax=4500): # This is a new addtion correcting a mistake from the assigment 2 approch, now correctly identifying f0
    log_spec = np.log(pos_amplitudes + 1e-12) # Convert spec to log, to ensure easier computing
    log_spec = np.convolve(log_spec, np.ones(3) / 3, mode='same') # Moving avrage over 3 bins, smothing peaks to account for deviation from mathmatically "perfect" placement in a real audio sample
    L = len(log_spec) // n_harm #Finds the number of freqs we can test where the 4th harmonic is still in range
    hps = log_spec[:L].copy()
    for h in range(2, n_harm + 1): # Loop adding harmonics to thier base freq.
        hps += log_spec[::h][:L] # cutting away by [:L] to ensure we can add the 2 matrix

    freqs = pos_freqs[:L]
    hps[(freqs < fmin) | (freqs > fmax)] = -np.inf # remove anything that is out of range from consideration
    return freqs[np.argmax(hps)]

def tuner(wave,srate):
    if wave.ndim > 1: # Converts to mono by removing a channel, if applicable 
        wave = wave[:, 0]
    time_axis = np.arange(len(wave)) / srate
    wave = wave - np.mean(wave) # Remove dc offset

    mag_wave = np.abs(fft.fft(wave)) # Get magnitude of each freq

    freq_axis = fft.fftfreq(len(wave), d=1 / srate) # Special fft that orders the results acroding to thier physical freq.
    half_len = len(wave) // 2 

    pos_freqs = freq_axis[:half_len] # cut away the mirroed parts
    pos_amplitudes = mag_wave[:half_len] # ditto
    dominant_freq = find_f0_hps(pos_freqs, pos_amplitudes)
    unfilt_env = np.abs(sig.hilbert(wave))

    window_length = int(0.005 * srate) # window for the moving avrage filter, looking at a window of 5 miliseconds
    env = np.convolve(unfilt_env, np.ones(window_length)/window_length, mode='same') # These two lines apply a moving avrage filter to the evolope, to ensure a single random nosiy elements and overtones dosnt get picked as the loudest freq

    max_env = np.max(env)
    peak_idx = np.argmax(env)
    peak_time = time_axis[peak_idx]

    start_lim = 0.20 * np.max(env) # This limit is arbitrary and is there to ensure we only count the time of the note and not before the note is played
    start_idx = np.where(env > start_lim)[0][0] # Finds the index of the first place the value of the envolope is grater than the limit
    attack = (peak_idx - start_idx) / srate # This is done to find the duration in seconds rather than in samples.

    sliced_env = env[peak_idx:] # starting at the peak to ensure its only the note we are looking at.
    decay_lim = 0.70 * np.max(env) # same here arbitrary, or well guesstimated
    decay_idx = np.where(sliced_env < decay_lim)[0][0] # Finds the index of the first place its smaller
    decay = decay_idx / srate

    noise_floor = 0.05 * np.max(env)
    sustain_start = 0.70 * np.max(env)

    end_idx = np.where(env > noise_floor)[0][-1] # takes the last place the envolope is over the noisefloor
    rel_idx = np.where(env > sustain_start)[0][-1] # takes the last place it is over the start for the sustain. This way we look at the period after the decay but before it fades into nothing
    release = (end_idx - rel_idx) / srate

    decay_end_idx = peak_idx + decay_idx
    sustain = (rel_idx - decay_end_idx) / srate
    num_harmonics = 4 # Looking at the first 4 harmonics as this should be suffecient
    harmonic_amps = [] 
    inharmonicity_devi = [] 

    for i in range(1, num_harmonics + 1):
        target_freq = dominant_freq * i
        close_idx = np.argmin(np.abs(pos_freqs - target_freq)) # This way we find the index clossest to the harmonic we are cheking for

        window = 5 # We cant expect our recordings to behave quite as nicely as the maths would imply, we therefore check in a little area around the overtone we are looking at, to ensure we dont miss it in case it is a little off
        win_amps = pos_amplitudes[close_idx - window : close_idx + window + 1]
        win_freqs = pos_freqs[close_idx - window : close_idx + window + 1]

        local_peak_idx = np.argmax(win_amps)
        local_peak_amp = win_amps[local_peak_idx]
        local_peak_freq = win_freqs[local_peak_idx]
        harmonic_amps.append(local_peak_amp)

        if i > 1: # only doing it from the first harmonic onwards as the f0 will always have a deviation of 0 as the sound file dictates where that is
            inharmonicity_devi.append(abs(local_peak_freq - target_freq)) # checks the disance from the harmonic to the mathmatically perfect harmoinc

    norm_harmonics = np.array(harmonic_amps) / harmonic_amps[0] # normalize to ensure that the volume the intrument is playing dosnt influence its detection
    avg_inharmonicity = np.mean(inharmonicity_devi)
    spectral_centroid = np.sum(pos_freqs * pos_amplitudes) / np.sum(pos_amplitudes) # This finds the "center of mass" for the magnitude of the frequancies so to speak

    gamma = np.array([
        dominant_freq/spectral_centroid,             
        avg_inharmonicity,    
        attack,       
        decay,        
        norm_harmonics[1], # second, thrid, and so on harmonic 
        norm_harmonics[2],
        norm_harmonics[3],
    # norm_harmonics[4],
    # norm_harmonics[5],
    ])
    gamma_database = { # each instrument now has a list of gamma arrays from several known samples
    "Trumpet": [
        np.array([2.72804495e-01, 1.11111111e-01, 5.86961451e-01, 1.24716553e-03, 1.71784183e+00, 1.65993546e+00, 1.09143291e+00]),
        # np.array([...]),   <- paste more trumpet gammas here
    ],
    "Flute": [
       np.array([0.2082735 , 0.0822281 , 3.03011338, 0.48027211, 0.45009218, 0.09557291, 0.33849728]),
    ],
    "Piano": [
       np.array([0.27548718, 0.11116884, 0.00870748, 0.01405896, 0.30480333, 1.14057328, 0.02879806]),
       np.array([0.26791774, 0.0849568 , 0.02185941, 0.0092517 , 0.67740216, 0.11087436, 0.02171596]),
       np.array([0.10591637, 0.03095226, 0.01489796, 0.0046712 , 0.49320687, 0.25497853, 0.40359505]),
    ],
    "Guitar": [
       np.array([0.08632826, 0.11630316, 0.012375  , 0.00604167, 0.34154748, 0.29544701, 0.19996497]),
       np.array([0.08129179, 0.09534706, 0.03629167, 0.00413542, 0.48919224, 0.06041823, 0.05819219]),
       np.array([0.18835229, 0.13106142, 0.02792708, 0.02084375, 0.15586296, 0.01364445, 0.13254976]), 
    ],
    }

   # scales = np.array([2000, 10000, 10, 2, 2, 1, 1, 1]) # This is an array of expected max values for each thing we are comparing, used for nomilization so that a diviation of say 30 hz dosnt count more than a diffrence in attack of say 20 seconds. The values are chosen based on intuition from looking at gamma arrays
   
    def log_step(v): # Takes the log of the attributes where we care about the ratio more than the abosloute value diffrence, when comparing samples to reffrences
        v = np.array(v, dtype=float)
        v[2:] = np.log10(v[2:] + 1e-6) 
        return v


    all_refs = np.array([log_step(r) for refs in gamma_database.values() for r in refs])
    feat_mean = all_refs.mean(axis=0)
    feat_std = all_refs.std(axis=0)
    min_std = np.array([0.05, 0.5, 0.3, 0.3, 0.3, 0.3, 0.3]) # introduced a min spread we consider, values are based mostly on intution
    feat_std = np.maximum(feat_std, min_std) # stops a feature getting a huge weight just because the references happens to agree on it
    def prep(v):
        return (log_step(v) - feat_mean) / feat_std

    norm_unknown = prep(gamma)

    distances = {}
    for intrument, ref_list in gamma_database.items():
        inst_dists = []
        for ref_vector in ref_list: # check every reference of this instrument
            norm_ref = prep(ref_vector)
            inst_dists.append(distance.euclidean(norm_unknown, norm_ref))
        distances[intrument] = min(inst_dists) # keep the distance to the closest reference

    best_match = min(distances, key=distances.get) # picks the best out of the bunch
    return distances,best_match

# srate, wave = wavfile.read('unknown_instrument.wav')
# print(tuner(wave,srate))
