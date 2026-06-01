import numpy as np


FS = 1_000_000            # Sampling rate = 1 MHz
C = 3e8                   # Speed of light



def load_dataset(path):
    data = np.load(path)

    print("\n================================================")
    print(f"Loaded: {path}")
    print("Shape:", data.shape)
    print("Datatype:", data.dtype)
    print("================================================")

    return data




def compute_power(data):

    # Average power across 4 channels
    power = np.mean(np.abs(data) ** 2, axis=0)

    return power



def moving_average(x, win_size=32):

    kernel = np.ones(win_size) / win_size

    return np.convolve(x, kernel, mode='same')




def detect_pulses(data):

    power = compute_power(data)

    smooth_power = moving_average(power, 32)

    threshold = smooth_power.mean() + 3 * smooth_power.std()

    pulse_mask = smooth_power > threshold

    pulse_starts = []
    pulse_ends = []

    inside = False

    for i in range(len(pulse_mask)):

        if pulse_mask[i] and not inside:
            start = i
            inside = True

        elif not pulse_mask[i] and inside:
            end = i
            inside = False

            # Reject extremely short detections
            if end - start > 20:
                pulse_starts.append(start)
                pulse_ends.append(end)

    return np.array(pulse_starts), np.array(pulse_ends), threshold



def extract_pulse(data, start, end):

    return data[:, start:end]



def estimate_frequency(pulse, fs=FS):

    # Use channel-0 for frequency estimation
    sig = pulse[0]

    N = len(sig)

    # FFT
    spectrum = np.fft.fft(sig)

    freqs = np.fft.fftfreq(N, d=1/fs)

    mag = np.abs(spectrum)

    peak_index = np.argmax(mag)

    carrier_freq = freqs[peak_index]

    return np.abs(carrier_freq)



def phase_difference(x1, x2):

    cross = np.vdot(x1, x2)

    return np.angle(cross)


# ============================================================
# DIRECTION OF ARRIVAL ESTIMATION
# ============================================================

def estimate_doa(pulse, carrier_freq):

    wavelength = C / carrier_freq

    d = wavelength / 2

    # Adjacent antenna phase difference
    phase12 = phase_difference(pulse[0], pulse[1])

    # ULA formula
    sin_theta = (phase12 * wavelength) / (2 * np.pi * d)

    # Clamp numerical overflow
    sin_theta = np.clip(sin_theta, -1, 1)

    theta = np.arcsin(sin_theta)

    theta_deg = np.degrees(theta)

    return theta_deg


# ============================================================
# PRI ESTIMATION
# ============================================================

def estimate_pri(pulse_starts):

    if len(pulse_starts) < 2:
        return []

    intervals = np.diff(pulse_starts)

    pri_ms = (intervals / FS) * 1000

    return pri_ms


def group_emitters(freqs, dois, pri_values):

    emitters = []

    freq_tol = 5000
    doa_tol = 5
    pri_tol = 0.5

    for i in range(len(freqs)):

        assigned = False

        for emitter in emitters:

            if (
                abs(freqs[i] - emitter['fc']) < freq_tol
                and abs(dois[i] - emitter['doa']) < doa_tol
            ):
                emitter['pulses'].append(i)
                assigned = True
                break

        if not assigned:
            emitters.append({
                'fc': freqs[i],
                'doa': dois[i],
                'pulses': [i]
            })

    return emitters



def process_dataset(path):

    data = load_dataset(path)

    pulse_starts, pulse_ends, threshold = detect_pulses(data)

    print(f"\nDetected Pulses: {len(pulse_starts)}")

    freqs = []
    doas = []



    for i in range(len(pulse_starts)):

        pulse = extract_pulse(
            data,
            pulse_starts[i],
            pulse_ends[i]
        )

        fc = estimate_frequency(pulse)

        doa = estimate_doa(pulse, fc)

        freqs.append(fc)
        doas.append(doa)

    freqs = np.array(freqs)
    doas = np.array(doas)

    # PRI
    pri_values = estimate_pri(pulse_starts)

    # Group Emitters
    emitters = group_emitters(freqs, doas, pri_values)



    print("\n================================================")
    print("FINAL EMITTER ESTIMATION")
    print("================================================")

    for idx, emitter in enumerate(emitters):

        pulse_ids = emitter['pulses']

        fc_avg = np.mean(freqs[pulse_ids])
        doa_avg = np.mean(doas[pulse_ids])

        print(f"\nEmitter #{idx+1}")
        print("----------------------------------------")
        print(f"Estimated Carrier Frequency : {fc_avg:.2f} Hz")
        print(f"Estimated DoA               : {doa_avg:.2f} degree")
        print(f"Pulse Count                 : {len(pulse_ids)}")

        if len(pri_values) > 0:
            print(f"Estimated PRI               : {np.mean(pri_values):.4f} ms")

    print("\n================================================")


if __name__ == "__main__":

    process_dataset(
        r"C:\Users\shubh\PycharmProjects\PythonProject\dataset_A_capture.npy"
    )

    process_dataset(
        r"C:\Users\shubh\PycharmProjects\PythonProject\dataset_B_capture.npy"
    )
