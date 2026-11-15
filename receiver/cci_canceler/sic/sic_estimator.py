import numpy as np


import numpy as np


class BlindChannelEstimator:

    def __init__(self):
        self.sps = 4

        # Пять символов длительности, каждый по sps отсчётов
        self.channel_len_symbols = 5
        self.L = self.channel_len_symbols * self.sps

        self.last_diagnostics = []

    def __call__(self, rx_signal):
        rx_signal = np.asarray(rx_signal, dtype=complex).ravel()

        samples_per_burst = 156 * self.sps
        num_bursts = len(rx_signal) // samples_per_burst


        self.last_diagnostics = []
        h_list = []

        for b in range(num_bursts):
            start = b * samples_per_burst
            end = start + samples_per_burst

            rx_burst = rx_signal[start:end]
            rx_derot = derotate_os(rx_burst, self.sps)
            
            # Слепая оценка на исходной частоте дискретизации
            h_est, singular_values = blind_channel_svd(rx_derot, L=self.L, scale_to_power=True)

            h_list.append(h_est)

            self.last_diagnostics.append({
                "singular_values": singular_values,
                "gap_ratio": gap_ratio(singular_values)
            })

        return np.asarray(h_list)


def derotate_os(y, sps):
    n = np.arange(len(y))
    return y * np.exp(-1j * np.pi * n / (2 * sps))

def rotate_os(y, sps):
    n = np.arange(len(y))
    return y * np.exp(+1j * np.pi * n / (2 * sps))

def cross_relation_matrix(y, L):
    y1, y2 = y.real, y.imag
    N = len(y)

    if N - L + 1 < 2 * L:
        raise ValueError("Слишком мало отсчётов для такой длины L")

    idx = np.arange(L - 1, N)[:, None] - np.arange(L)[None, :]
    return np.hstack([-y2[idx], y1[idx]])


def blind_channel_svd(y, L, scale_to_power=True):
    Y = cross_relation_matrix(y, L)

    _, s, Vt = np.linalg.svd(Y, full_matrices=False)

    theta = Vt[-1]
    g = theta[:L] + 1j * theta[L:]

    if scale_to_power:
        p_g = np.sum(np.abs(g) ** 2)
        g = g * np.sqrt(np.mean(np.abs(y) ** 2) / p_g)

    return g, s


def gap_ratio(s):
    return s[-1] / s[-2]


def lag_matrix(v_ext, offset, N, lags):

    k = np.arange(N)[:, None]
    m = k - np.asarray(lags)[None, :] + offset

    ok = (m >= 0) & (m < len(v_ext))
    V = np.zeros(m.shape, dtype=np.result_type(v_ext.dtype, np.float64))
    V[ok] = v_ext[m[ok]]

    return V


def ls_channel(y, v_ext, offset, lags):
    V = lag_matrix(v_ext, offset, len(y), lags)
    g, *_ = np.linalg.lstsq(V, y, rcond=None)

    return g