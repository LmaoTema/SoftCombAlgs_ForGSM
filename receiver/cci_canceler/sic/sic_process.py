from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple
import numpy as np
from receiver.cci_canceler.sic.sic_estimator import BlindChannelEstimator
from receiver.cci_canceler.sic.sic_estimator import ls_channel

@dataclass
class SICResult:
    residual: np.ndarray
    estimated_channel: Any
    interferer_bits: np.ndarray
    remodulated_signal: np.ndarray
    reconstructed_interference: np.ndarray
    fitted_gain: complex



class GMSKRemodulatorAdapter:
    ACTIVE_BITS = 148
    GUARD_BITS = 8
    BURST_BITS = ACTIVE_BITS + GUARD_BITS

    def __init__(self, modulation_or_gmsk):
        self.gmsk = getattr(modulation_or_gmsk, "modulator", modulation_or_gmsk)

    def __call__(self, detected_bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(detected_bits).reshape(-1)

        bits = bits.astype(np.int8, copy=False)
        sps = int(self.gmsk.sps)
        guard = np.zeros(self.GUARD_BITS * sps, dtype=np.complex128)

        bursts = []
        for start in range(0, bits.size, self.ACTIVE_BITS):
            burst_bits = bits[start:start + self.ACTIVE_BITS]

            alpha = self.gmsk.differential_encoding(burst_bits)
            phase = self.gmsk.calc_phase(alpha, self.gmsk.q_gmsk)
            waveform = np.exp(1j * phase)

            expected_active_len = self.ACTIVE_BITS * sps
            if waveform.size != expected_active_len:
                raise ValueError(
                    "Existing GMSK modulator returned an unexpected burst "
                    f"length: {waveform.size}, expected {expected_active_len}. "
                    "Check q_gmsk generation and phase trimming."
                )

            bursts.append(waveform.astype(np.complex128, copy=False))
            bursts.append(guard.copy())

        return np.concatenate(bursts)


class GMSKDetectorAdapter:

    def __init__(self, detector, ebn0_db):
        self.detector = detector
        self.ebn0_db = float(ebn0_db)

    def __call__(self, rx_signal, channel_estimate):

        h = channel_estimate

        return  self.detector.detector.process_detect(np.asarray(rx_signal), h, self.ebn0_db)


class SICProcessor:
    def __init__(
        self,
        detector: Callable[[np.ndarray, Any], Tuple[np.ndarray, Optional[np.ndarray]]],
        remodulator: Callable[[np.ndarray], np.ndarray],
        fit_complex_gain: bool = True,
        
    ):
        self.channel_estimator = BlindChannelEstimator()
        self.detector = detector
        self.remodulator = remodulator
        self.fit_complex_gain = bool(fit_complex_gain)
        

    @staticmethod
    def _fit_gain(reference: np.ndarray, estimate: np.ndarray) -> complex:
        
        denominator = np.vdot(estimate, estimate)
        return np.vdot(estimate, reference) / denominator
    
    def refine_channel_ls(self, rx_signal, remodulated,
        initial_channel, samples_per_burst):
        num_bursts = initial_channel.shape[0]
        num_taps = initial_channel.shape[1]

        lags = np.arange(num_taps)
        refined_channels = []

        for b in range(num_bursts):
            start = b * samples_per_burst
            end = start + samples_per_burst

            y_b = rx_signal[start:end]
            v_b = remodulated[start:end]
            offset = 0

            g_ls = ls_channel(y=y_b, v_ext=v_b, offset=offset, lags=lags)

            refined_channels.append(g_ls)

        return np.asarray(refined_channels)

    def process(self, rx_signal: np.ndarray) -> SICResult:

        rx_signal = np.asarray(rx_signal, dtype=np.complex128).reshape(-1)

        # 1 Оценка канала отдельно для каждого burst
        channel_estimate = np.asarray(self.channel_estimator(rx_signal), dtype=np.complex128)

        num_bursts = channel_estimate.shape[0]
        samples_per_burst = rx_signal.size // num_bursts

        # 2 Обнаружение интерферента
        detected = self.detector(rx_signal, channel_estimate)

        interferer_bits = np.asarray(detected[0]).reshape(-1)

        # 3 Повторная модуляция обнаруженных бит
        remodulated = np.asarray(self.remodulator(interferer_bits),dtype=np.complex128).reshape(-1)
        
        refined_channel = self.refine_channel_ls(rx_signal=rx_signal, remodulated=remodulated,
            initial_channel=channel_estimate, samples_per_burst=samples_per_burst)
        
        # 4 Реконструкция интерферента отдельно для каждого burst
        reconstructed = np.zeros_like(rx_signal, dtype=np.complex128)

        for b in range(num_bursts):

            start = b * samples_per_burst
            end = start + samples_per_burst

            remodulated_burst = remodulated[start:end]
            channel_burst = refined_channel[b]

            reconstructed_burst = np.convolve(remodulated_burst, channel_burst)

            reconstructed[start:end] = reconstructed_burst[:samples_per_burst]

        # 5 Компенсация комплексного коэффициента усиления 
        gain = 1.0 + 0.0j

        if self.fit_complex_gain:
            gain = self._fit_gain(rx_signal, reconstructed)
            reconstructed *= gain

        # 6 Вычитание ремодуляция интерферирующего
        residual = rx_signal - reconstructed

        return SICResult(
            residual=residual,
            estimated_channel=channel_estimate,
            interferer_bits=interferer_bits,
            remodulated_signal=remodulated,
            reconstructed_interference=reconstructed,
            fitted_gain=gain,
        )
