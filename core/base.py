from channel.types import ChannelOutput
import numpy as np

class BasePipeline:

    def __init__(
        self,
        encoder,
        interleaver,
        modulator,
        channel1,
        channel2,
        estimator,
        matched_filter,
        equalizer,
        detector,
        deinterleaver,
        decoder,
        soft_llr_generator,
        combiner,
        cci_canceler = None
    ):
        self.encoder = encoder
        self.interleaver = interleaver
        self.modulator = modulator

        self.channel1 = channel1
        self.channel2 = channel2    
        self.estimator = estimator
        self.matched_filter = matched_filter
        self.equalizer = equalizer

        self.detector = detector
        self.deinterleaver = deinterleaver
        self.decoder = decoder

        self.soft_llr_generator = soft_llr_generator
        self.combiner = combiner
        self.cci_canceler = cci_canceler
        
        self.diagnostics_enabled = False
        self.last_diagnostics = {}

    def process(self, bits):

        return self.process_frame(bits)

    def process_frame(self, bits):

        raise NotImplementedError

    def prepare_point(self, x_value, ber_ruler=None):

        self.x_value = x_value


    def enable_diagnostics(self, enabled=True):
        self.diagnostics_enabled = enabled

        if not enabled:
            self.last_diagnostics = {}


    def save_diagnostics(self, **signals):

        if not self.diagnostics_enabled:
            return

        self.last_diagnostics = {
            name: (
                value.copy()
                if isinstance(value, np.ndarray)
                else value
            )
            for name, value in signals.items()
        }


    def get_last_diagnostics(self):
        return self.last_diagnostics
    def _unwrap_channel_output(self, rx_signal):

        if isinstance(rx_signal, ChannelOutput):

            return (
                rx_signal.signal,
                rx_signal.channel_state,
                rx_signal
            )

        return rx_signal, None, None