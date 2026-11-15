from core.block import Block
from receiver.cci_canceler.sic.sic_process import (SICProcessor, GMSKRemodulatorAdapter, GMSKDetectorAdapter)


class CCIManager(Block):

    def __init__(
        self,
        algorithm="none",
        modulation=None,
        detector=None,
        ebn0_db=0.0,
        is_working=True,
    ):
        super().__init__(is_working)

        if algorithm.lower() == "sic":

            remodulator = GMSKRemodulatorAdapter(modulation)

            sic_detector = GMSKDetectorAdapter(
                detector=detector, ebn0_db=ebn0_db)

            self.cci_algorithm = SICProcessor(detector=sic_detector,remodulator=remodulator)

        elif algorithm.lower() == "none":
            self.cci_algorithm = None

        else:
            raise ValueError(f"Unknown CCI algorithm: {algorithm}")

    def _process(self, rx_signal):

        if self.cci_algorithm is None:
            return rx_signal

        result = self.cci_algorithm.process(rx_signal)

        return result.residual