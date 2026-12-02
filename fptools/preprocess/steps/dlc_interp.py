from matplotlib.axes import Axes
from fptools.io.session import Session
from ..common import ProcessorThatPlots, DLCList


class DLCInterpolation(ProcessorThatPlots):
    """A `Processor` that interpolates missing frames in dlc data."""

    def __init__(self, dlcs: DLCList, maxframes: int = 2):
        """Initialize this Processor.
        
        Interpolation performs a linear interpolation for all keypoints on presumed dropped frames inferred from interframe latencies, for frame drop events up to a maximum `maxframes` number of consecutive dropped frames. Any frame drop events that exceed this maximum will be left untouched.

        Args:
            dlcs: list of DLC data names to be processed
            maxframes: maximum number of consecutive frames allowed to be interpolated
        """
        self.dlcs = dlcs
        self.maxframes = maxframes
        pass

    def __call__(self, session: Session) -> Session:
        """Effect this processing step.

        Args:
            session: the session to operate upon

        Returns:
            Session with the processing step applied
        """

        for dlc in self.dlcs:
            df = session.dlc_dataframe[dlc]

        pass

    def plot(self, session: Session, ax: Axes):
        pass







for signame in self.signals:
    sig = session.signals[signame]

    sig.signal, sig.time = downsample(sig.signal, sig.time, window=self.window, factor=self.factor)
    sig.fs = t2fs(sig.time)
return session