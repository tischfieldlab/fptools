from typing import Union

import numpy as np

class Analysis(object):
    """Represents data for a single line of analysis.
    
    Attributes:
        name: Name for this Analysis
        values: Array of data values
        units: unit of measurement for data values
    """

    def __init__(
            self, name: str, values: np.ndarray, units: str = "AU"
    ) -> None:
        """Initialize this Analysis Object.
        
        Args:
            name: Name of this Analysis
            values: 1d numpy array of data values
            units: unit of measurement for data values
        """
        self.name: str = name
        self.values: np.ndarray = values
        self.units: str = units

        #check for 1dness of values
        if self.values.ndim != 1:
            raise ValueError(f"values array must be 1-dimensional, but has {self.values.ndim} dimensions.")
        
    @property
    def nobs(self) -> int:
        """Get this number of observations for this Analysis"""
        return self.values.shape[0] if len(self.values.shape) > 1 else 1
    
    #TODO: to dataframe function
    def to_dataframe(self):
        return 
    
    # describe function
    def describe(self, as_str: bool = False, prefix: str = "") -> Union[str, None]:
        """Describe this Analysis
        """

        buffer = f"{prefix}{self.name}: \n"
        buffer += f"{prefix}    n_observations = {self.nobs}\n"
        buffer += f"{prefix}    units = {self.units}\n"

        if as_str:
            return buffer
        else:
            print(buffer)
            return None