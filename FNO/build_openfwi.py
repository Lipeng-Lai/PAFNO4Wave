from utils.datasets import OpenFWIDataset


class OpenFWIWavefieldDataset(OpenFWIDataset):
    def __init__(self, config, samples=None, normalization=None):
        super().__init__(config, False, samples, normalization)


DataLoader_openfwi_all = OpenFWIWavefieldDataset
