from utils.datasets import OpenFWIDataset


class AFNOOpenFWIDataset(OpenFWIDataset):
    def __init__(self, config, samples=None, normalization=None):
        super().__init__(config, True, samples, normalization)


DataLoader_openfwi_all = AFNOOpenFWIDataset
