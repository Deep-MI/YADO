import os
from typing import Any, Hashable, Mapping, Optional, Sequence, Union, List, Dict, Tuple
import numpy as np
import torch
from monai import transforms
from monai.config import KeysCollection
from monai.data import CacheDataset, Dataset, PersistentDataset
from monai.transforms import MapTransform, Randomizable
from glob import glob

from lib.utils.etc import print0


def append_datadir(files, datadir="../data/RS/conformed"):
    """Append the datadir to the paths in the files dict."""

    def is_path(value):
        if not isinstance(value, str):
            return False
        return ".nii.gz" in value or ".nii" in value or ".mgz" in value

    for i, file in enumerate(files):
        for key, value in file.items():
            if isinstance(value, list):
                if is_path(value[0]):
                    files[i][key] = [
                        os.path.join(os.path.abspath(datadir), p) for p in value
                    ]
            else:
                if is_path(value):
                    files[i][key] = os.path.join(os.path.abspath(datadir), value)
    return files


class RandomChannelSelectiond(MapTransform, Randomizable):
    """Randomly select one channel from the given sequence of images."""

    def __init__(self, keys: KeysCollection, allow_missing_keys: bool = False) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        Randomizable.__init__(self)
        self._channel = 0

    def randomize(self, data: Union[torch.Tensor, np.ndarray]) -> None:
        self._channel = np.random.randint(data.shape[0])

    def __call__(
        self, data: Mapping[Hashable, Union[torch.Tensor, np.ndarray]]
    ) -> Mapping[Hashable, Union[torch.Tensor, np.ndarray]]:
        d = dict(data)
        for key in self.keys:
            self.randomize(d[key])
            d[key] = d[key][self._channel : self._channel + 1]
        return d


class RandomMaskIntensityd(MapTransform, Randomizable):
    """Randomly select one channel from the given sequence of images."""

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        prob: float = 0.0,
        mask_key: str = "brain_mask",
        masked_intensity: float = -1,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        Randomizable.__init__(self)
        self.mask_key = mask_key
        self.prob = prob
        self._apply = False
        self.masked_intensity = masked_intensity

    def randomize(self, data=None) -> None:
        self._apply = np.random.rand() < self.prob

    def __call__(
        self, data: Mapping[Hashable, Union[torch.Tensor, np.ndarray]]
    ) -> Mapping[Hashable, Union[torch.Tensor, np.ndarray]]:
        d = dict(data)
        mask = d[self.mask_key] > 0
        self.randomize(None)
        if self._apply:
            for key in self.keys:
                if key != self.mask_key:
                    d[key] = d[key] * mask + ~mask * self.masked_intensity
        return d


# fmt: off
label_map = {0: 0, 2: 1, 3: 2, 4: 3, 5: 3, 7: 1, 8: 2, 10: 2, 11: 2, 12: 2, 13: 2, 14: 3, 15: 3, 16: 2, 17: 2, 18: 2, 24: 3, 26: 2, 28: 1, 31: 2, 41: 1, 42: 2, 43: 3, 44: 3, 46: 1, 47: 2, 49: 2, 50: 2, 51: 2, 52: 2, 53: 2, 54: 2, 58: 2, 60: 1, 63: 2, 77: 1}
# fmt: on


class LabelRemapD(MapTransform):
    def __init__(self, keys, label_map: dict = label_map, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        self.label_map = label_map
        # LUT tensor for fast vectorized mapping
        max_label = max(label_map.keys())
        lut = torch.zeros(max_label + 1, dtype=torch.long)
        for k, v in label_map.items():
            lut[k] = v
        self.lut = lut

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            x = d[key].long()
            d[key] = self.lut[x]
        return d


def remove_channel_dim(x):
    return x.squeeze(0)


def is_greater_0(x):
    return x > 0


def parse_dtype(dtype):
    return getattr(torch, dtype)


def create_maybe_cached_dataset(
    cache: str,
    num_workers: int,
    ds: Dict,
    applied_transforms: transforms.Compose,
    persistent_cache_path="../data/monai_cache",
    verbose: bool = True,
) -> Dataset:
    """Wrapper to create a dataset using different caching strategies.

    verbose: print which caching strategy is used (for training; prediction turns it off).
    """
    say = print0 if verbose else (lambda *args, **kwargs: None)
    if cache is None or cache == "none" or not cache:
        say("Using non-cached datasets, this will be slow for training.")
        cache_ds = Dataset(data=ds, transform=applied_transforms)

    elif cache in ["preload", "runtime", "processes"]:
        say(f"Using cached datasets ({cache}).")
        if cache == "preload":
            cache = False
        if cache == "runtime":
            cache = True
        cache_ds = CacheDataset(
            data=ds,
            transform=applied_transforms,
            runtime_cache=cache,  # cache only on actual request
            num_workers=num_workers,
            copy_cache=False,
        )

    elif cache == "persistent":  # about 40 GB for RS
        cache_path = maybe_local_cache(persistent_cache_path)
        say(f"Using persistent cached datasets at {cache_path}")
        cache_ds = PersistentDataset(
            data=ds,
            transform=applied_transforms,
            cache_dir=cache_path,
        )

    else:
        raise ValueError(f"Unknown cache option {cache}")
    return cache_ds


def maybe_local_cache(
    path,
    local_cache_path,
    cached_dir_name="data",
):
    """
    search if data is available locally, if so, return the local path, otherwise
    return the original path
    """
    if hpc_cache_path := os.getenv("HPCWORK", ""):
        local_cache_path = os.path.join(hpc_cache_path, "data")

    # search for cached_dir_name in the path

    if cached_dir_name not in path.split("/"):
        print0(os.path.split(path))
        print0(
            f"Using original path as cache dir `{cached_dir_name}` not found in data path `{path}`"
        )
        return path
    subpath = path.split(cached_dir_name)[1]
    search_path = os.path.join(
        os.path.dirname(local_cache_path), cached_dir_name, subpath[1:]
    )
    if local_path := glob(search_path):
        assert len(local_path) == 1, "More than one local path found"
        print0(
            f"Using local path {local_path[0]} (found {len(os.listdir(local_path[0]))} files)"
        )
        return local_path[0]
    else:
        print0(f"No local data found at {search_path}, using original path")
        return path
