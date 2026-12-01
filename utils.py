from torch.utils.data import Dataset,DataLoader
import numpy as np
import os
import torch

def collate_faultseg(batch):
    # Each item contains both the original volume and its flipped copy.
    xs, ys = zip(*batch)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def standardize_volume(volume, source="volume"):
    """Standardize one volume; reject invalid data before it reaches the model."""
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3 or any(size == 0 for size in volume.shape):
        raise ValueError(f"{source}: expected a nonempty 3D volume, got {volume.shape}")
    if not np.isfinite(volume).all():
        raise ValueError(f"{source}: volume contains NaN or infinity")
    mean = volume.mean()
    std = volume.std()
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(f"{source}: expected a finite, positive standard deviation, got {std}")
    normalized = (volume - mean) / std
    if not np.isfinite(normalized).all():
        raise ValueError(f"{source}: normalization produced NaN or infinity")
    return normalized


def read_training_volume(path):
    volume = np.fromfile(path, dtype=np.float32)
    expected = 128 ** 3
    if volume.size != expected:
        raise ValueError(f"{path}: expected {expected} float32 values, got {volume.size}")
    return volume.reshape(128, 128, 128)

class FaultDataset(Dataset):
    def __init__(self,seis_dir,fault_dir,data_IDs):
        self.data_IDs = data_IDs
        self.seis_dir = seis_dir
        self.fault_dir = fault_dir

    def __len__(self):
        return len(self.data_IDs) 

    def __getitem__(self, index):
        sample_id = self.data_IDs[index]
        seis_path = os.path.join(
            self.seis_dir,"{}.dat".format(sample_id)
        )

        fault_path = os.path.join(
            self.fault_dir,"{}.dat".format(sample_id)
        )
        gx = standardize_volume(read_training_volume(seis_path), seis_path)
        fx = read_training_volume(fault_path)
        if not np.isfinite(fx).all() or np.any((fx < 0) | (fx > 1)):
            raise ValueError(f"{fault_path}: fault labels must be finite values in [0, 1]")

        gx = np.transpose(gx)
        fx = np.transpose(fx)

        
        gx_flip = np.flipud(gx)
        fx_flip = np.flipud(fx)

        gx = torch.from_numpy(gx.copy())
        fx = torch.from_numpy(fx.copy())

        gx = gx.unsqueeze(0)
        fx = fx.unsqueeze(0)

        gx_flip = torch.from_numpy(gx_flip.copy()).unsqueeze(0)
        fx_flip = torch.from_numpy(fx_flip.copy()).unsqueeze(0)

        X = torch.stack([gx, gx_flip], dim=0)
        Y = torch.stack([fx, fx_flip], dim=0)

        return X,Y


if __name__ == "__main__":

    dataset = FaultDataset(
        seis_dir="./data/train/seis",
        fault_dir="./data/train/fault",
        data_IDs=range(200)
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_faultseg
    )


    #gx, fx = dataset[0]

    for batch_index, (X, Y) in enumerate(loader):

        print("第{}批：地震体形状={}，标签形状={}".format(
                 batch_index, X.shape, Y.shape
    ))

        print("地震数据翻转是否正确：{}".format(
        torch.equal(X[1], torch.flip(X[0], dims=[1]))
    ))

        print("断层标签翻转是否正确：{}".format(
        torch.equal(Y[1], torch.flip(Y[0], dims=[1]))
    ))

        if batch_index == 2:
            break


    valid_dataset = FaultDataset(
    seis_dir="./data/validation/seis",
    fault_dir="./data/validation/fault",
    data_IDs=range(20)
)


    print("训练集原始样本数：{}\n验证集原始样本数：{}".format(
    len(dataset), len(valid_dataset)
))
