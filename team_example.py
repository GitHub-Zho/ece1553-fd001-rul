"""Run 'python team_example.py mlp' or 'python team_example.py gru' to inspect inputs."""
import argparse
import torch
from torch.utils.data import DataLoader, TensorDataset
from windows import load_inputs
from config import BATCH, SPLIT_SEED


def training_loader(model, seed=SPLIT_SEED):
    data = load_inputs("train", model)
    dataset = TensorDataset(torch.from_numpy(data["x"]), torch.from_numpy(data["y_cap"]))
    return DataLoader(dataset, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["mlp", "gru", "lstm"])
    args = p.parse_args()
    batch, labels = next(iter(training_loader(args.model)))
    print("First shuffled batch:", batch.shape, labels.shape)
    val = load_inputs("val", args.model)
    print("First validation engine/cycle:", val["keys"][0], "raw RUL:", val["y_raw"][0])
