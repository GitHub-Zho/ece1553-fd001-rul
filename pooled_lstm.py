"""One validation-only sensitivity check. No tuning or test-set scoring."""
import json
from config import FINAL_SEEDS, RESULTS, TRIALS, CAP
from lstm import RULLSTM, train


class PooledLSTM(RULLSTM):
    def forward(self, x):
        sequence, (last, _) = self.recurrent(x)
        features = (last[-1] + sequence.mean(dim=1)) / 2
        return self.readout(features).squeeze(-1) * CAP


if __name__ == "__main__":
    cfg = json.loads((RESULTS / "frozen.json").read_text())
    if TRIALS[cfg["trial"]] != (cfg["hidden"], cfg["lr"]):
        raise ValueError("The frozen LSTM settings differ from the current trial grid.")
    for seed in FINAL_SEEDS:
        train(cfg["trial"], seed, RESULTS / "pooled" / f"seed_{seed}", PooledLSTM)
