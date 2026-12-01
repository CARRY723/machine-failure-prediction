import json
from pathlib import Path

import torch

from compare_depth import evaluate
from dataset import prepare_data
from model import ConfigurableMLP


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_ROOT / "results" / "selected_model.json"


def main():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    data = prepare_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConfigurableMLP(metadata["hidden_sizes"]).to(device)
    model.load_state_dict(
        torch.load(
            PROJECT_ROOT / metadata["checkpoint"],
            map_location=device,
            weights_only=True,
        )
    )
    metrics = evaluate(model, data.X_test_tensor, data.Y_test_tensor, device)

    print("===== ORIGINAL-DISTRIBUTION TEST RESULTS =====")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
