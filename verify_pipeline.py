import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dataset import FAILURE_MULTIPLIER, prepare_data  # noqa: E402


def main():
    data = prepare_data()

    assert data.train_source_indices.isdisjoint(data.validation_source_indices)
    assert data.train_source_indices.isdisjoint(data.test_source_indices)
    assert data.validation_source_indices.isdisjoint(data.test_source_indices)
    assert data.train_smote_counts[0] == data.train_original_counts[0]
    assert (
        data.train_smote_counts[1]
        == data.train_original_counts[1] * FAILURE_MULTIPLIER
    )
    assert sum(data.validation_counts.values()) == 1600
    assert sum(data.test_counts.values()) == 2000

    print("PASS: original rows were split before SMOTE")
    print("PASS: validation and test partitions remain untouched")
    print("PASS: only training failures were increased to 3x")
    print("Training before SMOTE:", data.train_original_counts)
    print("Training after SMOTE:", data.train_smote_counts)
    print("Validation:", data.validation_counts)
    print("Test:", data.test_counts)


if __name__ == "__main__":
    main()
