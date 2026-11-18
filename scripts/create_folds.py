from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "data_preparation" / "accepted_manifest.csv"
OUTPUT = ROOT / "artifacts" / "cross_validation"

N_SPLITS = 5
RANDOM_STATE = 42


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Nije pronađen manifest: {INPUT}")

    df = pd.read_csv(INPUT)

    required = {"path", "class", "sha256"}
    if not required.issubset(df.columns):
        raise ValueError(f"Nedostaju kolone: {required - set(df.columns)}")

    if df["sha256"].duplicated().any():
        raise ValueError("Pronađeni su duplikati u prihvaćenom skupu.")

    if df["path"].duplicated().any():
        raise ValueError("Pronađene su ponovljene putanje.")

    if df["class"].value_counts().min() < N_SPLITS:
        raise ValueError("Nedovoljan broj primera u jednoj od klasa.")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    df["fold"] = -1

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(df["path"], df["class"]), start=1
    ):
        df.loc[validation_indices, "fold"] = fold_number

    if (df["fold"] == -1).any():
        raise RuntimeError("Neke fotografije nisu raspoređene u foldove.")

    df.to_csv(
        OUTPUT / "fold_assignments.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPODELA PODATAKA ZAVRŠENA")
    print(f"Ukupan broj fotografija: {len(df)}")
    print(f"Broj foldova: {N_SPLITS}")
    print(f"Random state: {RANDOM_STATE}")

    print("\nBROJ FOTOGRAFIJA PO FOLDOVIMA I KLASAMA:")
    table = pd.crosstab(df["fold"], df["class"])
    print(table.to_string())

    print("\nUKUPNO PO FOLDOVIMA:")
    print(df["fold"].value_counts().sort_index().to_string())

    print("\nProvera SHA-256 duplikata:",
          df["sha256"].duplicated().sum())
    print("Provera neraspoređenih fotografija:",
          (df["fold"] == -1).sum())

    print(f"\nRezultat: {OUTPUT / 'fold_assignments.csv'}")


if __name__ == "__main__":
    main()
