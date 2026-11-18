from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "artifacts" / "data_preparation" / "accepted_manifest.csv"
OUTPUT = ROOT / "artifacts" / "experiment_data"

TEST_SIZE = 0.15
RANDOM_STATE = 42
N_SPLITS = 5


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Manifest nije pronađen: {INPUT}")

    df = pd.read_csv(INPUT)

    if df["sha256"].duplicated().any():
        raise ValueError("Pronađeni su identični fajlovi u prihvaćenom skupu.")

    if df["path"].duplicated().any():
        raise ValueError("Pronađene su ponovljene putanje.")

    development, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["class"]
    )

    development = development.copy().reset_index(drop=True)
    test = test.copy().reset_index(drop=True)

    if set(development["sha256"]) & set(test["sha256"]):
        raise RuntimeError("Otkriveno preklapanje između razvojnih i testnih podataka.")

    development["fold"] = -1

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(development["path"], development["class"]),
        start=1
    ):
        development.loc[validation_indices, "fold"] = fold_number

    if (development["fold"] == -1).any():
        raise RuntimeError("Neke razvojne fotografije nisu raspoređene.")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    development.to_csv(
        OUTPUT / "development_folds.csv",
        index=False,
        encoding="utf-8-sig"
    )

    test.to_csv(
        OUTPUT / "independent_test.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPODELA EKSPERIMENTALNOG SKUPA ZAVRŠENA")
    print(f"Ukupno fotografija: {len(df)}")
    print(f"Razvojni skup: {len(development)}")
    print(f"Nezavisni testni skup: {len(test)}")
    print(f"Broj foldova: {N_SPLITS}")
    print(f"Random state: {RANDOM_STATE}")

    print("\nRAZVOJNI SKUP PO KLASAMA:")
    print(development["class"].value_counts().sort_index().to_string())

    print("\nTESTNI SKUP PO KLASAMA:")
    print(test["class"].value_counts().sort_index().to_string())

    print("\nRAZVOJNI SKUP PO FOLDOVIMA:")
    print(pd.crosstab(
        development["fold"],
        development["class"]
    ).to_string())

    print("\nUKUPNO PO FOLDOVIMA:")
    print(development["fold"].value_counts().sort_index().to_string())

    print("\nPROVERE:")
    print("Preklapanje SHA-256:", len(
        set(development["sha256"]) & set(test["sha256"])
    ))
    print("Duplikati u razvojnom skupu:", development["sha256"].duplicated().sum())
    print("Duplikati u testnom skupu:", test["sha256"].duplicated().sum())

    print(f"\nFajlovi su sačuvani u: {OUTPUT}")


if __name__ == "__main__":
    main()
