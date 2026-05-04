import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_split(
    path: str = "data/AnaliseDeEmocoes_PT-br.csv",
    test_size: float = 0.2,
    seed: int = 42,
):
    df = pd.read_csv(path, sep=";")

    df = df.dropna(subset=["texto"])
    df = df[df["texto"].str.strip() != ""]

    df["texto"] = df["texto"].str.lower().str.strip()

    label_cols = [col for col in df.columns if col != "texto"]
    df["sentimento"] = df[label_cols].idxmax(axis=1)

    X = df["texto"]
    y = df["sentimento"]

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()

    print(f"Total de amostras de treino : {len(X_train)}")
    print(f"Total de amostras de teste  : {len(X_test)}")
    print(f"\nDistribuição de classes no treino:")
    print(y_train.value_counts())