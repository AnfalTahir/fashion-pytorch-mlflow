import mlflow
import optuna
from train import train


def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        acc = train(
            lr=lr,
            epochs=3,
            batch_size=batch_size,
            dropout=dropout,
            weight_decay=weight_decay,
            register_name="FashionCNN_Tuned",
            nested=True,
        )
        return acc


if __name__ == "__main__":
    mlflow.set_experiment("fashion-mnist-optuna")
    with mlflow.start_run(run_name="optuna_study"):
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=5)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_trial_acc", study.best_value)
        print("Best params:", study.best_params, "| Best acc:", study.best_value)