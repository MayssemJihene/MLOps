"""Atelier 3 - Pipeline MLOps avec Prefect.

Usage :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train        # (alias : entrainement)
    python pipeline_prefect.py --flow evaluate

Hypotheses (a adapter a VOTRE model_pipeline.py) :
    prepare_data()                      -> X_train, X_test, y_train, y_test
    train_model(X_train, y_train)       -> model
    evaluate_model(model, X_test, y_test)
    save_model(model, path)
    load_model(path)                    -> model
"""

import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

# Fonctions modulaires de l'atelier 2 (a adapter si besoin)
from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

MODEL_PATH = "classifier.joblib"
DATA_FILE = "Churn_Modelling.csv"

# On ne scanne QUE nos fichiers (sinon venv/ est analyse -> tres lent)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd: list[str]) -> None:
    """Execute une commande, journalise la sortie, leve une erreur si echec."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Echec ({result.returncode}) : {' '.join(cmd)}")


# --------------------------------------------------------------------------
# TASKS - donnees / modele
# --------------------------------------------------------------------------
@task(name="Installer les dependances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Preparation des donnees")
def prepare_task():
    return prepare_data(DATA_FILE)


@task(name="Entrainement du modele")
def train_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modele")
def save_task(model):
    save_model(model, MODEL_PATH)
    get_run_logger().info("Modele sauvegarde dans %s", MODEL_PATH)


@task(name="Charger le modele")
def load_task():
    return load_model(MODEL_PATH)


@task(name="Evaluer le modele")
def evaluate_task(model, X_test, y_test):
    result = evaluate_model(model, X_test, y_test)
    get_run_logger().info("Resultat evaluation : %s", result)
    return result


# --------------------------------------------------------------------------
# TASKS - suivi du code (etape 4)
# --------------------------------------------------------------------------
@task(name="Formatage du code (black)")
def format_code():
    run_cmd([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualite du code (flake8)")
def code_quality():
    # black ecrit en 88 colonnes et "E203" entre en conflit avec lui
    run_cmd(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "--extend-ignore=E203",
            *PROJECT_FILES,
        ]
    )


@task(name="Securite du code (bandit)")
def code_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *PROJECT_FILES])


@task(name="Tests unitaires (pytest)")
def run_tests():
    run_cmd([sys.executable, "-m", "pytest", "-v", "test_model_pipeline.py"])


# --------------------------------------------------------------------------
# TASK optionnelle - etape 6 (repo git distant)
# --------------------------------------------------------------------------
@task(name="Recuperer le projet (git)")
def fetch_project():
    repo = os.getenv("PROJECT_REPO_URL")
    if not repo:
        get_run_logger().info("PROJECT_REPO_URL non defini : etape ignoree")
        return
    if os.path.isdir(".git"):
        run_cmd(["git", "pull"])
    else:
        run_cmd(["git", "clone", repo, "."])


# --------------------------------------------------------------------------
# FLOWS
# --------------------------------------------------------------------------
@flow(name="code", log_prints=True)
def code_flow():
    """Etape 4 : formatage -> qualite -> securite -> tests."""
    format_code()
    code_quality()
    code_security()
    run_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Preparation + entrainement + sauvegarde."""
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Chargement du modele sauvegarde + evaluation."""
    model = load_task()
    _, X_test, _, y_test = prepare_task()
    evaluate_task(model, X_test, y_test)


@flow(name="all", log_prints=True)
def all_flow():
    """Pipeline complet : dependances, code, donnees, train, save, evaluate."""
    fetch_project()
    install_dependencies()
    code_flow()  # sous-flow
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    evaluate_task(model, X_test, y_test)


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias utilise dans l'enonce
    "evaluate": evaluate_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline MLOps (Prefect)")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
