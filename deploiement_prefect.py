"""Atelier 3 - Etape 5 : deploiements Prefect planifies.

Terminal 1 : prefect server start
Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
             python deploiement_prefect.py        # reste actif = le "worker"
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import all_flow, evaluate_flow, train_flow

TZ = "Africa/Tunis"  # adapter a votre fuseau

if __name__ == "__main__":
    deploy_all = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=CronSchedule(cron="0 8 * * *", timezone=TZ),  # tous les jours 08:00
    )
    deploy_train = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=CronSchedule(cron="0 2 * * *", timezone=TZ),  # tous les jours 02:00
    )
    deploy_evaluate = evaluate_flow.to_deployment(name="ml-pipeline-evaluate")  # manuel

    serve(deploy_all, deploy_train, deploy_evaluate)
