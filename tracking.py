"""Optional MLflow experiment logging; never send raw CSV contents or model artifacts."""
import os

# Never opt in to SDK usage telemetry. Only the configured tracking destination receives logs.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"


def track(report):
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        return {"status": "disabled"}
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=uri)
        name = os.getenv("MLFLOW_EXPERIMENT_NAME", "ModelForge")
        experiment = client.get_experiment_by_name(name)
        eid = experiment.experiment_id if experiment else client.create_experiment(name)
        run = client.create_run(eid, tags={"mlflow.runName": report["name"], "modelforge.id": report["id"]})
        run_id = run.info.run_id
        try:
            for key in ("winner", "seed", "dataset_sha256", "development", "holdout", "sklearn"):
                client.log_param(run_id, key, report[key])
            for key, score in report["cv_macro_f1"].items():
                client.log_metric(run_id, f"{key}_cv_macro_f1", score["mean"])
                for param, value in score["params"].items():
                    client.log_param(run_id, f"{key}.{param}", str(value))
            for key in ("test_accuracy", "test_macro_f1"):
                client.log_metric(run_id, key, report[key])
            client.set_terminated(run_id, status="FINISHED")
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        return {"status": "logged", "run_id": run_id}
    except Exception:
        # Keep the locally trained model available even if tracking fails. Do not return secrets.
        return {"status": "failed", "message": "MLflow tracking failed; check server configuration."}
