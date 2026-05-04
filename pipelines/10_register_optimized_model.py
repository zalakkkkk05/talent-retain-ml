"""
Register the optimized model from the latest pipeline run.
"""
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential
import sys
sys.path.insert(0, '.')
from config.config import SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME


def register_model():
    print("=" * 60)
    print("REGISTERING OPTIMIZED MODEL")
    print("=" * 60)
    
    # Connect
    print("\n[1/3] Connecting to Azure ML...")
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ Connected")
    
    # Find latest pipeline job, then its train child job
    print("\n[2/3] Finding latest training job...")
    
    # List recent jobs
    jobs = list(ml_client.jobs.list(max_results=50))
    
    train_job_name = None
    for job in jobs:
        # Look for the train step (child job), not the parent pipeline
        if job.display_name == "Model Training" or job.display_name == "train":
            train_job_name = job.name
            print(f"      ✓ Found train step: {job.display_name} ({train_job_name})")
            break
    
    if not train_job_name:
        print("      ❌ Could not find training job automatically.")
        print("\n      Go to Azure ML Studio → Jobs → Click on your pipeline")
        print("      Click on 'train' step → Copy the job ID from the URL")
        train_job_name = input("\n      Enter train job ID: ").strip()
    
    # Register model
    print("\n[3/3] Registering optimized model...")
    
    model = Model(
        path=f"azureml://jobs/{train_job_name}/outputs/model_output",
        name="attrition-model-optimized",
        description="Optimized Random Forest model with 20% threshold for better recall (66% vs 10%)",
        type=AssetTypes.MLFLOW_MODEL,
        tags={
            "threshold": "0.20",
            "recall": "66%",
            "framework": "sklearn",
            "algorithm": "RandomForest"
        }
    )
    
    registered_model = ml_client.models.create_or_update(model)
    
    print("      ✓ Model registered!\n")
    
    print("=" * 60)
    print("OPTIMIZED MODEL REGISTERED")
    print("=" * 60)
    print(f"Name:        {registered_model.name}")
    print(f"Version:     {registered_model.version}")
    print(f"Description: {registered_model.description}")
    print("=" * 60)
    
    return registered_model


if __name__ == "__main__":
    register_model()