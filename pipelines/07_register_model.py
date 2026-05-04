"""
Register the MLflow model from the pipeline output.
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
    print("REGISTERING MLFLOW MODEL")
    print("=" * 60)
    
    # Connect
    print("\n[1/2] Connecting to Azure ML...")
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ Connected")
    
    # Register model
    print("\n[2/2] Registering MLflow model...")
    
    model = Model(
        path="azureml://jobs/7932bd0c-574d-49c2-92e7-4a3f95949ca6/outputs/model_output",
        name="attrition-model-mlflow",
        description="Random Forest model (MLflow format) for employee attrition prediction",
        type=AssetTypes.MLFLOW_MODEL
    )
    
    registered_model = ml_client.models.create_or_update(model)
    
    print("      ✓ Model registered!\n")
    
    print("=" * 60)
    print("MLFLOW MODEL REGISTERED")
    print("=" * 60)
    print(f"Name:    {registered_model.name}")
    print(f"Version: {registered_model.version}")
    print(f"Type:    MLflow")
    print("=" * 60)
    
    return registered_model


if __name__ == "__main__":
    register_model()