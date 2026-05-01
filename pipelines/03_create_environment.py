"""
Register a custom training environment in Azure ML.
"""
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Environment
from azure.identity import DefaultAzureCredential
import sys
sys.path.insert(0, '.')
from config.config import SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME


def create_environment():
    print("=" * 60)
    print("ENVIRONMENT REGISTRATION")
    print("=" * 60)
    
    # Connect to Azure ML
    print("\n[1/3] Connecting to Azure ML...")
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ Connected")
    
    # Define the Environment
    print("\n[2/3] Defining environment...")
    env = Environment(
        name="attrition-training-env",
        version="1",
        description="Environment for employee attrition model training",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04",
        conda_file="./environments/training-env/conda.yaml"
    )
    print(f"      → Name: {env.name}")
    print(f"      → Version: {env.version}")
    print(f"      → Conda file: conda.yaml")
    
    # Register the Environment
    print("\n[3/3] Registering environment...")
    registered_env = ml_client.environments.create_or_update(env)
    print("      ✓ Environment registered!\n")
    
    # Summary
    print("=" * 60)
    print("ENVIRONMENT READY")
    print("=" * 60)
    print(f"Name:        {registered_env.name}")
    print(f"Version:     {registered_env.version}")
    print("=" * 60)
    print("\n🎉 Environment registered!\n")
    
    return registered_env


if __name__ == "__main__":
    create_environment()
