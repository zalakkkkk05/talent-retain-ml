"""
pipelines/01_register_data.py
=============================
Uploads data to Azure and registers it as a Data Asset.
"""

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential
import sys
sys.path.insert(0, '.')
from config.config import (
    SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME,
    DATA_ASSET_NAME, DATA_ASSET_VERSION
)


def register_data():
    print("=" * 60)
    print("DATA REGISTRATION")
    print("=" * 60)
    
    # Connect to Azure ML
    print("\n[1/4] Connecting to Azure ML...")
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ Connected")
    
    # Check default datastore
    print("\n[2/4] Checking default datastore...")
    default_datastore = ml_client.datastores.get_default()
    print(f"      ✓ Default datastore: {default_datastore.name}")
    print(f"      → Type: {default_datastore.type}")
    print(f"      → Storage: {default_datastore.account_name}")
    
    # Define Data Asset
    print("\n[3/4] Creating Data Asset definition...")
    local_path = "./data/raw/employee_attrition.csv"
    
    data_asset = Data(
        name=DATA_ASSET_NAME,
        version=DATA_ASSET_VERSION,
        description="IBM HR Employee Attrition dataset for predicting employee turnover",
        type=AssetTypes.URI_FILE,
        path=local_path
    )
    
    print(f"      ✓ Asset defined")
    print(f"      → Name: {DATA_ASSET_NAME}")
    print(f"      → Version: {DATA_ASSET_VERSION}")
    print(f"      → Type: URI_FILE")
    
    # Upload and Register
    print("\n[4/4] Uploading and registering...")
    registered_data = ml_client.data.create_or_update(data_asset)
    print("      ✓ Data registered!\n")
    
    # Summary
    print("=" * 60)
    print("DATA ASSET REGISTERED")
    print("=" * 60)
    print(f"Name:        {registered_data.name}")
    print(f"Version:     {registered_data.version}")
    print(f"Type:        {registered_data.type}")
    print(f"Path:        {registered_data.path}")
    print("=" * 60)
    
    print("\n🎉 Data is now available in Azure ML!\n")
    
    return registered_data


if __name__ == "__main__":
    register_data()
