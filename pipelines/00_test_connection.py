"""
Test Azure ML Workspace Connection
"""
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
import sys
sys.path.insert(0, '.')
from config.config import SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME

def test_connection():
    print("=" * 60)
    print("AZURE ML CONNECTION TEST")
    print("=" * 60)
    
    print("\n[1/3] Creating credentials...")
    credential = DefaultAzureCredential()
    print("      ✓ Credentials created")
    
    print("\n[2/3] Creating MLClient...")
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ MLClient created")
    
    print("\n[3/3] Fetching workspace details...")
    workspace = ml_client.workspaces.get(WORKSPACE_NAME)
    print("      ✓ Connected!\n")
    
    print("=" * 60)
    print("WORKSPACE DETAILS")
    print("=" * 60)
    print(f"Name:           {workspace.name}")
    print(f"Location:       {workspace.location}")
    print(f"Resource Group: {workspace.resource_group}")
    print("=" * 60)
    
    print("\n🎉 CONNECTION SUCCESSFUL! You're ready to build.\n")

if __name__ == "__main__":
    test_connection()
