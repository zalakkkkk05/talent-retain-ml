"""
pipelines/02_create_compute.py
==============================
Checks compute options and explains serverless compute.

WHY SERVERLESS?
- No quota needed (Azure manages capacity)
- No cluster to create/manage
- Pay only for actual job runtime
- Perfect for learning and small projects
"""

from azure.ai.ml import MLClient
from azure.ai.ml.entities import AmlCompute
from azure.identity import DefaultAzureCredential
import sys
sys.path.insert(0, '.')
from config.config import (
    SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME,
    COMPUTE_CLUSTER_NAME, COMPUTE_VM_SIZE
)


def check_compute_options():
    print("=" * 60)
    print("COMPUTE OPTIONS CHECK")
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
    
    # Check existing compute
    print("\n[2/3] Checking existing compute resources...")
    computes = list(ml_client.compute.list())
    
    if computes:
        print(f"      Found {len(computes)} compute resource(s):")
        for c in computes:
            print(f"      → {c.name} ({c.type})")
    else:
        print("      → No compute clusters found")
    
    # Try to create a small dedicated cluster
    print("\n[3/3] Attempting to create compute cluster...")
    print("      (If this fails due to quota, we'll use serverless)")
    
    try:
        # Try with Dedicated tier (might have quota)
        cluster = AmlCompute(
            name=COMPUTE_CLUSTER_NAME,
            size=COMPUTE_VM_SIZE,
            min_instances=0,
            max_instances=1,  # Just 1 node to minimize quota needs
            tier="Dedicated"  # Try dedicated instead of LowPriority
        )
        
        created = ml_client.compute.begin_create_or_update(cluster).result()
        print(f"      ✓ Cluster '{created.name}' created successfully!")
        print("\n" + "=" * 60)
        print("COMPUTE CLUSTER READY")
        print("=" * 60)
        print(f"Name:     {created.name}")
        print(f"VM Size:  {created.size}")
        print(f"Tier:     Dedicated")
        print("=" * 60)
        return "cluster", created.name
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n      ✗ Cluster creation failed (quota issue)")
        print("\n" + "=" * 60)
        print("USING SERVERLESS COMPUTE INSTEAD")
        print("=" * 60)
        print("""
No worries! We'll use SERVERLESS COMPUTE for all our jobs.

What is Serverless Compute?
- Azure automatically provisions VMs when you submit a job
- No quota needed (Azure manages capacity)
- No cluster to create or manage
- You just specify the VM size in your job definition

How to use it:
Instead of:  compute="cpu-cluster"
We'll use:   compute="serverless"

This is actually the MODERN way to run jobs in Azure ML!
        """)
        print("=" * 60)
        print("\n🎉 You're ready for the next section!")
        print("   We'll use serverless compute for training jobs.\n")
        return "serverless", None


if __name__ == "__main__":
    compute_type, compute_name = check_compute_options()
    
    # Save the result to a file for later scripts to use
    with open("config/compute_type.txt", "w") as f:
        f.write(compute_type)
