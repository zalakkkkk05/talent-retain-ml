"""
pipelines/04_submit_training_job.py
===================================
Submits a training job to Azure ML.

THIS RUNS ON YOUR MAC:
- Creates a "command job" definition
- Submits it to Azure ML
- Azure runs train.py on the compute cluster
- You can monitor progress in Azure ML Studio
"""

# ============================================================
# IMPORTS
# ============================================================

from azure.ai.ml import MLClient    # Connection to Azure ML
from azure.ai.ml import command     # Creates a command job
from azure.ai.ml import Input       # Defines input data
from azure.identity import DefaultAzureCredential

import sys
sys.path.insert(0, '.')
from config.config import (
    SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME,
    COMPUTE_CLUSTER_NAME, DATA_ASSET_NAME, DATA_ASSET_VERSION
)


# ============================================================
# MAIN FUNCTION
# ============================================================

def submit_training_job():
    print("=" * 60)
    print("SUBMITTING TRAINING JOB")
    print("=" * 60)
    
    # ----------------------------------------------------------
    # STEP 1: Connect to Azure ML
    # ----------------------------------------------------------
    print("\n[1/4] Connecting to Azure ML...")
    
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ Connected")
    
    # ----------------------------------------------------------
    # STEP 2: Get reference to our registered data
    # ----------------------------------------------------------
    print("\n[2/4] Getting data asset reference...")
    
    # Get the data asset we registered in Section 2
    # This returns info about where the data is stored in Azure
    data_asset = ml_client.data.get(name=DATA_ASSET_NAME, version=DATA_ASSET_VERSION)
    print(f"      ✓ Data: {data_asset.name} v{data_asset.version}")
    
    # ----------------------------------------------------------
    # STEP 3: Define the command job
    # ----------------------------------------------------------
    print("\n[3/4] Defining job...")
    
    # command() creates a job definition
    # Think of it as filling out a form: "What to run, where, with what"
    job = command(
        # ========== WHAT CODE TO RUN ==========
        # Folder containing train.py (will be uploaded to Azure)
        code="./src/training",
        
        # The exact command to run
        # ${{inputs.data}} gets replaced with actual file path at runtime
        command="python train.py --data ${{inputs.data}} --n_estimators 100 --max_depth 10",
        
        # ========== WHAT DATA TO USE ==========
        # Azure downloads this data and passes the path to train.py
        inputs={
            "data": Input(type="uri_file", path=data_asset.path)
        },
        
        # ========== WHERE TO RUN ==========
        # Our compute cluster from Section 3
        compute=COMPUTE_CLUSTER_NAME,
        
        # ========== WHAT PACKAGES TO USE ==========
        # Our environment from Section 4 (has pandas, sklearn, mlflow)
        environment="attrition-training-env:1",
        
        # ========== ORGANIZATION ==========
        # Experiment name: groups related runs together
        experiment_name="attrition-training",
        
        # Display name: friendly name for this specific run
        display_name="random-forest-baseline"
    )
    
    print("      ✓ Job defined")
    print(f"      → Code: ./src/training/train.py")
    print(f"      → Compute: {COMPUTE_CLUSTER_NAME}")
    print(f"      → Environment: attrition-training-env:1")
    
    # ----------------------------------------------------------
    # STEP 4: Submit the job
    # ----------------------------------------------------------
    print("\n[4/4] Submitting job to Azure ML...")
    
    # This sends the job to Azure
    # Azure will: spin up VM, install packages, run code, log results
    submitted_job = ml_client.jobs.create_or_update(job)
    
    print("      ✓ Job submitted!\n")
    
    # ----------------------------------------------------------
    # SUCCESS SUMMARY
    # ----------------------------------------------------------
    print("=" * 60)
    print("JOB SUBMITTED")
    print("=" * 60)
    print(f"Job name:    {submitted_job.name}")
    print(f"Status:      {submitted_job.status}")
    print(f"Experiment:  {submitted_job.experiment_name}")
    print(f"")
    print(f"🔗 Monitor at:")
    print(f"   https://ml.azure.com/runs/{submitted_job.name}")
    print("=" * 60)
    
    print("\n⏳ Job is running on Azure. This takes 5-10 minutes.")
    print("   (First run takes longer because environment is being built)\n")
    
    return submitted_job


# ============================================================
# RUN THE SCRIPT
# ============================================================

if __name__ == "__main__":
    submit_training_job()
