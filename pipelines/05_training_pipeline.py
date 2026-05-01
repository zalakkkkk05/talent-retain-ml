"""
pipelines/05_training_pipeline.py
=================================
Runs a multi-step training pipeline on Azure ML.

PIPELINE STEPS:
1. Data Prep: Load, clean, encode, scale, split data
2. Training: Train Random Forest model
3. Evaluation: Test model and log metrics

WHY PIPELINES:
- One command runs all steps
- Steps automatically pass data to each other
- Full reproducibility and tracking
"""

from azure.ai.ml import MLClient, Input, Output, command
from azure.ai.ml.dsl import pipeline
from azure.identity import DefaultAzureCredential
import sys
sys.path.insert(0, '.')
from config.config import (
    SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME,
    COMPUTE_CLUSTER_NAME, DATA_ASSET_NAME, DATA_ASSET_VERSION
)


def create_pipeline():
    print("=" * 60)
    print("CREATING TRAINING PIPELINE")
    print("=" * 60)
    
    # ----------------------------------------------------------
    # STEP 1: Connect to Azure ML
    # ----------------------------------------------------------
    print("\n[1/5] Connecting to Azure ML...")
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME
    )
    print("      ✓ Connected")
    
    # ----------------------------------------------------------
    # STEP 2: Get data asset reference
    # ----------------------------------------------------------
    print("\n[2/5] Getting data asset...")
    data_asset = ml_client.data.get(name=DATA_ASSET_NAME, version=DATA_ASSET_VERSION)
    print(f"      ✓ Data: {data_asset.name} v{data_asset.version}")
    
    # ----------------------------------------------------------
    # STEP 3: Define each step as a command
    # ----------------------------------------------------------
    print("\n[3/5] Defining pipeline steps...")
    
    # Step 1: Data Preparation
    prep_step = command(
        name="data_prep",
        display_name="Data Preparation",
        code="./src/data_prep",
        command="python prep.py --data ${{inputs.raw_data}} --output ${{outputs.prepared_data}}",
        inputs={
            "raw_data": Input(type="uri_file")
        },
        outputs={
            "prepared_data": Output(type="uri_folder")
        },
        environment="attrition-training-env:1"
    )
    
    # Step 2: Model Training
    train_step = command(
        name="train_model",
        display_name="Model Training",
        code="./src/training",
        command="python train_component.py --prepared_data ${{inputs.prepared_data}} --model_output ${{outputs.model_output}} --n_estimators 100 --max_depth 10",
        inputs={
            "prepared_data": Input(type="uri_folder")
        },
        outputs={
            "model_output": Output(type="uri_folder")
        },
        environment="attrition-training-env:1"
    )
    
    # Step 3: Model Evaluation
    eval_step = command(
        name="evaluate_model",
        display_name="Model Evaluation",
        code="./src/evaluation",
        command="python evaluate.py --model_input ${{inputs.model_input}} --prepared_data ${{inputs.prepared_data}}",
        inputs={
            "model_input": Input(type="uri_folder"),
            "prepared_data": Input(type="uri_folder")
        },
        environment="attrition-training-env:1"
    )
    
    print("      ✓ Defined 3 steps: prep → train → evaluate")
    
    # ----------------------------------------------------------
    # STEP 4: Create the pipeline by connecting steps
    # ----------------------------------------------------------
    print("\n[4/5] Building pipeline...")
    
    @pipeline(
        display_name="Attrition Training Pipeline",
        description="End-to-end pipeline: prep → train → evaluate"
    )
    def attrition_pipeline(raw_data):
        # Step 1: Prepare the data
        prep = prep_step(raw_data=raw_data)
        
        # Step 2: Train model (uses output from step 1)
        train = train_step(prepared_data=prep.outputs.prepared_data)
        
        # Step 3: Evaluate model (uses outputs from step 1 and 2)
        evaluate = eval_step(
            model_input=train.outputs.model_output,
            prepared_data=prep.outputs.prepared_data
        )
        
        return {
            "prepared_data": prep.outputs.prepared_data,
            "model": train.outputs.model_output
        }
    
    # Create pipeline instance with our data
    pipeline_job = attrition_pipeline(
        raw_data=Input(type="uri_file", path=data_asset.path)
    )
    
    # Set the compute target
    pipeline_job.settings.default_compute = COMPUTE_CLUSTER_NAME
    
    print("      ✓ Pipeline built")
    
    # ----------------------------------------------------------
    # STEP 5: Submit the pipeline
    # ----------------------------------------------------------
    print("\n[5/5] Submitting pipeline...")
    
    submitted_pipeline = ml_client.jobs.create_or_update(
        pipeline_job,
        experiment_name="attrition-pipeline"
    )
    
    print("      ✓ Pipeline submitted!\n")
    
    # Summary
    print("=" * 60)
    print("PIPELINE SUBMITTED")
    print("=" * 60)
    print(f"Job name:    {submitted_pipeline.name}")
    print(f"Status:      {submitted_pipeline.status}")
    print(f"")
    print(f"🔗 Monitor at:")
    print(f"   https://ml.azure.com/runs/{submitted_pipeline.name}")
    print("=" * 60)
    
    print("\n⏳ Pipeline is running. This takes 10-15 minutes.")
    print("   You can watch the steps complete one by one in Azure ML Studio.\n")
    
    return submitted_pipeline


if __name__ == "__main__":
    create_pipeline()