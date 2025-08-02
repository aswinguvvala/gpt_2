"""
Complete AWS SageMaker Deployment Orchestration

This script provides end-to-end SageMaker deployment with:
- Training job submission with cost optimization
- Model registration and versioning
- Endpoint deployment with auto-scaling
- Hyperparameter tuning jobs
- Monitoring and alerting setup
- Cost tracking and optimization
"""

import os
import json
import time
import boto3
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import argparse

import sagemaker
from sagemaker.pytorch import PyTorch
from sagemaker.model import Model
from sagemaker.predictor import Predictor
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer
from sagemaker.tuner import HyperparameterTuner, IntegerParameter, ContinuousParameter
from sagemaker.model_monitor import DefaultModelMonitor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import TrainingStep, CreateModelStep

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SageMakerDeployment:
    """Complete SageMaker deployment orchestration."""
    
    def __init__(self, 
                 profile_name: str = 'default',
                 region: str = 'us-west-2',
                 bucket_name: Optional[str] = None):
        
        # Initialize AWS session
        if profile_name != 'default':
            self.session = boto3.Session(profile_name=profile_name)
        else:
            self.session = boto3.Session()
        
        self.region = region
        self.sagemaker_session = sagemaker.Session(boto_session=self.session)
        self.role = sagemaker.get_execution_role()
        
        # S3 bucket for artifacts
        if bucket_name:
            self.bucket_name = bucket_name
        else:
            self.bucket_name = self.sagemaker_session.default_bucket()
        
        logger.info(f"Initialized SageMaker deployment in {region}")
        logger.info(f"Using S3 bucket: {self.bucket_name}")
        logger.info(f"Using IAM role: {self.role}")
        
        # Cost tracking
        self.cost_tracker = {
            'training_costs': [],
            'inference_costs': [],
            'storage_costs': [],
            'total_estimated_cost': 0.0
        }
    
    def upload_training_data(self, local_data_path: str) -> str:
        """Upload training data to S3."""
        logger.info(f"Uploading training data from {local_data_path}")
        
        s3_data_path = f"s3://{self.bucket_name}/nanogpt/data"
        
        # Upload data
        s3_client = self.session.client('s3')
        
        for root, dirs, files in os.walk(local_data_path):
            for file in files:
                local_file = os.path.join(root, file)
                relative_path = os.path.relpath(local_file, local_data_path)
                s3_key = f"nanogpt/data/{relative_path}"
                
                logger.info(f"Uploading {local_file} to s3://{self.bucket_name}/{s3_key}")
                s3_client.upload_file(local_file, self.bucket_name, s3_key)
        
        logger.info(f"Training data uploaded to {s3_data_path}")
        return s3_data_path
    
    def submit_training_job(self,
                           training_data_path: str,
                           instance_type: str = 'ml.p3.2xlarge',
                           instance_count: int = 1,
                           max_runtime_hours: int = 24,
                           use_spot: bool = True,
                           hyperparameters: Optional[Dict] = None) -> sagemaker.estimator.Estimator:
        """Submit a SageMaker training job with cost optimization."""
        
        logger.info("Submitting SageMaker training job...")
        
        # Default hyperparameters
        if hyperparameters is None:
            hyperparameters = {
                'n-layer': 12,
                'n-head': 12,
                'n-embd': 768,
                'block-size': 1024,
                'batch-size': 12,
                'max-iters': 50000,
                'learning-rate': 6e-4,
                'dataset': 'openwebtext',
                'wandb-log': 'true',
                'wandb-project': 'nanogpt-sagemaker',
                'wandb-run-name': f'sagemaker-{datetime.now().strftime("%Y%m%d-%H%M%S")}'
            }
        
        # Create PyTorch estimator
        estimator = PyTorch(
            entry_point='train_sagemaker.py',
            source_dir='sagemaker',
            role=self.role,
            instance_type=instance_type,
            instance_count=instance_count,
            framework_version='2.0.1',
            py_version='py310',
            hyperparameters=hyperparameters,
            max_run=max_runtime_hours * 3600,  # seconds
            use_spot_instances=use_spot,
            max_wait=max_runtime_hours * 3600 * 2 if use_spot else None,
            checkpoint_s3_uri=f"s3://{self.bucket_name}/nanogpt/checkpoints",
            output_path=f"s3://{self.bucket_name}/nanogpt/output",
            base_job_name='nanogpt-training',
            environment={
                'WANDB_API_KEY': os.environ.get('WANDB_API_KEY', ''),
                'PYTHONPATH': '/opt/ml/code'
            },
            volume_size=100,  # GB
            keep_alive_period_in_seconds=1800,  # 30 minutes
            tags=[
                {'Key': 'Project', 'Value': 'nanoGPT'},
                {'Key': 'Purpose', 'Value': 'Training'},
                {'Key': 'Environment', 'Value': 'Production'}
            ]
        )
        
        # Calculate estimated cost
        self._estimate_training_cost(instance_type, instance_count, max_runtime_hours, use_spot)
        
        # Start training
        training_inputs = {'training': training_data_path}
        estimator.fit(training_inputs, wait=False)
        
        logger.info(f"Training job submitted: {estimator.latest_training_job.name}")
        logger.info(f"Monitor at: https://console.aws.amazon.com/sagemaker/home?region={self.region}#/jobs/{estimator.latest_training_job.name}")
        
        return estimator
    
    def setup_hyperparameter_tuning(self,
                                   training_data_path: str,
                                   max_jobs: int = 20,
                                   max_parallel_jobs: int = 3) -> HyperparameterTuner:
        """Set up hyperparameter tuning job."""
        
        logger.info("Setting up hyperparameter tuning...")
        
        # Base estimator
        estimator = PyTorch(
            entry_point='train_sagemaker.py',
            source_dir='sagemaker',
            role=self.role,
            instance_type='ml.p3.2xlarge',
            instance_count=1,
            framework_version='2.0.1',
            py_version='py310',
            max_run=4 * 3600,  # 4 hours max per job
            use_spot_instances=True,
            max_wait=8 * 3600,
            checkpoint_s3_uri=f"s3://{self.bucket_name}/nanogpt/tuning-checkpoints",
            output_path=f"s3://{self.bucket_name}/nanogpt/tuning-output",
            base_job_name='nanogpt-tuning'
        )
        
        # Hyperparameter ranges
        hyperparameter_ranges = {
            'learning-rate': ContinuousParameter(1e-5, 1e-3),
            'batch-size': IntegerParameter(8, 24),
            'n-layer': IntegerParameter(6, 24),
            'n-head': IntegerParameter(6, 16),
            'dropout': ContinuousParameter(0.0, 0.2)
        }
        
        # Fixed hyperparameters
        static_hyperparameters = {
            'n-embd': 768,
            'block-size': 1024,
            'max-iters': 10000,  # Shorter for tuning
            'dataset': 'openwebtext',
            'wandb-log': 'true',
            'wandb-project': 'nanogpt-tuning'
        }
        
        # Objective metric
        objective_metric_name = 'val_loss'
        objective_type = 'Minimize'
        
        # Create tuner
        tuner = HyperparameterTuner(
            estimator,
            objective_metric_name,
            hyperparameter_ranges,
            max_jobs=max_jobs,
            max_parallel_jobs=max_parallel_jobs,
            objective_type=objective_type,
            base_tuning_job_name='nanogpt-hpo',
            strategy='Bayesian',
            early_stopping_type='Auto'
        )
        
        # Start tuning
        training_inputs = {'training': training_data_path}
        tuner.fit(training_inputs, wait=False)
        
        logger.info(f"Hyperparameter tuning job started: {tuner.latest_tuning_job.name}")
        
        return tuner
    
    def deploy_model(self,
                    model_artifact_path: str,
                    instance_type: str = 'ml.m5.large',
                    initial_instance_count: int = 1,
                    auto_scaling: bool = True) -> Predictor:
        """Deploy model to SageMaker endpoint."""
        
        logger.info("Deploying model to SageMaker endpoint...")
        
        # Create model
        model = Model(
            image_uri=sagemaker.image_uris.retrieve(
                framework='pytorch',
                region=self.region,
                version='2.0.1',
                py_version='py310',
                instance_type=instance_type,
                image_scope='inference'
            ),
            model_data=model_artifact_path,
            role=self.role,
            entry_point='serve.py',
            source_dir='sagemaker',
            name=f'nanogpt-model-{datetime.now().strftime("%Y%m%d-%H%M%S")}',
            env={
                'PYTHONPATH': '/opt/ml/code',
                'MODEL_SERVER_TIMEOUT': '300',
                'MODEL_SERVER_WORKERS': '2'
            }
        )
        
        # Deploy endpoint
        endpoint_name = f'nanogpt-endpoint-{datetime.now().strftime("%Y%m%d-%H%M%S")}'
        
        predictor = model.deploy(
            initial_instance_count=initial_instance_count,
            instance_type=instance_type,
            endpoint_name=endpoint_name,
            serializer=JSONSerializer(),
            deserializer=JSONDeserializer(),
            wait=True,
            tags=[
                {'Key': 'Project', 'Value': 'nanoGPT'},
                {'Key': 'Purpose', 'Value': 'Inference'},
                {'Key': 'Environment', 'Value': 'Production'}
            ]
        )
        
        # Set up auto-scaling
        if auto_scaling:
            self._setup_auto_scaling(endpoint_name, instance_type)
        
        logger.info(f"Model deployed to endpoint: {endpoint_name}")
        
        # Calculate inference costs
        self._estimate_inference_cost(instance_type, initial_instance_count)
        
        return predictor
    
    def _setup_auto_scaling(self, endpoint_name: str, instance_type: str):
        """Set up auto-scaling for the endpoint."""
        
        logger.info("Setting up auto-scaling...")
        
        autoscaling_client = self.session.client('application-autoscaling')
        
        # Register scalable target
        autoscaling_client.register_scalable_target(
            ServiceNamespace='sagemaker',
            ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            MinCapacity=1,
            MaxCapacity=10,
            RoleARN=self.role
        )
        
        # Create scaling policy
        autoscaling_client.put_scaling_policy(
            PolicyName=f'{endpoint_name}-scaling-policy',
            ServiceNamespace='sagemaker',
            ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            PolicyType='TargetTrackingScaling',
            TargetTrackingScalingPolicyConfiguration={
                'TargetValue': 70.0,
                'PredefinedMetricSpecification': {
                    'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'
                },
                'ScaleOutCooldown': 300,
                'ScaleInCooldown': 300
            }
        )
        
        logger.info("Auto-scaling configured successfully")
    
    def setup_model_monitoring(self, endpoint_name: str, training_data_path: str):
        """Set up model monitoring for data drift detection."""
        
        logger.info("Setting up model monitoring...")
        
        # Create model monitor
        monitor = DefaultModelMonitor(
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600,
            sagemaker_session=self.sagemaker_session
        )
        
        # Baseline job
        baseline_results_uri = f"s3://{self.bucket_name}/model-monitor/baseline"
        
        monitor.suggest_baseline(
            baseline_dataset=training_data_path,
            dataset_format=sagemaker.model_monitor.DatasetFormat.json(),
            output_s3_uri=baseline_results_uri,
            wait=True
        )
        
        # Schedule monitoring
        schedule_name = f"{endpoint_name}-monitoring"
        
        monitor.create_monitoring_schedule(
            monitor_schedule_name=schedule_name,
            endpoint_input=endpoint_name,
            output_s3_uri=f"s3://{self.bucket_name}/model-monitor/results",
            statistics=monitor.baseline_statistics(),
            constraints=monitor.suggested_constraints(),
            schedule_cron_expression='cron(0 * * * ? *)',  # Hourly
            enable_cloudwatch_metrics=True
        )
        
        logger.info(f"Model monitoring scheduled: {schedule_name}")
    
    def _estimate_training_cost(self, instance_type: str, instance_count: int, 
                               hours: int, use_spot: bool):
        """Estimate training costs."""
        
        # Instance pricing (approximate, varies by region)
        pricing = {
            'ml.p3.2xlarge': 3.06,
            'ml.p3.8xlarge': 12.24,
            'ml.p3.16xlarge': 24.48,
            'ml.p4d.24xlarge': 32.77,
            'ml.g4dn.xlarge': 0.526,
            'ml.g4dn.2xlarge': 0.752
        }
        
        hourly_cost = pricing.get(instance_type, 3.06)  # Default to p3.2xlarge
        
        if use_spot:
            hourly_cost *= 0.3  # Spot instances are ~70% cheaper
        
        total_cost = hourly_cost * instance_count * hours
        
        self.cost_tracker['training_costs'].append({
            'instance_type': instance_type,
            'instance_count': instance_count,
            'hours': hours,
            'use_spot': use_spot,
            'estimated_cost': total_cost
        })
        
        logger.info(f"Estimated training cost: ${total_cost:.2f}")
    
    def _estimate_inference_cost(self, instance_type: str, instance_count: int):
        """Estimate monthly inference costs."""
        
        # Monthly pricing (24/7 operation)
        monthly_pricing = {
            'ml.t2.medium': 52.56,
            'ml.m5.large': 134.16,
            'ml.m5.xlarge': 268.32,
            'ml.c5.large': 124.56,
            'ml.c5.xlarge': 249.12
        }
        
        monthly_cost = monthly_pricing.get(instance_type, 134.16) * instance_count
        
        self.cost_tracker['inference_costs'].append({
            'instance_type': instance_type,
            'instance_count': instance_count,
            'estimated_monthly_cost': monthly_cost
        })
        
        logger.info(f"Estimated monthly inference cost: ${monthly_cost:.2f}")
    
    def get_cost_summary(self) -> Dict[str, Any]:
        """Get comprehensive cost summary."""
        
        total_training = sum(cost['estimated_cost'] for cost in self.cost_tracker['training_costs'])
        total_monthly_inference = sum(cost['estimated_monthly_cost'] for cost in self.cost_tracker['inference_costs'])
        
        return {
            'training_costs': self.cost_tracker['training_costs'],
            'total_training_cost': total_training,
            'inference_costs': self.cost_tracker['inference_costs'],
            'total_monthly_inference_cost': total_monthly_inference,
            'storage_costs': self.cost_tracker['storage_costs'],
            'recommendations': self._get_cost_optimization_recommendations()
        }
    
    def _get_cost_optimization_recommendations(self) -> List[str]:
        """Get cost optimization recommendations."""
        
        recommendations = [
            "✅ Use Spot instances for training (up to 70% savings)",
            "✅ Enable auto-scaling for inference endpoints", 
            "✅ Use smaller instance types for development/testing",
            "✅ Set up lifecycle policies for S3 storage",
            "✅ Monitor usage with CloudWatch and set up billing alerts",
            "🔄 Consider SageMaker Serverless Inference for low-traffic workloads",
            "🔄 Use Multi-Model Endpoints to reduce costs for multiple models",
            "🔄 Implement model compilation with SageMaker Neo for better performance"
        ]
        
        return recommendations
    
    def create_ml_pipeline(self, training_data_path: str) -> Pipeline:
        """Create a SageMaker ML Pipeline for end-to-end automation."""
        
        logger.info("Creating ML Pipeline...")
        
        # Training step
        estimator = PyTorch(
            entry_point='train_sagemaker.py',
            source_dir='sagemaker',
            role=self.role,
            instance_type='ml.p3.2xlarge',
            instance_count=1,
            framework_version='2.0.1',
            py_version='py310',
            use_spot_instances=True,
            base_job_name='nanogpt-pipeline-training'
        )
        
        training_step = TrainingStep(
            name="TrainNanoGPT",
            estimator=estimator,
            inputs={'training': training_data_path}
        )
        
        # Model creation step
        model = Model(
            image_uri=estimator.training_image_uri(),
            model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
            role=self.role,
            entry_point='serve.py',
            source_dir='sagemaker'
        )
        
        create_model_step = CreateModelStep(
            name="CreateNanoGPTModel",
            model=model
        )
        
        # Create pipeline
        pipeline = Pipeline(
            name='nanogpt-pipeline',
            steps=[training_step, create_model_step],
            sagemaker_session=self.sagemaker_session
        )
        
        # Submit pipeline
        pipeline.upsert(role_arn=self.role)
        
        logger.info(f"Pipeline created: {pipeline.name}")
        
        return pipeline

def main():
    """Main CLI interface for SageMaker deployment."""
    
    parser = argparse.ArgumentParser(description='SageMaker GPT-2 Deployment')
    parser.add_argument('--action', required=True, 
                       choices=['train', 'tune', 'deploy', 'pipeline', 'costs'],
                       help='Action to perform')
    parser.add_argument('--data-path', type=str, help='Local path to training data')
    parser.add_argument('--model-path', type=str, help='S3 path to trained model')
    parser.add_argument('--instance-type', type=str, default='ml.p3.2xlarge', 
                       help='Instance type for training')
    parser.add_argument('--inference-instance', type=str, default='ml.m5.large',
                       help='Instance type for inference')
    parser.add_argument('--profile', type=str, default='default',
                       help='AWS profile to use')
    parser.add_argument('--region', type=str, default='us-west-2',
                       help='AWS region')
    parser.add_argument('--bucket', type=str, help='S3 bucket name')
    parser.add_argument('--spot', action='store_true', help='Use spot instances')
    parser.add_argument('--auto-scale', action='store_true', help='Enable auto-scaling')
    
    args = parser.parse_args()
    
    # Initialize deployment
    deployment = SageMakerDeployment(
        profile_name=args.profile,
        region=args.region,
        bucket_name=args.bucket
    )
    
    if args.action == 'train':
        if not args.data_path:
            parser.error("--data-path required for training")
        
        # Upload data and start training
        s3_data_path = deployment.upload_training_data(args.data_path)
        estimator = deployment.submit_training_job(
            training_data_path=s3_data_path,
            instance_type=args.instance_type,
            use_spot=args.spot
        )
        
        print(f"Training job submitted: {estimator.latest_training_job.name}")
    
    elif args.action == 'tune':
        if not args.data_path:
            parser.error("--data-path required for tuning")
        
        s3_data_path = deployment.upload_training_data(args.data_path)
        tuner = deployment.setup_hyperparameter_tuning(s3_data_path)
        
        print(f"Hyperparameter tuning started: {tuner.latest_tuning_job.name}")
    
    elif args.action == 'deploy':
        if not args.model_path:
            parser.error("--model-path required for deployment")
        
        predictor = deployment.deploy_model(
            model_artifact_path=args.model_path,
            instance_type=args.inference_instance,
            auto_scaling=args.auto_scale
        )
        
        print(f"Model deployed to endpoint: {predictor.endpoint_name}")
    
    elif args.action == 'pipeline':
        if not args.data_path:
            parser.error("--data-path required for pipeline")
        
        s3_data_path = deployment.upload_training_data(args.data_path)
        pipeline = deployment.create_ml_pipeline(s3_data_path)
        
        print(f"Pipeline created: {pipeline.name}")
    
    elif args.action == 'costs':
        cost_summary = deployment.get_cost_summary()
        print(json.dumps(cost_summary, indent=2))

if __name__ == '__main__':
    main()