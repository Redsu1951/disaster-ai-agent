#!/usr/bin/env python3
"""
Setup script for AWS Bedrock migration
"""
import os
import subprocess
import sys

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    return True

def install_dependencies():
    """Install required Python packages"""
    print("\n=== Installing Dependencies ===")
    
    packages = [
        "boto3",
        "langchain-aws",
        "langchain-chroma",
        "pandas",
        "langchain-core"
    ]
    
    for package in packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")
            return False
    
    return True

def check_aws_credentials():
    """Check if AWS credentials are configured"""
    print("\n=== Checking AWS Configuration ===")
    
    # Check environment variables
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    region = os.getenv("AWS_REGION")
    
    if access_key and secret_key:
        print("✅ AWS credentials found in environment variables")
        if region:
            print(f"✅ AWS region set to: {region}")
        else:
            print("⚠️  AWS_REGION not set, defaulting to us-east-1")
            os.environ["AWS_REGION"] = "us-east-1"
        return True
    
    # Check AWS CLI config
    try:
        result = subprocess.run(["aws", "configure", "list"], capture_output=True, text=True)
        if result.returncode == 0 and "access_key" in result.stdout:
            print("✅ AWS credentials found in AWS CLI configuration")
            return True
    except FileNotFoundError:
        print("⚠️  AWS CLI not installed")
    
    print("❌ No AWS credentials found")
    print("\nTo configure AWS credentials, choose one option:")
    print("\n1. Environment Variables:")
    print("   export AWS_ACCESS_KEY_ID=your_access_key_id")
    print("   export AWS_SECRET_ACCESS_KEY=your_secret_access_key")
    print("   export AWS_REGION=us-east-1")
    print("\n2. AWS CLI:")
    print("   pip install awscli")
    print("   aws configure")
    print("\n3. IAM Role (if running on EC2)")
    
    return False

def test_bedrock_access():
    """Test if Bedrock service is accessible"""
    print("\n=== Testing AWS Bedrock Access ===")
    
    try:
        import boto3
        from botocore.exceptions import ClientError, NoCredentialsError
        
        # Test Bedrock Runtime client
        bedrock_runtime = boto3.client(
            service_name='bedrock-runtime',
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
        
        # Try to list foundation models (this doesn't require special permissions)
        bedrock_client = boto3.client(
            service_name='bedrock',
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
        
        response = bedrock_client.list_foundation_models()
        print("✅ AWS Bedrock service is accessible")
        
        # Check for specific models we need
        models = response.get('modelSummaries', [])
        claude_available = any('claude' in model.get('modelId', '').lower() for model in models)
        titan_available = any('titan-embed' in model.get('modelId', '').lower() for model in models)
        
        if claude_available:
            print("✅ Claude models available")
        else:
            print("⚠️  Claude models may not be available - check model access in AWS console")
        
        if titan_available:
            print("✅ Titan embedding models available")
        else:
            print("⚠️  Titan embedding models may not be available - check model access in AWS console")
        
        return True
        
    except NoCredentialsError:
        print("❌ No valid AWS credentials found")
        return False
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'UnauthorizedOperation':
            print("❌ AWS credentials don't have permission to access Bedrock")
            print("   Make sure your IAM user/role has Bedrock permissions")
        else:
            print(f"❌ AWS Bedrock error: {error_code}")
        return False
    except Exception as e:
        print(f"❌ Error testing Bedrock access: {e}")
        return False

def check_csv_files():
    """Check if required CSV files exist"""
    print("\n=== Checking Data Files ===")
    
    required_files = [
        "weather_data.csv",
        "emergencyservices.csv",
        "disasters.csv"
    ]
    
    all_present = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file} found")
        else:
            print(f"❌ {file} not found")
            all_present = False
    
    if not all_present:
        print("\nMake sure all CSV files are in the current directory:")
        for file in required_files:
            print(f"  - {file}")
    
    return all_present

def main():
    """Main setup function"""
    print("AWS Bedrock Migration Setup")
    print("=" * 30)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Dependency installation failed")
        return False
    
    # Check AWS credentials
    if not check_aws_credentials():
        print("\n❌ AWS credentials not configured")
        return False
    
    # Test Bedrock access
    if not test_bedrock_access():
        print("\n❌ AWS Bedrock access test failed")
        return False
    
    # Check CSV files
    if not check_csv_files():
        print("\n❌ Required CSV files missing")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 SETUP COMPLETE!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Rebuild vector databases: python rebuild_bedrock_dbs.py")
    print("2. Run the application: python run_bedrock_llm.py")
    print("\nIf you encounter issues:")
    print("- Check AWS Bedrock model access in AWS console")
    print("- Ensure your AWS account has Bedrock enabled")
    print("- Verify IAM permissions for Bedrock")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)