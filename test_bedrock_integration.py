#!/usr/bin/env python3
"""
Test script to verify AWS Bedrock integration
"""
import sys
import json
import os

def test_bedrock_imports():
    """Test importing Bedrock-related modules"""
    print("=== TESTING BEDROCK IMPORTS ===\n")
    
    try:
        import boto3
        print("✅ boto3 imported successfully")
        
        from langchain_aws import BedrockEmbeddings
        print("✅ BedrockEmbeddings imported successfully")
        
        from botocore.exceptions import ClientError
        print("✅ boto3 exceptions imported successfully")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Run: pip install boto3 langchain-aws")
        return False

def test_aws_connection():
    """Test AWS connection and Bedrock access"""
    print("\n=== TESTING AWS CONNECTION ===\n")
    
    try:
        import boto3
        from botocore.exceptions import ClientError, NoCredentialsError
        
        # Test basic AWS connection
        region = os.getenv("AWS_REGION", "us-east-1")
        print(f"Testing connection to AWS region: {region}")
        
        # Test Bedrock client
        bedrock_runtime = boto3.client(
            service_name='bedrock-runtime',
            region_name=region
        )
        print("✅ Bedrock runtime client created")
        
        # Test embeddings
        from langchain_aws import BedrockEmbeddings
        embeddings = BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v1",
            region_name=region
        )
        print("✅ Bedrock embeddings initialized")
        
        return True
        
    except NoCredentialsError:
        print("❌ AWS credentials not found")
        print("Configure with: aws configure")
        return False
    except ClientError as e:
        print(f"❌ AWS error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_vector_databases():
    """Test vector database creation with Bedrock embeddings"""
    print("\n=== TESTING VECTOR DATABASES ===\n")
    
    success_count = 0
    
    # Test Weather Database
    try:
        print("Testing weather vector database...")
        from vector_bedrock import retriever
        
        # Test a simple query
        docs = retriever.invoke("Dallas weather")
        print(f"✅ Weather database: Found {len(docs)} documents")
        success_count += 1
    except Exception as e:
        print(f"❌ Weather database error: {e}")
    
    # Test Emergency Services Database
    try:
        print("Testing emergency services vector database...")
        from emergency_services_vector_bedrock import find_nearest_emergency_services
        
        services = find_nearest_emergency_services("Dallas", "fire", k=2)
        print(f"✅ Emergency services database: Found {len(services)} services")
        success_count += 1
    except Exception as e:
        print(f"❌ Emergency services database error: {e}")
    
    # Test Disasters Database
    try:
        print("Testing disasters vector database...")
        from disasters_vector_bedrock import get_active_disasters
        
        disasters = get_active_disasters("06-02-2021", "Texas")
        print(f"✅ Disasters database: Found {len(disasters)} disasters")
        success_count += 1
    except Exception as e:
        print(f"❌ Disasters database error: {e}")
    
    return success_count == 3

def test_bedrock_llm():
    """Test the main LLM integration"""
    print("\n=== TESTING BEDROCK LLM ===\n")
    
    try:
        from run_bedrock_llm import call_bedrock_converse_api, detect_emergency_type
        
        # Test emergency detection
        emergency_type, action, service_type = detect_emergency_type("there's a fire in my house")
        if emergency_type:
            print(f"✅ Emergency detection working: {emergency_type} -> {service_type}")
        else:
            print("❌ Emergency detection not working")
            return False
        
        # Test Bedrock API call with a simple prompt
        print("Testing Bedrock API call...")
        response = call_bedrock_converse_api("Hello, this is a test. Please respond with 'Test successful'.")
        
        if "error" in response.lower():
            print(f"❌ Bedrock API error: {response}")
            return False
        else:
            print("✅ Bedrock API call successful")
            print(f"Response preview: {response[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Main application test error: {e}")
        return False

def test_complete_workflow():
    """Test a complete workflow"""
    print("\n=== TESTING COMPLETE WORKFLOW ===\n")
    
    try:
        from run_bedrock_llm import (
            detect_emergency_type,
            get_emergency_services_context,
            fetch_weather_context
        )
        
        # Test emergency workflow
        user_input = "I need the nearest fire station"
        location = "Dallas"
        
        # Test service detection
        from run_bedrock_llm import detect_service_request
        service_type = detect_service_request(user_input)
        
        if service_type:
            print(f"✅ Service request detected: {service_type}")
            
            # Test getting service context
            context = get_emergency_services_context(location, service_type=service_type)
            if "FIRE SERVICES" in context.upper():
                print("✅ Emergency services context generated")
            else:
                print("❌ Emergency services context incomplete")
                return False
        else:
            print("❌ Service request detection failed")
            return False
        
        # Test weather context
        weather_context = fetch_weather_context("25-02-2021", "Dallas")
        if weather_context and len(weather_context) > 10:
            print("✅ Weather context retrieved")
        else:
            print("❌ Weather context retrieval failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Complete workflow test error: {e}")
        return False

def main():
    """Run all integration tests"""
    
    print("AWS Bedrock Integration Tests")
    print("=" * 40)
    print()
    
    # Run all tests
    test_results = {
        "Bedrock Imports": test_bedrock_imports(),
        "AWS Connection": test_aws_connection(),
        "Vector Databases": test_vector_databases(),
        "Bedrock LLM": test_bedrock_llm(),
        "Complete Workflow": test_complete_workflow()
    }
    
    # Summary
    print("\n" + "="*50)
    print("TEST RESULTS SUMMARY")
    print("="*50)
    
    passed = 0
    total = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:.<30} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
        print("\nYour AWS Bedrock integration is working correctly.")
        print("You can now run the main application:")
        print("  python run_bedrock_llm.py")
        print("\nExample queries to try:")
        print("  - 'I need the nearest fire station'")
        print("  - 'There's a medical emergency'")
        print("  - 'My house is on fire' (full emergency protocol)")
        print("  - 'What's the weather like?'")
        return True
    else:
        print(f"\n❌ {total - passed} TESTS FAILED")
        print("\nTroubleshooting steps:")
        
        if not test_results["Bedrock Imports"]:
            print("1. Install dependencies: pip install boto3 langchain-aws")
        
        if not test_results["AWS Connection"]:
            print("2. Configure AWS credentials: aws configure")
            print("3. Set AWS region: export AWS_REGION=us-east-1")
            print("4. Check Bedrock access in AWS console")
        
        if not test_results["Vector Databases"]:
            print("5. Rebuild databases: python rebuild_bedrock_dbs.py")
        
        if not test_results["Bedrock LLM"]:
            print("6. Verify Bedrock model access in AWS console")
            print("7. Check IAM permissions for Bedrock")
        
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)