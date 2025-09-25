#!/usr/bin/env python3
"""
Update all files to use Titan v2 instead of v1
"""
import os
import re

def update_file_model_references():
    """Update all Python files to use the correct model IDs"""
    
    files_to_update = [
        "vector_bedrock.py",
        "emergency_services_vector_bedrock.py", 
        "disasters_vector_bedrock.py",
        "rebuild_bedrock_dbs.py"
    ]
    
    # Model ID mappings
    old_embedding_model = "amazon.titan-embed-text-v1"
    new_embedding_model = "amazon.titan-embed-text-v2:0"
    
    print("Updating model references in all files...")
    print(f"Changing: {old_embedding_model}")
    print(f"To: {new_embedding_model}")
    print("=" * 50)
    
    for filename in files_to_update:
        if os.path.exists(filename):
            try:
                # Read the file
                with open(filename, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Replace the model ID
                updated_content = content.replace(old_embedding_model, new_embedding_model)
                
                # Write back to file
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(updated_content)
                
                print(f"✅ Updated {filename}")
                
            except Exception as e:
                print(f"❌ Error updating {filename}: {e}")
        else:
            print(f"⚠️  {filename} not found - skipping")
    
    print("\n🎉 All files updated to use Titan v2!")
    print("Now run: python rebuild_bedrock_dbs.py")

if __name__ == "__main__":
    update_file_model_references()