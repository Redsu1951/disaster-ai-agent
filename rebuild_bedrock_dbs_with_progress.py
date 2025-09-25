#!/usr/bin/env python3
"""
Enhanced rebuild script with detailed progress tracking and batch processing
"""
import os
import shutil
import json
import pandas as pd
import boto3
import time
from datetime import datetime
from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings
from langchain_core.documents import Document

# AWS Configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

class ProgressTracker:
    """Track and display progress for database rebuilds"""
    
    def __init__(self, task_name, total_items):
        self.task_name = task_name
        self.total_items = total_items
        self.completed = 0
        self.start_time = datetime.now()
        self.last_update = self.start_time
    
    def update(self, completed_count, status_message=""):
        """Update progress and display"""
        self.completed = completed_count
        current_time = datetime.now()
        
        # Calculate progress
        progress_pct = (self.completed / self.total_items) * 100
        elapsed = current_time - self.start_time
        
        # Estimate remaining time
        if self.completed > 0:
            rate = self.completed / elapsed.total_seconds()
            remaining_items = self.total_items - self.completed
            eta_seconds = remaining_items / rate if rate > 0 else 0
            eta = f"{int(eta_seconds//60)}m {int(eta_seconds%60)}s"
        else:
            eta = "calculating..."
        
        # Progress bar
        bar_length = 40
        filled_length = int(bar_length * progress_pct / 100)
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        
        # Status line
        status_line = f"\r{self.task_name}: [{bar}] {progress_pct:5.1f}% ({self.completed}/{self.total_items}) ETA: {eta}"
        if status_message:
            status_line += f" | {status_message}"
        
        print(status_line, end='', flush=True)
        
        # Show final result
        if self.completed >= self.total_items:
            total_time = current_time - self.start_time
            print(f"\n✅ {self.task_name} completed in {int(total_time.total_seconds())}s")

def safe_batch_add(vector_store, documents, ids, batch_size=5, max_retries=3):
    """Safely add documents to vector store with progress tracking"""
    total_docs = len(documents)
    progress = ProgressTracker("Adding to Vector Store", total_docs)
    
    added_count = 0
    
    for i in range(0, total_docs, batch_size):
        batch_end = min(i + batch_size, total_docs)
        batch_docs = documents[i:batch_end]
        batch_ids = ids[i:batch_end]
        
        # Retry logic for each batch
        for attempt in range(max_retries):
            try:
                vector_store.add_documents(documents=batch_docs, ids=batch_ids)
                added_count += len(batch_docs)
                progress.update(added_count, f"Batch {i//batch_size + 1}")
                break
                
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    progress.update(added_count, f"Retrying batch in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    progress.update(added_count, f"Batch failed: {str(e)[:50]}")
                    print(f"\n❌ Failed to add batch {i//batch_size + 1} after {max_retries} attempts")
                    raise e
        
        # Small delay between batches to respect rate limits
        time.sleep(0.5)
    
    return added_count

def rebuild_weather_db(embeddings):
    """Rebuild weather vector database with progress tracking"""
    WEATHER_CSV = "weather_data.csv"
    VECTOR_DB_DIR = "./chroma_weather_db"
    VECTOR_COLLECTION_NAME = "weather_data"
    
    print("🌤️  REBUILDING WEATHER DATABASE")
    print("-" * 40)
    
    try:
        # Remove existing database
        if os.path.exists(VECTOR_DB_DIR):
            print("🗑️  Removing existing weather database...")
            shutil.rmtree(VECTOR_DB_DIR)
        
        # Load CSV with progress
        print("📂 Loading weather data...")
        df = pd.read_csv(WEATHER_CSV)
        total_records = len(df)
        print(f"📊 Found {total_records} weather records")
        
        # Create documents with progress tracking
        progress = ProgressTracker("Processing Weather Records", total_records)
        documents = []
        ids = []
        
        for i, row in df.iterrows():
            weather_data = {
                "location": row.get("name", "Unknown"),
                "date": row.get("datetime", ""),
                "tempmax": row.get("tempmax", 0),
                "tempmin": row.get("tempmin", 0),
                "temp": row.get("temp", 0),
                "feelslikemax": row.get("feelslikemax", 0),
                "feelslikemin": row.get("feelslikemin", 0),
                "feelslike": row.get("feelslike", 0),
                "dew": row.get("dew", 0),
                "humidity": row.get("humidity", 0),
                "precip": row.get("precip", 0),
                "precipprob": row.get("precipprob", 0),
                "precipcover": row.get("precipcover", 0),
                "preciptype": row.get("preciptype", ""),
                "snow": row.get("snow", 0),
                "snowdepth": row.get("snowdepth", 0),
                "windgust": row.get("windgust", 0),
                "windspeed": row.get("windspeed", 0),
                "winddir": row.get("winddir", 0),
                "sealevelpressure": row.get("sealevelpressure", 0),
                "cloudcover": row.get("cloudcover", 0),
                "visibility": row.get("visibility", 0),
                "solarradiation": row.get("solarradiation", 0),
                "solarenergy": row.get("solarenergy", 0),
                "uvindex": row.get("uvindex", 0),
                "severerisk": row.get("severerisk", None),
                "conditions": row.get("conditions", ""),
                "description": row.get("description", "")
            }
            
            doc = Document(
                page_content=json.dumps(weather_data, indent=2),
                metadata={"date": weather_data['date'], "location": weather_data['location']},
                id=str(i)
            )
            documents.append(doc)
            ids.append(str(i))
            
            progress.update(i + 1)
        
        print(f"\n🏗️  Creating vector store...")
        # Create vector store
        vector_store = Chroma(
            collection_name=VECTOR_COLLECTION_NAME,
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        
        # Add documents with progress tracking
        if documents:
            added_count = safe_batch_add(vector_store, documents, ids, batch_size=10)
            print(f"\n✅ Weather database rebuilt with {added_count} documents")
            return True
        else:
            print("❌ No documents to add")
            return False
        
    except Exception as e:
        print(f"\n❌ Error rebuilding weather database: {e}")
        return False

def rebuild_emergency_services_db(embeddings):
    """Rebuild emergency services vector database with progress tracking"""
    EMERGENCY_SERVICES_CSV = "emergencyservices.csv"
    EMERGENCY_VECTOR_DB_DIR = "./chroma_emergency_services_db"
    EMERGENCY_COLLECTION_NAME = "emergency_services"
    
    print("\n🚨 REBUILDING EMERGENCY SERVICES DATABASE")
    print("-" * 40)
    
    try:
        # Remove existing database
        if os.path.exists(EMERGENCY_VECTOR_DB_DIR):
            print("🗑️  Removing existing emergency services database...")
            shutil.rmtree(EMERGENCY_VECTOR_DB_DIR)
        
        # Load CSV
        print("📂 Loading emergency services data...")
        df = pd.read_csv(EMERGENCY_SERVICES_CSV)
        df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
        total_records = len(df)
        print(f"📊 Found {total_records} emergency services records")
        
        # Process records with progress tracking
        progress = ProgressTracker("Processing Emergency Services", total_records)
        documents = []
        ids = []
        processed = 0
        
        for i, row in df.iterrows():
            emergency_data = {
                "fire_station_location": str(row.get("fire_station_location", "")).strip(),
                "fire_station_address": str(row.get("fire_station_address", "")).strip(),
                "police_station_address": str(row.get("police_station_address", "")).strip(),
                "station": str(row.get("station", "")).strip(),
                "status": str(row.get("status", "")).strip(),
                "police_station_zip_code": str(row.get("police_station_zip_code", "")).strip(),
            }
            
            # Determine service types
            services = []
            if emergency_data['fire_station_address'] and emergency_data['fire_station_address'].lower() not in ['nan', 'none', '']:
                services.append("fire")
            if emergency_data['police_station_address'] and emergency_data['police_station_address'].lower() not in ['nan', 'none', '']:
                services.append("police")
            
            emergency_data['service_type'] = ", ".join(services) if services else "general"
            
            # Extract area name
            area = emergency_data['fire_station_location']
            if not area or area.lower() in ['nan', 'none', '']:
                area = emergency_data['station']
            if not area or area.lower() in ['nan', 'none', '']:
                if emergency_data['fire_station_address']:
                    area = emergency_data['fire_station_address'].split(',')[0]
                elif emergency_data['police_station_address']:
                    area = emergency_data['police_station_address'].split(',')[0]
            
            emergency_data['location_area'] = area if area and area.lower() not in ['nan', 'none', ''] else "Unknown Area"
            
            # Create search text
            search_parts = []
            for field in ["fire_station_location", "fire_station_address", "police_station_address", "station", "police_station_zip_code"]:
                value = emergency_data.get(field, "").strip()
                if value and value.lower() not in ['nan', 'none', '']:
                    search_parts.append(f"{field.replace('_', ' ')}: {value}")
            
            search_parts.append(f"services: {emergency_data['service_type']}")
            if emergency_data['status'] and emergency_data['status'].lower() not in ['nan', 'none', '']:
                search_parts.append(f"status: {emergency_data['status']}")
            
            emergency_data['search_text'] = " | ".join(search_parts)
            
            # Skip rows with no useful service information
            if (emergency_data['service_type'] == 'general' and 
                emergency_data['location_area'] == 'Unknown Area'):
                progress.update(i + 1, "Skipped - no data")
                continue
            
            doc = Document(
                page_content=emergency_data['search_text'],
                metadata={
                    "area": emergency_data['location_area'],
                    "service_type": emergency_data['service_type'],
                    "status": emergency_data['status'],
                    "full_data": json.dumps(emergency_data)
                },
                id=str(i)
            )
            documents.append(doc)
            ids.append(str(i))
            processed += 1
            
            progress.update(i + 1, f"Valid: {processed}")
        
        print(f"\n🏗️  Creating vector store...")
        # Create vector store
        vector_store = Chroma(
            collection_name=EMERGENCY_COLLECTION_NAME,
            persist_directory=EMERGENCY_VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        
        # Add documents with progress tracking
        if documents:
            added_count = safe_batch_add(vector_store, documents, ids, batch_size=8)
            print(f"\n✅ Emergency services database rebuilt with {added_count} documents (from {processed} valid records)")
            return True
        else:
            print("❌ No valid documents to add")
            return False
        
    except Exception as e:
        print(f"\n❌ Error rebuilding emergency services database: {e}")
        return False

def rebuild_disasters_db(embeddings):
    """Rebuild disasters vector database with progress tracking"""
    DISASTERS_CSV = "disasters.csv"
    DISASTERS_VECTOR_DB_DIR = "./chroma_disasters_db"
    DISASTERS_COLLECTION_NAME = "disasters_data"
    
    print("\n🏚️  REBUILDING DISASTERS DATABASE")
    print("-" * 40)
    
    try:
        # Remove existing database
        if os.path.exists(DISASTERS_VECTOR_DB_DIR):
            print("🗑️  Removing existing disasters database...")
            shutil.rmtree(DISASTERS_VECTOR_DB_DIR)
        
        # Load CSV
        print("📂 Loading disasters data...")
        df = pd.read_csv(DISASTERS_CSV)
        total_records = len(df)
        print(f"📊 Found {total_records} disaster records")
        
        # Process records with progress tracking
        progress = ProgressTracker("Processing Disaster Records", total_records)
        documents = []
        ids = []
        
        for i, row in df.iterrows():
            disaster_data = {
                "disaster_number": str(row.get("disaster_number", "")).strip(),
                "ih_program_declared": str(row.get("ih_program_declared", "")).strip(),
                "fema_declaration": str(row.get("fema_declaration", "")).strip(),
                "state": str(row.get("state", "")).strip(),
                "declaration_title": str(row.get("declaration_title", "")).strip(),
                "incident_type": str(row.get("incident_type", "")).strip(),
                "declaration_date": str(row.get("declaration_date", "")).strip(),
                "incident_begin_date": str(row.get("incident_begin_date", "")).strip(),
                "incident_end_date": str(row.get("incident_end_date", "")).strip(),
                "disaster_closeout_date": str(row.get("disaster_closeout_date", "")).strip(),
                "designated_area": str(row.get("designated_area", "")).strip(),
                "fy_declared": str(row.get("fy_declared", "")).strip(),
                "place_code": str(row.get("place_code", "")).strip(),
                "hash": str(row.get("hash", "")).strip()
            }
            
            # Create search text
            search_parts = [
                f"State: {disaster_data['state']}",
                f"Disaster: {disaster_data['declaration_title']}",
                f"Type: {disaster_data['incident_type']}",
                f"FEMA: {disaster_data['fema_declaration']}",
                f"Area: {disaster_data['designated_area']}",
                f"Date: {disaster_data['declaration_date']}"
            ]
            
            if disaster_data['incident_begin_date']:
                search_parts.append(f"Began: {disaster_data['incident_begin_date']}")
            
            if disaster_data['incident_end_date']:
                search_parts.append(f"Ended: {disaster_data['incident_end_date']}")
            
            search_text = " | ".join(search_parts)
            
            doc = Document(
                page_content=search_text,
                metadata={
                    "state": disaster_data['state'],
                    "incident_type": disaster_data['incident_type'],
                    "declaration_date": disaster_data['declaration_date'],
                    "fema_declaration": disaster_data['fema_declaration'],
                    "full_data": json.dumps(disaster_data)
                },
                id=str(i)
            )
            documents.append(doc)
            ids.append(str(i))
            
            progress.update(i + 1)
        
        print(f"\n🏗️  Creating vector store...")
        # Create vector store
        vector_store = Chroma(
            collection_name=DISASTERS_COLLECTION_NAME,
            persist_directory=DISASTERS_VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        
        # Add documents with progress tracking
        if documents:
            added_count = safe_batch_add(vector_store, documents, ids, batch_size=12)
            print(f"\n✅ Disasters database rebuilt with {added_count} documents")
            return True
        else:
            print("❌ No documents to add")
            return False
        
    except Exception as e:
        print(f"\n❌ Error rebuilding disasters database: {e}")
        return False

def main():
    """Main rebuild function with comprehensive progress tracking"""
    
    start_time = datetime.now()
    
    print("🚀 AWS BEDROCK DATABASE REBUILD")
    print("=" * 50)
    print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Initialize embeddings
    try:
        print("🔗 Initializing AWS Bedrock embeddings...")
        embeddings = BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v2:0",
            region_name=AWS_REGION
        )
        print("✅ Bedrock embeddings initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize embeddings: {e}")
        print("\nTroubleshooting:")
        print("1. Check AWS credentials: aws configure list")
        print("2. Verify AWS region: echo $AWS_REGION")
        print("3. Confirm Bedrock access in AWS console")
        return False
    
    # Track overall progress
    databases = ["Weather", "Emergency Services", "Disasters"]
    completed_dbs = 0
    
    # Rebuild databases
    results = {}
    
    try:
        # Weather Database
        results["weather"] = rebuild_weather_db(embeddings)
        if results["weather"]:
            completed_dbs += 1
        
        # Emergency Services Database
        results["emergency"] = rebuild_emergency_services_db(embeddings)
        if results["emergency"]:
            completed_dbs += 1
        
        # Disasters Database  
        results["disasters"] = rebuild_disasters_db(embeddings)
        if results["disasters"]:
            completed_dbs += 1
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Build interrupted by user")
        return False
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        return False
    
    # Final summary
    end_time = datetime.now()
    total_time = end_time - start_time
    
    print("\n" + "=" * 50)
    print("📊 REBUILD SUMMARY")
    print("=" * 50)
    
    print(f"Weather Database.......... {'✅ SUCCESS' if results['weather'] else '❌ FAILED'}")
    print(f"Emergency Services........ {'✅ SUCCESS' if results['emergency'] else '❌ FAILED'}")
    print(f"Disasters Database........ {'✅ SUCCESS' if results['disasters'] else '❌ FAILED'}")
    
    print(f"\nCompleted: {completed_dbs}/3 databases")
    print(f"Total time: {int(total_time.total_seconds())}s")
    print(f"Finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    if completed_dbs == 3:
        print("\n🎉 ALL DATABASES REBUILT SUCCESSFULLY!")
        print("\nNext steps:")
        print("1. Test integration: python test_bedrock_integration.py")
        print("2. Run application: python run_bedrock_llm.py")
        print("\nYour emergency response system is ready!")
        return True
    else:
        print(f"\n⚠️  {3 - completed_dbs} database(s) failed to rebuild")
        print("\nCheck error messages above and ensure:")
        print("- All CSV files are present and readable")
        print("- AWS Bedrock access is properly configured")
        print("- Sufficient disk space for vector databases")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)