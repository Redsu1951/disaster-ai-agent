#!/usr/bin/env python3
"""
AWS Bedrock version of emergency services vector database
"""
import os
import json
import pandas as pd
import boto3
from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings
from langchain_core.documents import Document

# Configuration
EMERGENCY_SERVICES_CSV = "emergencyservices.csv"
EMERGENCY_VECTOR_DB_DIR = "./chroma_emergency_services_db"
EMERGENCY_COLLECTION_NAME = "emergency_services"

# AWS Configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

def row_to_emergency_services_json(row):
    """Convert CSV row to structured JSON for emergency services"""
    return {
        "fire_station_location": str(row.get("fire_station_location", "")).strip(),
        "fire_station_address": str(row.get("fire_station_address", "")).strip(),
        "police_station_address": str(row.get("police_station_address", "")).strip(),
        "station": str(row.get("station", "")).strip(),
        "status": str(row.get("status", "")).strip(),
        "police_station_zip_code": str(row.get("police_station_zip_code", "")).strip(),
        "service_type": determine_service_type(row),
        "location_area": extract_area_name(row),
        "search_text": create_search_text(row)
    }

def determine_service_type(row):
    """Determine what type of emergency services are available"""
    services = []
    
    fire_addr = str(row.get("fire_station_address", "")).strip()
    police_addr = str(row.get("police_station_address", "")).strip()
    
    if fire_addr and fire_addr.lower() not in ['nan', 'none', '']:
        services.append("fire")
    
    if police_addr and police_addr.lower() not in ['nan', 'none', '']:
        services.append("police")
    
    return ", ".join(services) if services else "general"

def extract_area_name(row):
    """Extract area name from available fields"""
    area = str(row.get("fire_station_location", "")).strip()
    
    if not area or area.lower() in ['nan', 'none', '']:
        area = str(row.get("station", "")).strip()
    
    if not area or area.lower() in ['nan', 'none', '']:
        fire_addr = str(row.get("fire_station_address", "")).strip()
        police_addr = str(row.get("police_station_address", "")).strip()
        
        if fire_addr and fire_addr.lower() not in ['nan', 'none', '']:
            area = fire_addr.split(',')[0]
        elif police_addr and police_addr.lower() not in ['nan', 'none', '']:
            area = police_addr.split(',')[0]
    
    return area if area and area.lower() not in ['nan', 'none', ''] else "Unknown Area"

def create_search_text(row):
    """Create comprehensive search text for better retrieval"""
    search_parts = []
    
    fields_to_include = [
        "fire_station_location", "fire_station_address", 
        "police_station_address", "station", "police_station_zip_code"
    ]
    
    for field in fields_to_include:
        value = str(row.get(field, "")).strip()
        if value and value.lower() not in ['nan', 'none', '']:
            search_parts.append(f"{field.replace('_', ' ')}: {value}")
    
    service_type = determine_service_type(row)
    search_parts.append(f"services: {service_type}")
    
    status = str(row.get("status", "")).strip()
    if status and status.lower() not in ['nan', 'none', '']:
        search_parts.append(f"status: {status}")
    
    return " | ".join(search_parts)

def build_emergency_services_vector_db():
    """Build or load emergency services vector database with AWS Bedrock embeddings"""
    
    # Create AWS Bedrock embeddings
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        region_name=AWS_REGION
    )
    
    # Check if database exists
    if os.path.exists(EMERGENCY_VECTOR_DB_DIR):
        print("Loading existing emergency services vector database...")
        vector_store = Chroma(
            collection_name=EMERGENCY_COLLECTION_NAME,
            persist_directory=EMERGENCY_VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        return vector_store
    
    # Build new database
    print("Building new emergency services vector database with AWS Bedrock embeddings...")
    try:
        df = pd.read_csv(EMERGENCY_SERVICES_CSV)
        # Clean column names
        df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
        
        documents = []
        ids = []
        
        for i, row in df.iterrows():
            emergency_data = row_to_emergency_services_json(row)
            
            # Skip rows with no useful service information
            if (emergency_data['service_type'] == 'general' and 
                emergency_data['location_area'] == 'Unknown Area'):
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
        
        # Create vector store
        vector_store = Chroma(
            collection_name=EMERGENCY_COLLECTION_NAME,
            persist_directory=EMERGENCY_VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        
        if documents:
            vector_store.add_documents(documents=documents, ids=ids)
            print(f"Added {len(documents)} emergency services documents to vector database")
        
        return vector_store
        
    except Exception as e:
        print(f"Error building emergency services database: {e}")
        return None

# Initialize the emergency services vector database
emergency_services_vector_store = build_emergency_services_vector_db()
emergency_services_retriever = emergency_services_vector_store.as_retriever(search_kwargs={"k": 5}) if emergency_services_vector_store else None

def find_nearest_emergency_services(location: str, service_type: str = None, k: int = 5) -> list:
    """Find nearest emergency services based on location and service type"""
    if not emergency_services_retriever:
        return []
    
    # Build search query
    if service_type:
        query = f"{location} {service_type} station"
    else:
        query = f"{location} emergency services"
    
    try:
        docs = emergency_services_retriever.invoke(query)
        
        services = []
        for doc in docs[:k]:
            try:
                full_data = json.loads(doc.metadata.get('full_data', '{}'))
                
                # Filter by service type if specified
                if service_type and service_type not in full_data.get('service_type', ''):
                    continue
                
                services.append(full_data)
                
            except (json.JSONDecodeError, KeyError):
                continue
        
        return services
        
    except Exception as e:
        print(f"Error finding emergency services: {e}")
        return []

def get_emergency_service_recommendations(location: str, service_type: str) -> str:
    """Get emergency service recommendations for a specific emergency type"""
    services = find_nearest_emergency_services(location, service_type, k=3)
    
    if service_type == "fire":
        response = f"🔥 FIRE EMERGENCY SERVICES IN {location.upper()}:\n\n"
        response += "🚨 CALL 911 IMMEDIATELY FOR FIRE EMERGENCIES\n\n"
        
        if services:
            response += "Nearest Fire Stations:\n"
            for i, service in enumerate(services, 1):
                if service['fire_station_address']:
                    response += f"{i}. {service['location_area']}\n"
                    response += f"   Address: {service['fire_station_address']}\n\n"
        else:
            response += "No specific fire station data available. Still call 911.\n"
        
    elif service_type == "medical":
        response = f"🚑 MEDICAL EMERGENCY SERVICES IN {location.upper()}:\n\n"
        response += "🚨 CALL 911 IMMEDIATELY FOR MEDICAL EMERGENCIES\n\n"
        response += "Fire stations typically provide EMS services:\n\n"
        
        if services:
            for i, service in enumerate(services, 1):
                if service['fire_station_address']:
                    response += f"{i}. {service['location_area']} Fire/EMS\n"
                    response += f"   Address: {service['fire_station_address']}\n\n"
        else:
            response += "No specific EMS station data available. Still call 911.\n"
    
    elif service_type == "police":
        response = f"🚔 POLICE EMERGENCY SERVICES IN {location.upper()}:\n\n"
        response += "🚨 CALL 911 IMMEDIATELY FOR POLICE EMERGENCIES\n\n"
        
        if services:
            response += "Nearest Police Stations:\n"
            for i, service in enumerate(services, 1):
                if service['police_station_address']:
                    response += f"{i}. {service['location_area']}\n"
                    response += f"   Address: {service['police_station_address']}\n\n"
        else:
            response += "No specific police station data available. Still call 911.\n"
    
    else:
        response = f"🚨 EMERGENCY SERVICES IN {location.upper()}:\n\n"
        response += "🚨 CALL 911 IMMEDIATELY FOR ANY EMERGENCY\n\n"
        
        if services:
            response += "Available Emergency Services:\n"
            for i, service in enumerate(services, 1):
                response += f"{i}. {service['location_area']} - {service['service_type'].title()}\n"
                if service['fire_station_address']:
                    response += f"   Fire: {service['fire_station_address']}\n"
                if service['police_station_address']:
                    response += f"   Police: {service['police_station_address']}\n"
                response += "\n"
        else:
            response += "No specific emergency services data available. Still call 911.\n"
    
    return response