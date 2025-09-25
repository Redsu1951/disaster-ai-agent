#!/usr/bin/env python3
"""
AWS Bedrock version of disasters vector database
"""
import os
import json
import pandas as pd
import boto3
from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings
from langchain_core.documents import Document
from datetime import datetime

# Configuration
DISASTERS_CSV = "disasters.csv"
DISASTERS_VECTOR_DB_DIR = "./chroma_disasters_db"
DISASTERS_COLLECTION_NAME = "disasters_data"

# AWS Configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

def row_to_disasters_json(row):
    """Convert CSV row to structured JSON for disasters"""
    return {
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

def create_disasters_search_text(row):
    """Create comprehensive search text for better disaster retrieval"""
    search_parts = []
    
    # Add key information for searching
    disaster_data = row_to_disasters_json(row)
    
    search_parts.append(f"State: {disaster_data['state']}")
    search_parts.append(f"Disaster: {disaster_data['declaration_title']}")
    search_parts.append(f"Type: {disaster_data['incident_type']}")
    search_parts.append(f"FEMA: {disaster_data['fema_declaration']}")
    search_parts.append(f"Area: {disaster_data['designated_area']}")
    search_parts.append(f"Date: {disaster_data['declaration_date']}")
    
    if disaster_data['incident_begin_date']:
        search_parts.append(f"Began: {disaster_data['incident_begin_date']}")
    
    if disaster_data['incident_end_date']:
        search_parts.append(f"Ended: {disaster_data['incident_end_date']}")
    
    return " | ".join(search_parts)

def build_disasters_vector_db():
    """Build or load disasters vector database with AWS Bedrock embeddings"""
    
    # Create AWS Bedrock embeddings
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        region_name=AWS_REGION
    )
    
    # Check if database exists
    if os.path.exists(DISASTERS_VECTOR_DB_DIR):
        print("Loading existing disasters vector database...")
        vector_store = Chroma(
            collection_name=DISASTERS_COLLECTION_NAME,
            persist_directory=DISASTERS_VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        return vector_store
    
    # Build new database
    print("Building new disasters vector database with AWS Bedrock embeddings...")
    try:
        df = pd.read_csv(DISASTERS_CSV)
        
        documents = []
        ids = []
        
        for i, row in df.iterrows():
            disaster_data = row_to_disasters_json(row)
            search_text = create_disasters_search_text(row)
            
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
        
        # Create vector store
        vector_store = Chroma(
            collection_name=DISASTERS_COLLECTION_NAME,
            persist_directory=DISASTERS_VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        
        if documents:
            vector_store.add_documents(documents=documents, ids=ids)
            print(f"Added {len(documents)} disaster documents to vector database")
        
        return vector_store
        
    except Exception as e:
        print(f"Error building disasters database: {e}")
        return None

# Initialize the disasters vector database
disasters_vector_store = build_disasters_vector_db()
disasters_retriever = disasters_vector_store.as_retriever(search_kwargs={"k": 10}) if disasters_vector_store else None

def get_active_disasters(date: str, location: str) -> list:
    """Get active disasters for a specific date and location"""
    if not disasters_retriever:
        return []
    
    # Build search query
    query = f"{location} {date} disaster emergency"
    
    try:
        docs = disasters_retriever.invoke(query)
        
        disasters = []
        for doc in docs:
            try:
                full_data = json.loads(doc.metadata.get('full_data', '{}'))
                
                # Filter for relevant disasters
                if (location.lower() in full_data.get('state', '').lower() or 
                    location.lower() in full_data.get('designated_area', '').lower()):
                    disasters.append(full_data)
                
            except (json.JSONDecodeError, KeyError):
                continue
        
        return disasters
        
    except Exception as e:
        print(f"Error getting active disasters: {e}")
        return []