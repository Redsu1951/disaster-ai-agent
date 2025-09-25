# disasters_vector.py - Real FEMA Disaster Declarations Integration
import os
import json
import pandas as pd
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

# --- Configuration ---
DISASTERS_CSV = "DisasterDeclaration.csv"
VECTOR_DB_DIR = "./chroma_disasters_db"
EMBEDDINGS_MODEL = "mxbai-embed-large"
VECTOR_COLLECTION_NAME = "disaster_declarations"

# --- Load the CSV ---
print("DEBUG: Loading disaster declarations CSV...")
try:
    df = pd.read_csv(DISASTERS_CSV)
    print(f"DEBUG: Loaded {len(df)} disaster declarations")
    print(f"DEBUG: Columns: {list(df.columns)}")
    
    # Show sample data
    print(f"DEBUG: Sample row:")
    print(df.head(1).to_dict('records')[0])
    
    # Filter for Texas disasters (since we're Dallas-focused)
    tx_disasters = df[df['state'] == 'TX']
    print(f"DEBUG: Found {len(tx_disasters)} Texas disasters")
    
except Exception as e:
    print(f"DEBUG: Error loading disasters CSV: {e}")
    raise

# --- Create embeddings ---
embeddings = OllamaEmbeddings(model=EMBEDDINGS_MODEL)

# --- Check if vector DB already exists ---
add_documents = not os.path.exists(VECTOR_DB_DIR)

# --- Helper: convert disaster row to structured data ---
def row_to_disaster_json(row):
    return {
        "fema_declaration": row.get("femaDeclarationString", ""),
        "disaster_number": row.get("disasterNumber", ""),
        "state": row.get("state", ""),
        "declaration_type": row.get("declarationType", ""),
        "date": row.get("datetime", ""),
        "incident_type": row.get("incidentType", ""),
        "declaration_title": row.get("declarationTitle", ""),
        "designated_area": row.get("designatedArea", ""),
        "county_code": row.get("fipsCountyCode", ""),
        "state_code": row.get("fipsStateCode", ""),
        "ia_program": bool(row.get("iaProgramDeclared", 0)),  # Individual Assistance
        "pa_program": bool(row.get("paProgramDeclared", 0)),  # Public Assistance  
        "hm_program": bool(row.get("hmProgramDeclared", 0)),  # Hazard Mitigation
        "tribal_request": bool(row.get("tribalRequest", 0)),
        "region": row.get("region", ""),
        "incident_id": row.get("incidentId", "")
    }

# --- Build or load vector store ---
if add_documents:
    print("DEBUG: Creating disaster declarations vector store...")
    documents = []
    ids = []

    # Focus on Texas disasters for now (can expand later)
    tx_disasters = df[df['state'] == 'TX']
    
    for i, row in tx_disasters.iterrows():
        disaster_json = row_to_disaster_json(row)
        
        # Create searchable content
        searchable_content = f"""
FEMA Disaster Declaration: {disaster_json['fema_declaration']}
Date: {disaster_json['date']}
State: {disaster_json['state']}
Incident Type: {disaster_json['incident_type']}
Title: {disaster_json['declaration_title']}
Designated Area: {disaster_json['designated_area']}
Individual Assistance: {'Yes' if disaster_json['ia_program'] else 'No'}
Public Assistance: {'Yes' if disaster_json['pa_program'] else 'No'}
Hazard Mitigation: {'Yes' if disaster_json['hm_program'] else 'No'}

Full Data:
{json.dumps(disaster_json, indent=2)}
"""
        
        doc = Document(
            page_content=json.dumps(disaster_json, indent=2),
            metadata={
                "date": disaster_json['date'],
                "state": disaster_json['state'], 
                "incident_type": disaster_json['incident_type'],
                "designated_area": disaster_json['designated_area'],
                "disaster_number": str(disaster_json['disaster_number']),
                "searchable": searchable_content
            },
            id=f"disaster_{i}"
        )
        documents.append(doc)
        ids.append(f"disaster_{i}")

    print(f"DEBUG: Created {len(documents)} disaster documents")
    
    vector_store = Chroma(
        collection_name=VECTOR_COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )
    
    print("DEBUG: Adding disaster documents to vector store...")
    vector_store.add_documents(documents=documents, ids=ids)
    print("DEBUG: Disaster documents added successfully")

else:
    print("DEBUG: Loading existing disasters vector store...")
    vector_store = Chroma(
        collection_name=VECTOR_COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

# --- Retriever: fetch relevant disaster declarations ---
disasters_retriever = vector_store.as_retriever(search_kwargs={"k": 5})
print("DEBUG: Disasters retriever created successfully")

# --- Test the retriever ---
print("DEBUG: Testing disasters retriever...")
try:
    test_queries = ["Texas fire 06-02-2021", "Dallas disaster", "Texas flood"]
    for query in test_queries:
        test_docs = disasters_retriever.invoke(query)
        print(f"DEBUG: Query '{query}' returned {len(test_docs)} disaster documents")
        if test_docs:
            disaster_data = json.loads(test_docs[0].page_content)
            print(f"  - {disaster_data['incident_type']}: {disaster_data['declaration_title']}")
            print(f"  - Date: {disaster_data['date']}, Area: {disaster_data['designated_area']}")
except Exception as e:
    print(f"DEBUG: Error testing disasters retriever: {e}")

def get_active_disasters(date: str, location: str = "Texas") -> list:
    """Get active disaster declarations for a specific date and location."""
    try:
        queries = [
            f"{location} {date}",
            f"Texas {date}", 
            f"{date}",
            location
        ]
        
        for query in queries:
            docs = disasters_retriever.invoke(query)
            if docs:
                disasters = []
                for doc in docs:
                    try:
                        disaster_data = json.loads(doc.page_content)
                        # Check if disaster date matches or is recent
                        if disaster_data['date'] == date or abs_date_diff(disaster_data['date'], date) <= 7:
                            disasters.append(disaster_data)
                    except:
                        continue
                
                if disasters:
                    return disasters
        
        return []
    except Exception as e:
        print(f"DEBUG: Error fetching active disasters: {e}")
        return []

def abs_date_diff(date1: str, date2: str) -> int:
    """Calculate absolute difference between two dates in days (simple approximation)."""
    try:
        # Simple date comparison for demo - would use proper datetime parsing in production
        d1_parts = date1.split('-')
        d2_parts = date2.split('-')
        
        if len(d1_parts) == 3 and len(d2_parts) == 3:
            d1_day = int(d1_parts[0])
            d2_day = int(d2_parts[0])
            return abs(d1_day - d2_day)
        
        return 999  # Large number if can't parse
    except:
        return 999

print("DEBUG: Disasters vector system ready!")