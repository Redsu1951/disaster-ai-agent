#!/usr/bin/env python3
"""
Debug script to investigate the weather database and search functionality
"""
import pandas as pd
import json
import os
from vector_bedrock import vector_store, retriever

def investigate_csv():
    """Check what dates are actually in the CSV"""
    print("=== CSV Investigation ===")
    try:
        df = pd.read_csv("weather_data.csv")
        print(f"Total rows in CSV: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        
        if 'datetime' in df.columns:
            unique_dates = df['datetime'].unique()
            print(f"\nUnique dates found ({len(unique_dates)}):")
            for date in sorted(unique_dates)[:10]:  # Show first 10
                print(f"  - {date}")
            if len(unique_dates) > 10:
                print(f"  ... and {len(unique_dates) - 10} more")
                
            # Check specifically for our target date
            target_date = "25-02-2021"
            matching_rows = df[df['datetime'] == target_date]
            print(f"\nRows matching '{target_date}': {len(matching_rows)}")
            if len(matching_rows) > 0:
                print("Sample matching row:")
                print(matching_rows.iloc[0].to_dict())
        else:
            print("ERROR: 'datetime' column not found!")
            
        if 'name' in df.columns:
            unique_locations = df['name'].unique()
            print(f"\nUnique locations found ({len(unique_locations)}):")
            for loc in unique_locations:
                print(f"  - {loc}")
        else:
            print("ERROR: 'name' column not found!")
            
    except Exception as e:
        print(f"ERROR reading CSV: {e}")

def investigate_vector_store():
    """Check what's actually stored in the vector database"""
    print("\n=== Vector Store Investigation ===")
    try:
        # Get all documents
        all_docs = vector_store.get()
        print(f"Total documents in vector store: {len(all_docs['ids'])}")
        
        if len(all_docs['ids']) > 0:
            print("\nFirst few document IDs:", all_docs['ids'][:5])
            print("\nFirst few document metadatas:")
            for i, metadata in enumerate(all_docs['metadatas'][:3]):
                print(f"  Doc {i}: {metadata}")
                
            print("\nFirst document content preview:")
            print(all_docs['documents'][0][:300] + "...")
    except Exception as e:
        print(f"ERROR investigating vector store: {e}")

def test_search_queries():
    """Test various search queries to see what works"""
    print("\n=== Search Query Testing ===")
    
    test_queries = [
        "25-02-2021",
        "Dallas 25-02-2021",
        "25-02-2021 Dallas",
        "Dallas",
        "2021-02-25",
        "February 25 2021",
        "25/02/2021"
    ]
    
    for query in test_queries:
        try:
            docs = retriever.get_relevant_documents(query)
            print(f"\nQuery: '{query}' -> {len(docs)} results")
            
            if docs:
                # Show first result details
                first_doc = docs[0]
                print(f"  First result metadata: {first_doc.metadata}")
                
                # Try to parse the JSON content
                try:
                    content_json = json.loads(first_doc.page_content)
                    print(f"  Date: {content_json.get('date', 'N/A')}")
                    print(f"  Location: {content_json.get('location', 'N/A')}")
                    print(f"  Conditions: {content_json.get('conditions', 'N/A')}")
                    print(f"  Temp: {content_json.get('tempmax', 'N/A')}°F")
                    print(f"  Wind: {content_json.get('windgust', 'N/A')} mph")
                except json.JSONDecodeError:
                    print(f"  Content preview: {first_doc.page_content[:200]}...")
            else:
                print("  No results found")
                
        except Exception as e:
            print(f"  ERROR: {e}")

def test_specific_weather_extraction():
    """Test extracting weather for our specific date"""
    print("\n=== Specific Weather Extraction Test ===")
    
    target_date = "25-02-2021"
    location = "Dallas"
    
    # Try exact search first
    docs = retriever.get_relevant_documents(f"{location} {target_date}")
    
    if docs:
        print(f"Found {len(docs)} documents for '{location} {target_date}'")
        
        for i, doc in enumerate(docs):
            try:
                weather_data = json.loads(doc.page_content)
                print(f"\nDocument {i+1}:")
                print(f"  Date: {weather_data.get('date', 'N/A')}")
                print(f"  Location: {weather_data.get('location', 'N/A')}")
                print(f"  Conditions: {weather_data.get('conditions', 'N/A')}")
                print(f"  Precipitation: {weather_data.get('precip', 0)} inches")
                print(f"  Precipitation Type: {weather_data.get('preciptype', 'none')}")
                print(f"  Wind Gust: {weather_data.get('windgust', 0)} mph")
                print(f"  Humidity: {weather_data.get('humidity', 0)}%")
                
                # Check if this matches our target
                if weather_data.get('date') == target_date and weather_data.get('location') == location:
                    print(f"  ✓ EXACT MATCH for {target_date} in {location}")
                    return weather_data
                    
            except json.JSONDecodeError as e:
                print(f"  ERROR parsing JSON: {e}")
    else:
        print(f"No documents found for '{location} {target_date}'")
        
    return None

def main():
    """Run all investigations"""
    print("Weather Database Debug Tool")
    print("=" * 50)
    
    # Check if database exists
    if not os.path.exists("./chroma_weather_db"):
        print("WARNING: Vector database doesn't exist yet. Run vector.py first!")
        return
        
    investigate_csv()
    investigate_vector_store()
    test_search_queries()
    
    weather_data = test_specific_weather_extraction()
    if weather_data:
        print("\n=== SUCCESS! ===")
        print("Found the weather data for your target date/location")
    else:
        print("\n=== ISSUE IDENTIFIED ===")
        print("Could not find exact weather data for your target date/location")
        print("Check the dates and locations in your CSV file")

if __name__ == "__main__":
    main()