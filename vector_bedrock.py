#!/usr/bin/env python3
"""
AWS Bedrock version of vector.py - Weather data vector database
"""
import os
import json
import pandas as pd
import boto3
from langchain_chroma import Chroma
from langchain_aws import BedrockEmbeddings
from langchain_core.documents import Document

# --- Configuration ---
WEATHER_CSV = "weather_data.csv"
VECTOR_DB_DIR = "./chroma_weather_db"
VECTOR_COLLECTION_NAME = "weather_data"

# AWS Configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# --- Load the CSV ---
df = pd.read_csv(WEATHER_CSV)

# --- Create AWS Bedrock embeddings ---
embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    region_name=AWS_REGION
)

# --- Check if vector DB already exists ---
add_documents = not os.path.exists(VECTOR_DB_DIR)

# --- Helper: convert CSV row to JSON ---
def row_to_weather_json(row):
    return {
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

# --- Build or load vector store ---
if add_documents:
    print("Building new weather vector database with AWS Bedrock embeddings...")
    documents = []
    ids = []

    for i, row in df.iterrows():
        weather_json = row_to_weather_json(row)
        doc = Document(
            page_content=json.dumps(weather_json, indent=2),
            metadata={"date": row.get("datetime", ""), "location": row.get("name", "")},
            id=str(i)
        )
        documents.append(doc)
        ids.append(str(i))

    vector_store = Chroma(
        collection_name=VECTOR_COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )
    vector_store.add_documents(documents=documents, ids=ids)
    print(f"Added {len(documents)} weather documents to vector database")

else:
    print("Loading existing weather vector database...")
    vector_store = Chroma(
        collection_name=VECTOR_COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

# --- Retriever: fetch top 3 relevant documents ---
retriever = vector_store.as_retriever(search_kwargs={"k": 3})