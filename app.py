from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Import local Mistral and data fetch modules
from local_mistral import call_local_mistral
from fetch_data import get_fema_data, get_noaa_alerts

@app.route("/chat", methods=["POST"])
def chat():
    """
    POST endpoint to handle user messages.
    Expects JSON: {"message": "<your question>"}
    """
    data = request.json
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Message field is required"}), 400

    # Fetch live disaster data
    fema_info = get_fema_data()
    noaa_info = get_noaa_alerts()

    # Construct prompt for local Mistral
    context = f"FEMA disasters: {fema_info}\nNOAA alerts: {noaa_info}\n"
    prompt = f"You are a disaster-response assistant.\n{context}\nUser: {user_message}\nAssistant:"

    # Generate response using local Mistral
    try:
        answer = call_local_mistral(prompt)
    except Exception as e:
        answer = f"Error generating response from local Mistral: {e}"

    return jsonify({"answer": answer})

@app.route("/status", methods=["GET"])
def status():
    """
    GET endpoint to check API status.
    Returns info about local Mistral usage and disaster records fetched.
    """
    fema_count = len(get_fema_data())
    noaa_count = len(get_noaa_alerts())

    return jsonify({
        "status": "ok",
        "using": "local Mistral",
        "fema_records": fema_count,
        "noaa_alerts": noaa_count
    })

if __name__ == "__main__":
    # Run Flask locally on port 5000
    app.run(port=5000, debug=True)
