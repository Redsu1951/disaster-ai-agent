import requests

def call_local_mistral(prompt):
    """
    Calls the local Mistral-7B-Instruct model via Ollama API.
    Handles potential JSON parsing issues.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "mistral-7b-instruct",
        "prompt": prompt,
        "max_tokens": 300
    }

    response = requests.post(url, json=payload)
    response.raise_for_status()

    # Ollama may return a list of dicts or single dict
    try:
        data = response.json()
    except ValueError:
        # If response is multiple JSON objects separated by newlines
        data = [json.loads(line) for line in response.text.strip().splitlines()]

    # Get the first completion safely
    if isinstance(data, list) and "completion" in data[0]:
        return data[0]["completion"]
    elif isinstance(data, dict) and "completion" in data:
        return data["completion"]
    else:
        return str(data)
