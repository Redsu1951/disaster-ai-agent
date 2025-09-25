import requests

def get_fema_data(top=2):
    """
    Fetch the top N FEMA disaster declarations.
    """
    url = "https://www.fema.gov/api/open/v1/DisasterDeclarationsSummaries"
    try:
        r = requests.get(url, params={"$top": top})
        r.raise_for_status()
        return r.json().get("DisasterDeclarationsSummaries", [])
    except Exception as e:
        print("Error fetching FEMA data:", e)
        return []

def get_noaa_alerts(top=2):
    """
    Fetch the top N active NOAA alerts.
    """
    url = "https://api.weather.gov/alerts/active"
    headers = {"User-Agent": "disaster-ai-agent"}
    try:
        r = requests.get(url, headers=headers)
        r.raise_for_status()
        return r.json().get("features", [])[:top]
    except Exception as e:
        print("Error fetching NOAA alerts:", e)
        return []
