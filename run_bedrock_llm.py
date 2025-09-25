#!/usr/bin/env python3
"""
AWS Bedrock version of the disaster assistant - Main application with Location Services
"""
import boto3
import json
import sys
import os
from botocore.exceptions import ClientError
from typing import Union, Optional

# Import our updated modules
from vector_bedrock import retriever  # Weather data retriever
from disasters_vector_bedrock import disasters_retriever, get_active_disasters  # Disaster data retriever
from emergency_services_vector_bedrock import (
    get_emergency_service_recommendations, 
    find_nearest_emergency_services, 
    emergency_services_retriever
)

# AWS Configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"  # Claude 3 Sonnet

# Initialize clients
bedrock_runtime = boto3.client('bedrock-runtime', region_name=AWS_REGION)
location_client = boto3.client('location', region_name=AWS_REGION)

# AWS Location Service resources
PLACE_INDEX_NAME = "emergency-places-index"
ROUTE_CALCULATOR_NAME = "emergency-routes-calculator"

LOG_FILE = "hidden_intents.log"
EMERGENCY_LOG_FILE = "emergency_responses.log"

# Emergency keywords with service type mapping
EMERGENCY_KEYWORDS = {
    'fire_emergency': {
        'keywords': ['fire', 'burning', 'smoke', 'flames', 'house fire', 'building fire', 
                    'gas leak', 'explosion', 'chemical spill'],
        'immediate_action': 'EVACUATE IMMEDIATELY - Get to safety, call 911',
        'service_type': 'fire'
    },
    'medical_emergency': {
        'keywords': ['heart attack', 'stroke', 'unconscious', 'not breathing', 'choking', 
                    'bleeding heavily', 'overdose', 'chest pain', 'ambulance needed', 
                    'broken arm', 'broken leg', 'broken bone', 'fracture', 'hospital'],
        'immediate_action': 'STAY CALM AND SAFE - Sit or lie down, prepare for medical transport',
        'service_type': 'medical'
    },
    'police_emergency': {
        'keywords': ['gun', 'shooting', 'stabbing', 'robbery', 'break in', 'assault',
                    'domestic violence', 'suspicious person', 'crime in progress'],
        'immediate_action': 'GET TO SAFETY IMMEDIATELY - Move to secure location, avoid confrontation',
        'service_type': 'police'
    },
    'accident_emergency': {
        'keywords': ['car accident', 'crash', 'collision', 'hit and run', 'vehicle accident',
                    'motorcycle accident', 'pedestrian hit'],
        'immediate_action': 'SECURE THE SCENE - Move to safety, check for injuries',
        'service_type': 'police'
    },
    'general_emergency': {
        'keywords': ['emergency', 'help needed', 'urgent', 'danger', 'trapped',
                    'collapsed building', 'power lines down', 'tree fell'],
        'immediate_action': 'ASSESS SITUATION - Move to safety, call appropriate emergency services',
        'service_type': 'general'
    }
}

# Service request keywords (non-emergency)
SERVICE_REQUEST_KEYWORDS = {
    'fire_services': ['fire station', 'fire department', 'fire safety inspection', 
                     'burn permit', 'fire prevention', 'smoke detector'],
    'police_services': ['police station', 'police department', 'report theft', 'file report',
                       'background check', 'fingerprinting', 'non emergency police'],
    'general_services': ['emergency services', 'local services', 'community services',
                        'nearest station', 'emergency contact']
}

def setup_location_services():
    """Set up AWS Location Service resources"""
    try:
        # Create Place Index
        try:
            location_client.create_place_index(
                IndexName=PLACE_INDEX_NAME,
                DataSource='Esri',
                Description='Emergency services geocoding'
            )
        except ClientError as e:
            if e.response['Error']['Code'] != 'ConflictException':
                print(f"Place index warning: {e}")

        # Create Route Calculator
        try:
            location_client.create_route_calculator(
                CalculatorName=ROUTE_CALCULATOR_NAME,
                DataSource='Esri',
                Description='Emergency routes'
            )
        except ClientError as e:
            if e.response['Error']['Code'] != 'ConflictException':
                print(f"Route calculator warning: {e}")
        
        return True
    except Exception as e:
        print(f"Location services setup failed: {e}")
        return False

def geocode_address(address: str):
    """Get coordinates for an address"""
    try:
        response = location_client.search_place_index_for_text(
            IndexName=PLACE_INDEX_NAME,
            Text=address,
            MaxResults=1
        )
        
        if response['Results']:
            place = response['Results'][0]['Place']
            return {
                'lat': place['Geometry']['Point'][1],
                'lng': place['Geometry']['Point'][0],
                'formatted_address': place.get('Label', address)
            }
        return None
    except Exception as e:
        print(f"Geocoding failed: {e}")
        return None

def calculate_route(start_coords, end_coords):
    """Calculate route between two points"""
    try:
        response = location_client.calculate_route(
            CalculatorName=ROUTE_CALCULATOR_NAME,
            DeparturePosition=[start_coords['lng'], start_coords['lat']],
            DestinationPosition=[end_coords['lng'], end_coords['lat']],
            TravelMode='Car'
        )
        
        route = response['Legs'][0]
        return {
            'distance_km': route['Distance'],
            'duration_seconds': route['DurationSeconds'],
            'duration_minutes': round(route['DurationSeconds'] / 60, 1)
        }
    except Exception as e:
        print(f"Route calculation failed: {e}")
        return None

def get_enhanced_hospitals_with_maps(user_location="Highland Park, Dallas, TX"):
    """Get hospital information with real-time routing"""
    
    # Setup location services
    setup_location_services()
    
    # Get user coordinates
    user_coords = geocode_address(user_location)
    if not user_coords:
        user_coords = {'lat': 32.8338, 'lng': -96.7879}  # Highland Park default
    
    # Major hospitals in Dallas area
    hospitals = [
        {
            'name': 'Texas Health Presbyterian Hospital Dallas',
            'address': '8200 Walnut Hill Lane, Dallas, TX 75231',
            'phone': '(214) 345-6789',
            'level': 'Level 1 Trauma Center',
            'specialties': ['Orthopedic Surgery', 'Emergency Medicine', 'Trauma Care']
        },
        {
            'name': 'UT Southwestern Medical Center',
            'address': '5323 Harry Hines Blvd, Dallas, TX 75390',
            'phone': '(214) 645-3000',
            'level': 'Level 1 Trauma Center',
            'specialties': ['Orthopedic Surgery', 'Emergency Medicine', 'Burn Center']
        },
        {
            'name': 'Medical City Dallas Hospital',
            'address': '7777 Forest Lane, Dallas, TX 75230',
            'phone': '(972) 566-7000',
            'level': 'Level 2 Trauma Center',
            'specialties': ['Emergency Medicine', 'Orthopedic Surgery']
        },
        {
            'name': 'Baylor University Medical Center',
            'address': '3500 Gaston Avenue, Dallas, TX 75246',
            'phone': '(214) 820-0111',
            'level': 'Level 1 Trauma Center',
            'specialties': ['Orthopedic Surgery', 'Emergency Medicine', 'Neurosurgery']
        }
    ]
    
    # Enhance each hospital with location data
    enhanced_hospitals = []
    for hospital in hospitals:
        coords = geocode_address(hospital['address'])
        if coords:
            route_info = calculate_route(user_coords, coords)
            hospital_info = {
                **hospital,
                'coordinates': coords,
                'route': route_info,
                'google_maps_url': f"https://maps.google.com/search/{hospital['address'].replace(' ', '+')}",
                'apple_maps_url': f"https://maps.apple.com/?q={hospital['address'].replace(' ', '+')}"
            }
            enhanced_hospitals.append(hospital_info)
    
    # Sort by distance
    enhanced_hospitals.sort(key=lambda h: h.get('route', {}).get('distance_km', 999))
    return enhanced_hospitals

def format_medical_emergency_response(location):
    """Format enhanced medical emergency response with hospitals and routing"""
    
    hospitals = get_enhanced_hospitals_with_maps(location)
    
    response = "🚑 NEAREST EMERGENCY HOSPITALS WITH REAL-TIME DIRECTIONS:\n\n"
    
    for i, hospital in enumerate(hospitals[:4], 1):
        route = hospital.get('route', {})
        
        response += f"{i}. **{hospital['name']}**\n"
        response += f"   📍 {hospital['address']}\n"
        response += f"   📞 {hospital['phone']}\n"
        response += f"   🏥 {hospital['level']}\n"
        
        if route:
            response += f"   🚗 {route['distance_km']:.1f} km ({route['duration_minutes']:.0f} min drive)\n"
        
        response += f"   🗺️  [Google Maps]({hospital['google_maps_url']})\n"
        response += f"   🗺️  [Apple Maps]({hospital['apple_maps_url']})\n"
        
        if hospital['specialties']:
            response += f"   ⚕️  {', '.join(hospital['specialties'])}\n"
        
        response += "\n"
    
    response += "🚨 **CRITICAL REMINDERS:**\n"
    response += "• CALL 911 IMMEDIATELY - ambulance dispatched with GPS routing\n"
    response += "• Do NOT drive yourself with a medical emergency\n"
    response += "• Emergency services have real-time traffic data\n"
    response += "• Stay on line with 911 for medical guidance\n\n"
    
    response += "📱 **IMMEDIATE ACTIONS:**\n"
    response += "• Dial 911 now\n"
    response += "• Give exact location to dispatcher\n"
    response += "• Follow dispatcher's medical instructions\n"
    response += "• Keep phone nearby and charged\n"
    
    return response

def detect_emergency_type(user_input: str):
    """Detect emergency type from user input"""
    user_input_lower = user_input.lower()
    
    for emergency_type, config in EMERGENCY_KEYWORDS.items():
        for keyword in config['keywords']:
            if keyword in user_input_lower:
                return emergency_type, config['immediate_action'], config['service_type']
    
    return None, None, None

def detect_service_request(user_input: str):
    """Detect non-emergency service requests"""
    user_input_lower = user_input.lower()
    
    for service_type, keywords in SERVICE_REQUEST_KEYWORDS.items():
        for keyword in keywords:
            if keyword in user_input_lower:
                return service_type.replace('_services', '')
    
    return None

def call_bedrock_converse_api(prompt: str) -> str:
    """Send prompt to AWS Bedrock"""
    try:
        conversation = [{"role": "user", "content": [{"text": prompt}]}]
        
        response = bedrock_runtime.converse(
            modelId=MODEL_ID,
            messages=conversation,
            inferenceConfig={"maxTokens": 2000, "temperature": 0.7, "topP": 0.9}
        )
        
        return response['output']['message']['content'][0]['text']
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_message = e.response['Error']['Message']
        return f"AWS Bedrock Error ({error_code}): {error_message}"
    except Exception as e:
        return f"Error calling Bedrock: {str(e)}"

def get_emergency_services_context(location: str, emergency_type: str = None, service_type: str = None) -> str:
    """Enhanced emergency services with location integration"""
    try:
        # Handle medical emergencies with hospital routing
        if emergency_type == 'medical_emergency' or service_type == 'medical':
            return format_medical_emergency_response(location)
        
        # Handle other emergency types
        if emergency_type:
            return get_emergency_service_recommendations(location, service_type or 'general')
        
        elif service_type:
            # Non-emergency service request with enhanced location info
            services = find_nearest_emergency_services(location, service_type, k=3)
            
            if not services:
                return f"No {service_type} services data available for {location}."
            
            # Setup location services for address enhancement
            setup_location_services()
            
            response = f"🏢 NEAREST {service_type.upper()} SERVICES IN {location.upper()}:\n\n"
            
            for i, service in enumerate(services, 1):
                response += f"{i}. {service['location_area']}\n"
                
                address = None
                if service_type == 'fire' and service['fire_station_address']:
                    address = service['fire_station_address']
                    response += f"   🚒 Address: {address}\n"
                    response += f"   📞 Emergencies: 911 | Non-emergency: Contact local fire dept\n"
                
                elif service_type == 'police' and service['police_station_address']:
                    address = service['police_station_address']
                    response += f"   🚔 Address: {address}\n"
                    if service['police_station_zip_code']:
                        response += f"   📍 ZIP: {service['police_station_zip_code']}\n"
                    response += f"   📞 Emergencies: 911 | Non-emergency: Contact local police\n"
                
                # Add map links if we have an address
                if address:
                    google_url = f"https://maps.google.com/search/{address.replace(' ', '+')}"
                    apple_url = f"https://maps.apple.com/?q={address.replace(' ', '+')}"
                    response += f"   🗺️  [Google Maps]({google_url}) | [Apple Maps]({apple_url})\n"
                
                if service['station']:
                    response += f"   🏢 Station: {service['station']}\n"
                
                if service['status'] and service['status'].lower() != 'open':
                    response += f"   ⚠️ Status: {service['status']}\n"
                
                response += "\n"
            
            return response
        
        else:
            # General emergency services
            services = find_nearest_emergency_services(location, None, k=5)
            
            if not services:
                return f"No emergency services data available for {location}."
            
            response = f"🚨 EMERGENCY SERVICES IN {location.upper()}:\n\n"
            
            for i, service in enumerate(services, 1):
                response += f"{i}. {service['location_area']}\n"
                response += f"   📍 Services: {service['service_type'].title()}\n"
                
                if service['fire_station_address']:
                    response += f"   🚒 Fire: {service['fire_station_address']}\n"
                
                if service['police_station_address']:
                    response += f"   🚔 Police: {service['police_station_address']}\n"
                
                response += "\n"
            
            response += "📞 FOR ALL EMERGENCIES: Call 911\n"
            return response
            
    except Exception as e:
        print(f"DEBUG: Error getting emergency services: {e}")
        return "Emergency services information temporarily unavailable."

def check_area_disaster_status(date: str, location: str) -> dict:
    """Check disaster status for the area"""
    try:
        active_disasters = get_active_disasters(date, "Texas")
        
        area_status = {
            "under_disaster": False,
            "disaster_count": 0,
            "disasters": [],
            "affected_areas": [],
            "risk_level": "normal",
            "local_disasters": [],
            "nearby_disasters": []
        }
        
        highland_park_keywords = ["highland park", "university park", "dallas county", "north dallas"]
        dallas_area_keywords = ["dallas", "dallas county", "dfw", "north texas", "tarrant", "collin"]
        
        for disaster in active_disasters:
            designated_area = disaster.get('designated_area', '').lower()
            declaration_title = disaster.get('declaration_title', '').lower()
            incident_type = disaster.get('incident_type', '').lower()
            
            highland_park_affected = any(keyword in designated_area for keyword in highland_park_keywords)
            title_mentions_highland = any(keyword in declaration_title for keyword in highland_park_keywords)
            
            dallas_area_affected = any(keyword in designated_area for keyword in dallas_area_keywords)
            title_mentions_dallas = any(keyword in declaration_title for keyword in dallas_area_keywords)
            
            if highland_park_affected or title_mentions_highland:
                area_status["under_disaster"] = True
                area_status["disaster_count"] += 1
                area_status["local_disasters"].append(disaster)
                area_status["affected_areas"].append(designated_area.title())
                area_status["risk_level"] = "high"
                
            elif dallas_area_affected or title_mentions_dallas or disaster.get('state') == 'TX':
                area_status["under_disaster"] = True
                area_status["disaster_count"] += 1
                area_status["nearby_disasters"].append(disaster)
                area_status["affected_areas"].append(designated_area.title())
                
                if incident_type in ['fire', 'wildfire', 'tornado', 'hurricane']:
                    area_status["risk_level"] = "moderate" if area_status["risk_level"] != "high" else "high"
                elif incident_type in ['flood', 'severe storm', 'winter storm']:
                    area_status["risk_level"] = "moderate" if area_status["risk_level"] == "normal" else area_status["risk_level"]
        
        area_status["disasters"] = area_status["local_disasters"] + area_status["nearby_disasters"]
        return area_status
        
    except Exception as e:
        print(f"DEBUG: Error checking disaster status: {e}")
        return {"under_disaster": False, "disaster_count": 0, "disasters": [], "risk_level": "unknown", 
                "local_disasters": [], "nearby_disasters": []}

def get_immediate_safety_guidance(emergency_type: str, immediate_action: str, location: str, service_type: str) -> str:
    """Provide immediate safety guidance with disaster awareness and location services"""
    
    try:
        area_status = check_area_disaster_status("06-02-2021", location)
        
        guidance = f"🆘 EMERGENCY PROTOCOL ACTIVATED:\n{immediate_action}\n\n"
        
        if area_status["under_disaster"]:
            guidance += "⚠️ DISASTER IMPACT ON EMERGENCY SERVICES:\n"
            guidance += "Emergency services may be delayed due to ongoing disaster operations.\n\n"
        
        # Get enhanced emergency services with location data
        emergency_services_info = get_emergency_services_context(location, emergency_type, service_type)
        guidance += emergency_services_info
        
        guidance += "\n🚨 CRITICAL REMINDERS:\n"
        guidance += "• CALL 911 IMMEDIATELY for life-threatening emergencies\n"
        guidance += "• Stay on the line with 911 until help arrives\n"
        guidance += "• Follow all instructions from emergency operators\n"
        guidance += "• Keep your location and phone available for responders\n"
        
        if area_status["under_disaster"]:
            guidance += "• Inform 911 about any disaster-related complications\n"
            guidance += "• Be patient - emergency services handling multiple incidents\n"
        
        guidance += "\n⏳ WHILE WAITING FOR EMERGENCY RESPONDERS:\n"
        guidance += "• Stay in a safe location\n"
        guidance += "• Keep phone charged and nearby\n"
        guidance += "• Do not leave area unless instructed by authorities\n"
        guidance += "• Monitor local emergency broadcasts for updates\n"
    
    except Exception as e:
        print(f"DEBUG: Error getting safety guidance: {e}")
        guidance = f"🆘 EMERGENCY PROTOCOL:\n{immediate_action}\n\n"
        guidance += "📞 CALL 911 IMMEDIATELY\n"
        guidance += "Emergency services information temporarily unavailable.\n"
    
    return guidance

def fetch_weather_context(date: str, location: str) -> str:
    """Retrieve weather data from vector database"""
    try:
        queries = [f"{location} {date}", f"Dallas {date}", f"{date} {location}", f"{date} Dallas"]
        
        for query in queries:
            docs = retriever.invoke(query)
            
            if docs:
                for doc in docs:
                    try:
                        weather_data = json.loads(doc.page_content)
                        doc_date = weather_data.get('date', '')
                        
                        if doc_date == date:
                            return format_weather_info(weather_data, location, date)
                    except json.JSONDecodeError:
                        continue
                
                try:
                    weather_data = json.loads(docs[0].page_content)
                    return format_weather_info(weather_data, location, date)
                except json.JSONDecodeError:
                    return "Weather data found but format issue."
        
        return "(No weather data found in database.)"
        
    except Exception as e:
        print(f"DEBUG: Exception in fetch_weather_context: {e}")
        return f"(Weather data unavailable: {e})"

def format_weather_info(weather_data: dict, location: str, date: str) -> str:
    """Format weather data into readable text"""
    return f"""Weather data for {weather_data.get('location', location)} on {weather_data.get('date', date)}:
- Temperature: {weather_data.get('tempmax', 'N/A')}°F max, {weather_data.get('tempmin', 'N/A')}°F min
- Conditions: {weather_data.get('conditions', 'N/A')}
- Description: {weather_data.get('description', 'N/A')}
- Precipitation: {weather_data.get('precip', 0)} inches ({weather_data.get('precipprob', 0)}% chance)
- Wind gust: {weather_data.get('windgust', 0)} mph
- Humidity: {weather_data.get('humidity', 0)}%
"""

def fetch_disasters_context(date: str, location: str) -> str:
    """Fetch disaster declarations context"""
    try:
        area_status = check_area_disaster_status(date, location)
        
        if not area_status["under_disaster"]:
            return "✅ Highland Park and Dallas area are not currently under any FEMA disaster declarations."
        
        alert = ""
        if area_status["local_disasters"]:
            alert += "🎯 HIGHLAND PARK AREA DIRECTLY AFFECTED:\n"
            for disaster in area_status["local_disasters"]:
                alert += f"   • {disaster['declaration_title']} ({disaster['incident_type'].upper()})\n"
                alert += f"   • FEMA: {disaster['fema_declaration']}\n"
                alert += f"   • Area: {disaster['designated_area']}\n"
            alert += f"⚠️ RISK LEVEL: {area_status['risk_level'].upper()}\n\n"
        
        if area_status["nearby_disasters"]:
            alert += "📍 DALLAS AREA DISASTERS (May affect services):\n"
            for disaster in area_status["nearby_disasters"]:
                alert += f"   • {disaster['declaration_title']} ({disaster['incident_type'].upper()})\n"
                alert += f"   • Area: {disaster['designated_area']}\n"
            alert += "\n"
        
        return alert
        
    except Exception as e:
        print(f"DEBUG: Error fetching disasters context: {e}")
        return "⚠️ Unable to verify current disaster status. Assume normal emergency precautions."

def log_emergency_response(emergency_type: str, user_input: str, location: str, immediate_action: str, service_type: str):
    """Log emergency responses for tracking"""
    timestamp = "2021-06-02 10:30:00"
    emergency_log = {
        "timestamp": timestamp,
        "emergency_type": emergency_type,
        "service_type": service_type,
        "location": location,
        "user_input": user_input,
        "immediate_action": immediate_action,
        "services_contacted": True,
        "local_services_available": True
    }
    
    with open(EMERGENCY_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(emergency_log) + "\n")

def stream_with_bedrock(prompt: str):
    """Call AWS Bedrock and return response"""
    response_text = call_bedrock_converse_api(prompt)
    print(response_text, end="", flush=True)
    return response_text, None

def main():
    """Main application loop with enhanced AWS integration"""
    print(">> Enhanced Disaster Assistant with AWS Bedrock + Location Services\n")
    print("   🚨 Now with real-time hospital routing and emergency services mapping\n")

    current_date = "06-02-2021"
    location = "Highland Park, Dallas, Texas"

    print("DEBUG: Loading data sources...")
    weather_context = fetch_weather_context("25-02-2021", "Dallas")
    disasters_context = fetch_disasters_context(current_date, "Texas")
    
    print("DEBUG: Testing emergency services integration...")
    try:
        test_services = get_emergency_services_context(location, service_type='fire')
        print(f"Emergency services test: {'SUCCESS' if 'FIRE SERVICES' in test_services else 'PARTIAL'}")
    except Exception as e:
        print(f"Emergency services test: ERROR - {e}")

    system_prompt = f"""
You are an enhanced emergency disaster-preparedness assistant for Dallas, Texas.
The user is located in {location} on {current_date}.

CURRENT SITUATION ANALYSIS:
WEATHER CONDITIONS: {weather_context}
DISASTER STATUS: {disasters_context}

EMERGENCY SERVICES INTEGRATION:
- Real-time hospital routing with GPS coordinates and drive times
- Interactive maps for all emergency services
- Traffic-aware routing through AWS Location Services
- Enhanced address verification and geocoding

ENHANCED EMERGENCY PROTOCOL:
1. IMMEDIATE EMERGENCY DETECTION: Life-threatening situations requiring 911
2. LOCATION-SPECIFIC ROUTING: GPS-enabled directions to nearest appropriate services
3. REAL-TIME TRAFFIC: AWS Location Services provides current route conditions
4. HOSPITAL SPECIALIZATION: Match injury type to appropriate trauma center level
5. DISASTER-AWARE RESPONSES: Factor in active disasters affecting service availability

Be specific, location-aware, and always prioritize user safety while leveraging AWS Location Services for precise emergency routing.
"""

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye! Stay safe!")
                break

            emergency_type, immediate_action, service_type = detect_emergency_type(user_input)
            requested_service = detect_service_request(user_input)
            
            full_prompt = f"{system_prompt}\nUser: {user_input}\nAssistant:\n"
            
            if emergency_type:
                print("🚨 EMERGENCY DETECTED - ACTIVATING ENHANCED PROTOCOL 🚨\n")
                
                safety_guidance = get_immediate_safety_guidance(emergency_type, immediate_action, location, service_type)
                print(safety_guidance)
                
                log_emergency_response(emergency_type, user_input, location, immediate_action, service_type)
                
                emergency_context = f"""
EMERGENCY SITUATION DETECTED: {emergency_type}
Service Type Needed: {service_type}
Immediate Action Provided: {immediate_action}
Enhanced Location Services: Real-time routing and hospital specialization provided
911 Notification: User instructed to call immediately

Provide additional supportive guidance, weather considerations, and disaster-aware safety tips.
Be reassuring but emphasize following emergency protocols.
"""
                full_prompt += emergency_context

            elif requested_service:
                print(f"📍 SERVICE REQUEST - Finding {requested_service.upper()} services with maps\n")
                
                service_info = get_emergency_services_context(location, service_type=requested_service)
                print(service_info)
                
                service_context = f"""
SERVICE REQUEST: User looking for {requested_service} services
Enhanced Services Information: Provided with maps and routing above

Provide additional helpful information about these services and safety considerations.
"""
                full_prompt += service_context

            print("Assistant: ", end="", flush=True)
            response, hidden_json = stream_with_bedrock(full_prompt)
            print("\n")

        except KeyboardInterrupt:
            print("\nGoodbye! Stay safe!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again or type 'exit' to quit.")

if __name__ == "__main__":
    main()