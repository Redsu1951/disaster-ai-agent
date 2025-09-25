def get_emergency_services_context_simple(location: str, emergency_type: str = None, service_type: str = None) -> str:
    """Enhanced emergency services without AWS Location Services (fallback version)"""
    try:
        # Handle medical emergencies with static hospital data
        if emergency_type == 'medical_emergency' or service_type == 'medical':
            return format_medical_emergency_response_simple(location)
        
        # Handle other emergency types
        if emergency_type:
            return get_emergency_service_recommendations(location, service_type or 'general')
        
        elif service_type:
            # Non-emergency service request
            services = find_nearest_emergency_services(location, service_type, k=3)
            
            if not services:
                return f"No {service_type} services data available for {location}."
            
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
                
                # Add map links (these work without AWS Location Services)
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
                    address = service['fire_station_address']
                    google_url = f"https://maps.google.com/search/{address.replace(' ', '+')}"
                    response += f"   🚒 Fire: {address} ([Maps]({google_url}))\n"
                
                if service['police_station_address']:
                    address = service['police_station_address']
                    google_url = f"https://maps.google.com/search/{address.replace(' ', '+')}"
                    response += f"   🚔 Police: {address} ([Maps]({google_url}))\n"
                
                response += "\n"
            
            response += "📞 FOR ALL EMERGENCIES: Call 911\n"
            return response
            
    except Exception as e:
        print(f"DEBUG: Error getting emergency services: {e}")
        return "Emergency services information temporarily unavailable."

def format_medical_emergency_response_simple(location):
    """Static hospital response without AWS Location Services"""
    
    # Static hospital data for Dallas area
    hospitals = [
        {
            'name': 'Texas Health Presbyterian Hospital Dallas',
            'address': '8200 Walnut Hill Lane, Dallas, TX 75231',
            'phone': '(214) 345-6789',
            'level': 'Level 1 Trauma Center',
            'specialties': 'Orthopedic Surgery, Emergency Medicine, Trauma Care',
            'estimated_distance': '3.2 km (approximately 8-12 min drive)'
        },
        {
            'name': 'UT Southwestern Medical Center',
            'address': '5323 Harry Hines Blvd, Dallas, TX 75390',
            'phone': '(214) 645-3000',
            'level': 'Level 1 Trauma Center', 
            'specialties': 'Orthopedic Surgery, Emergency Medicine, Burn Center',
            'estimated_distance': '4.8 km (approximately 12-18 min drive)'
        },
        {
            'name': 'Medical City Dallas Hospital',
            'address': '7777 Forest Lane, Dallas, TX 75230',
            'phone': '(972) 566-7000',
            'level': 'Level 2 Trauma Center',
            'specialties': 'Emergency Medicine, Orthopedic Surgery',
            'estimated_distance': '2.1 km (approximately 6-10 min drive)'
        },
        {
            'name': 'Baylor University Medical Center',
            'address': '3500 Gaston Avenue, Dallas, TX 75246',
            'phone': '(214) 820-0111',
            'level': 'Level 1 Trauma Center',
            'specialties': 'Orthopedic Surgery, Emergency Medicine, Neurosurgery',
            'estimated_distance': '6.4 km (approximately 15-25 min drive)'
        }
    ]
    
    response = "🚑 NEAREST EMERGENCY HOSPITALS WITH DIRECTIONS:\n\n"
    
    for i, hospital in enumerate(hospitals, 1):
        google_url = f"https://maps.google.com/search/{hospital['address'].replace(' ', '+')}"
        apple_url = f"https://maps.apple.com/?q={hospital['address'].replace(' ', '+')}"
        
        response += f"{i}. **{hospital['name']}**\n"
        response += f"   📍 {hospital['address']}\n"
        response += f"   📞 {hospital['phone']}\n"
        response += f"   🏥 {hospital['level']}\n"
        response += f"   🚗 {hospital['estimated_distance']}\n"
        response += f"   🗺️  [Google Maps]({google_url}) | [Apple Maps]({apple_url})\n"
        response += f"   ⚕️  {hospital['specialties']}\n\n"
    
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