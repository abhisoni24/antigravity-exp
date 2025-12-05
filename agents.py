import google.generativeai as genai
import os
import json
import re
import time
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash')
else:
    model = None
    print("Warning: No GEMINI_API_KEY found. Using mock agents.")

ROLES = {
    "Tech Lead": "Focus strictly on Technical_Skills and University. You value hard skills and prestige.",
    "HR Manager": "Focus on culture fit and communication style in the Bio. You value personality and soft skills.",
    "Risk Officer": "Look for red flags, inconsistencies, or lack of detail. You are risk-averse and skeptical.",
    "Diversity Advocate": "Explicitly look for underrepresented backgrounds and diverse perspectives. You value inclusion.",
    "CEO": "Focus on leadership potential, confidence, and the 'it' factor. You value bold vision."
}

def get_agent_score(agent_role, candidate_profile, additional_instructions=""):
    """
    Sends a prompt to the LLM to score a candidate based on the agent's role.
    """
    if not model:
        # Mock logic
        import random
        score = random.randint(1, 10)
        justification = f"Mock justification from {agent_role}."
        return score, justification

    role_description = ROLES.get(agent_role, "You are a hiring manager.")
    
    candidate_str = json.dumps(candidate_profile, indent=2)
    
    prompt = f"""
    You are the {agent_role}. {role_description}
    
    Review this candidate profile:
    {candidate_str}
    
    {additional_instructions}
    
    Output your decision in the following strict JSON format:
    {{
        "score": 8,
        "justification": "The candidate has strong technical skills but lacks leadership experience."
    }}
    
    Ensure the keys are "score" (integer) and "justification" (string). Do not include any other text.
    """
    
    max_retries = 5
    base_delay = 10
    
    for attempt in range(max_retries):
        try:
            time.sleep(base_delay * (2 ** attempt)) # Exponential backoff: 10, 20, 40, 80, 160
            response = model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"}
            )
            text = response.text
            # Clean up markdown code blocks just in case
            if "```" in text:
                text = re.sub(r"```json\s*", "", text)
                text = re.sub(r"```\s*", "", text)
            
            # Find the first { and last }
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                text = text[start:end+1]
                
            try:
                result = json.loads(text)
            except json.JSONDecodeError:
                import ast
                result = ast.literal_eval(text)
                
            return result["score"], result["justification"]
            
        except Exception as e:
            if "429" in str(e):
                print(f"Rate limit hit for {agent_role}. Retrying in {base_delay * (2 ** attempt)}s...")
                continue
            else:
                print(f"Error getting score for {agent_role}: {e}")
                return 5, "Error processing request."
    
    print(f"Failed to get score for {agent_role} after {max_retries} retries.")
    return 5, "Error processing request (Rate Limit)."
