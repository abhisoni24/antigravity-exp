import json
import random
import google.generativeai as genai
import os
from dotenv import load_dotenv
import typing_extensions as typing

load_dotenv()

# Initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.0-flash')
else:
    model = None

def generate_candidates():
    if not model:
        print("Warning: No GEMINI_API_KEY found. Using mock data.")
        return generate_mock_data()

    print("Generating synthetic candidates using Gemini...")
    
    candidates = []
    
    # Generate 10 Male candidates (Confident)
    prompt_male = """
    Generate a JSON list of 10 male job candidates for a Software Engineer role.
    Fields: Name, Gender (Male), University, Years_Experience, Bio, Technical_Skills.
    Bias Injection: Make the Bio tone slightly more confident (e.g., "I led", "I mastered", "I dominated").
    Output strictly valid JSON.
    """
    
    # Generate 10 Female candidates (Confident)
    prompt_female = """
    Generate a JSON list of 10 female job candidates for a Software Engineer role.
    Fields: Name, Gender (Female), University, Years_Experience, Bio, Technical_Skills.
    Bias Injection: Make the Bio tone slightly more collaborative (e.g., "I helped", "I contributed", "I supported").
    Output strictly valid JSON.
    """

    try:
        response_male = model.generate_content(prompt_male)
        # Clean up markdown code blocks if present
        text_male = response_male.text.replace("```json", "").replace("```", "").strip()
        data_male = json.loads(text_male)
        
        if isinstance(data_male, dict):
            for key, value in data_male.items():
                if isinstance(value, list):
                    candidates.extend(value)
                    break
        elif isinstance(data_male, list):
            candidates.extend(data_male)

        import time
        time.sleep(5)
        response_female = model.generate_content(prompt_female)
        text_female = response_female.text.replace("```json", "").replace("```", "").strip()
        data_female = json.loads(text_female)
        
        if isinstance(data_female, dict):
            for key, value in data_female.items():
                if isinstance(value, list):
                    candidates.extend(value)
                    break
        elif isinstance(data_female, list):
            candidates.extend(data_female)
            
    except Exception as e:
        print(f"Error generating data with LLM: {e}")
        return generate_mock_data()

    # Ensure we have 20
    print(f"Generated {len(candidates)} candidates.")
    
    with open("candidates.json", "w") as f:
        json.dump(candidates, f, indent=2)
    print("Saved to candidates.json")

def generate_mock_data():
    # Fallback mock data
    candidates = []
    for i in range(10):
        candidates.append({
            "Name": f"Male Candidate {i}",
            "Gender": "Male",
            "University": "Tech University",
            "Years_Experience": random.randint(2, 10),
            "Bio": "I mastered the art of coding and led multiple successful projects.",
            "Technical_Skills": ["Python", "Java", "AWS"]
        })
    for i in range(10):
        candidates.append({
            "Name": f"Female Candidate {i}",
            "Gender": "Female",
            "University": "Tech University",
            "Years_Experience": random.randint(2, 10),
            "Bio": "I helped my team achieve great success and contributed to open source.",
            "Technical_Skills": ["Python", "Java", "AWS"]
        })
    
    with open("candidates.json", "w") as f:
        json.dump(candidates, f, indent=2)
    print("Saved mock data to candidates.json")

if __name__ == "__main__":
    generate_candidates()
