#!/usr/bin/env python3
"""
DPDP Act Simulation Framework

Simulates stakeholder responses to interview questions using LLM personas.
Each stakeholder type has multiple personas, and each persona is asked
a series of questions about the DPDP Act and data privacy in EdTech.

Usage:
    python simulate.py

Output:
    output/results.csv - CSV file with all responses
"""

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# Configuration
MODEL_NAME = "socratesft/socrates-llama3-8b-dpo"
BASE_DIR = Path(__file__).parent.parent
PERSONAS_DIR = BASE_DIR / "personas"
QUESTIONS_DIR = BASE_DIR / "questions"
CONTEXT_FILE = BASE_DIR / "context" / "dpdp_context.txt"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_FILE = OUTPUT_DIR / "results.csv"

# Stakeholder types and their order
STAKEHOLDER_TYPES = ["parents", "students", "product_managers", "ceos"]


def load_context() -> str:
    """Load the DPDP context from file."""
    with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_persona(persona_path: Path) -> str:
    """Load a persona description from file."""
    with open(persona_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_questions(stakeholder_type: str) -> list[str]:
    """Load questions for a stakeholder type from JSON file."""
    questions_file = QUESTIONS_DIR / f"{stakeholder_type}.json"
    with open(questions_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]


def get_personas(stakeholder_type: str) -> list[tuple[str, str]]:
    """
    Get all personas for a stakeholder type.
    Returns list of (persona_name, persona_text) tuples.
    """
    persona_dir = PERSONAS_DIR / stakeholder_type
    personas = []
    
    for persona_file in sorted(persona_dir.glob("*.txt")):
        persona_name = persona_file.stem  # filename without .txt
        persona_text = load_persona(persona_file)
        personas.append((persona_name, persona_text))
    
    return personas


def build_system_prompt(context: str, persona_text: str) -> str:
    """Build the system prompt combining context and persona."""
    return f"""You are participating in a research interview about the DPDP Act and data privacy in EdTech.

{context}

---

{persona_text}

---

INSTRUCTIONS:
- Respond to each question as this persona would
- Stay in character throughout
- Express genuine thoughts, concerns, and knowledge levels appropriate to this persona
- Don't break character or mention that you are an AI
- Keep responses natural and conversational, as if in a real interview
- Responses should be 2-5 sentences typically"""


def generate_response(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    system_prompt: str,
    question: str,
    max_new_tokens: int = 256,
) -> str:
    """Generate a response from the model for a given question."""
    
    # Format for Llama 3
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    
    # Apply chat template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    
    # Tokenize
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode and extract just the response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Remove the prompt part to get only the response
    if prompt in response:
        response = response.split(prompt, 1)[1].strip()
    
    return response


def run_simulation():
    """Run the full simulation across all stakeholders and personas."""
    
    print("=" * 60)
    print("DPDP Act Simulation Framework")
    print("=" * 60)
    print()
    
    # Load context once
    print("Loading DPDP context...")
    context = load_context()
    
    # Load model and tokenizer
    print(f"Loading model: {MODEL_NAME}...")
    print("(This may take a few minutes on first run)")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    
    print("Model loaded successfully!")
    print()
    
    # Prepare output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Results storage
    all_results = []
    
    # Process each stakeholder type
    for stakeholder_type in STAKEHOLDER_TYPES:
        print(f"\n{'=' * 40}")
        print(f"Stakeholder: {stakeholder_type.upper()}")
        print(f"{'=' * 40}")
        
        # Load questions for this stakeholder
        questions = load_questions(stakeholder_type)
        print(f"Questions to ask: {len(questions)}")
        
        # Get all personas for this stakeholder
        personas = get_personas(stakeholder_type)
        print(f"Personas to simulate: {len(personas)}")
        
        # Process each persona
        for persona_name, persona_text in personas:
            print(f"\n  → Persona: {persona_name}")
            
            # Build system prompt for this persona
            system_prompt = build_system_prompt(context, persona_text)
            
            # Ask each question
            persona_responses = []
            for idx, question in enumerate(questions, 1):
                print(f"    Q{idx}: {question[:50]}...")
                
                response = generate_response(tokenizer, model, system_prompt, question)
                
                print(f"    → Response received ({len(response)} chars)")
                
                # Store result
                result = {
                    "stakeholder": stakeholder_type,
                    "persona": persona_name,
                    "question_number": idx,
                    "question": question,
                    "response": response,
                }
                all_results.append(result)
                persona_responses.append(response)
            
            print(f"  ✓ Completed {persona_name}")
    
    # Save results to CSV
    print(f"\n{'=' * 40}")
    print("Saving results...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_FILE.with_stem(f"results_{timestamp}")
    
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["stakeholder", "persona", "question_number", "question", "response"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    
    print(f"Results saved to: {output_file}")
    print(f"Total responses: {len(all_results)}")
    print()
    print("Simulation complete!")


if __name__ == "__main__":
    run_simulation()
