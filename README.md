# DPDP Act Simulation Framework

LLM-based simulation framework for generating stakeholder responses to interview questions about the DPDP Act and data privacy in EdTech.

## Directory Structure

```
Law_experiments/
├── personas/           # Persona definitions organized by stakeholder
│   ├── parents/
│   ├── students/
│   ├── product_managers/
│   └── ceos/
├── questions/          # Question sets for each stakeholder type
├── context/            # DPDP Act context document
├── scripts/            # Simulation scripts
├── output/             # Generated results (CSV)
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have enough disk space for the model (~15GB for the 8B model)

## Usage

Run the simulation:
```bash
cd scripts
python simulate.py
```

The script will:
1. Load the DPDP context from `context/dpdp_context.txt`
2. Load the LLM model (`socratesft/socrates-llama3-8b-dpo`)
3. For each stakeholder type:
   - Load questions from `questions/<stakeholder>.json`
   - For each persona in `personas/<stakeholder>/`:
     - Ask each question sequentially
     - Collect responses
4. Save results to `output/results_<timestamp>.csv`

## Output Format

Results are saved as CSV with columns:
- `stakeholder`: Type of stakeholder (parents, students, product_managers, ceos)
- `persona`: Name of the persona file
- `question_number`: Sequential question number
- `question`: The actual question asked
- `response`: LLM-generated response from the persona

## Adding New Personas

1. Create a new `.txt` file in the appropriate stakeholder folder
2. Include: background, attitudes, and response style
3. The simulation will automatically pick up new persona files

## Adding New Questions

Edit the JSON file for the stakeholder type in `questions/`:
```json
{
  "questions": [
    "Your question here?",
    "Another question?"
  ]
}
```

## Model

Uses `socratesft/socrates-llama3-8b-dpo` from HuggingFace. The model is loaded locally via transformers.

## Requirements

- Python 3.8+
- GPU recommended (CUDA) for faster inference
- ~16GB RAM minimum (32GB recommended)
- ~20GB free disk space for model cache
