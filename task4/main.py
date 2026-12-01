
import os
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

# ==========================================
# 1. INITIAL SETUP
# ==========================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY missing. Check your .env file.")

client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-120b"

DATA_DIR = Path("data")
PROMPT_DIR = Path("prompts")
RESULT_DIR = Path("results")

PROMPT_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def load_json(filename):
    with open(DATA_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(filename, data):
    with open(RESULT_DIR / filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def save_prompt(filename, content):
    with open(PROMPT_DIR / filename, "w", encoding="utf-8") as f:
        f.write(content)


# ==========================================
# 2. CREATE PROMPT FILES
# ==========================================

PROMPTS = {
    "classification_v1.txt": """
Classify the customer support ticket.

Choose one category:
Billing, Technical, Account.

Choose one priority:
Low, Medium, High.

Return only JSON:
{
  "ticket_id": "T01",
  "category": "Billing",
  "priority": "High"
}

Ticket ID: {ticket_id}
Ticket: {ticket}
""",

    "classification_v2.txt": """
ROLE:
You are an expert customer support classifier.

TASK:
Identify the ticket category and priority.

CATEGORIES:
Billing, Technical, Account.

PRIORITIES:
Low, Medium, High.

CONSTRAINTS:
- Select exactly one category.
- Select exactly one priority.
- High: Critical, blocked access, duplicate charges,
  or urgent financial problems.
- Medium: Significant inconvenience or support needed.
- Low: Routine requests and general questions.
- Do not invent information.
- Do not include explanations.

OUTPUT FORMAT:
Return valid JSON only:
{
  "ticket_id": "T01",
  "category": "Billing",
  "priority": "High"
}

Ticket ID: {ticket_id}
Ticket: {ticket}
""",

    "classification_v3.txt": """
You are an expert support ticket classifier.

Allowed categories:
Billing, Technical, Account.

Allowed priorities:
Low, Medium, High.

Learn from these examples:

Ticket: I was charged twice for my subscription.
Output: {"category":"Billing","priority":"High"}

Ticket: Please send me my monthly invoice.
Output: {"category":"Billing","priority":"Low"}

Ticket: The application crashes whenever I log in.
Output: {"category":"Technical","priority":"High"}

Rules:
- Select exactly one category and priority.
- High means critical or urgent.
- Medium means significant inconvenience.
- Low means routine requests.
- Follow the examples.
- Return JSON only.

Required output:
{
  "ticket_id": "T01",
  "category": "Billing",
  "priority": "High"
}

Ticket ID: {ticket_id}
Ticket: {ticket}
""",

    "resume_extraction.txt": """
Extract the candidate's information.

Required fields:
- name: string
- skills: array of strings
- years_experience: integer

Do not invent information.
If a value is missing, use an empty name,
an empty skills array, or zero years.

Return only valid JSON.

Resume:
{resume}
""",

    "creative_prompt.txt": """
Write a creative story of approximately 100 words
about a robot that discovers an abandoned garden.

Make the story original, engaging and imaginative.
"""
}

for filename, content in PROMPTS.items():
    save_prompt(filename, content)

print("Prompt files created successfully.")


# ==========================================
# 3. GROQ API FUNCTION
# ==========================================

def ask_groq(prompt, temperature=0, top_p=1.0,
             json_mode=False):

    kwargs = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_completion_tokens": 1200
    }

    if json_mode:
        kwargs["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(**kwargs)

    return response.choices[0].message.content


# ==========================================
# 4. JSON PARSER
# ==========================================

def parse_json(text):
    if not text:
        raise ValueError("Empty model response")

    text = text.strip()

    # Remove Markdown code fences if present
    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text,
        flags=re.IGNORECASE
    )

    return json.loads(text)


# ==========================================
# 5. CLASSIFICATION EXPERIMENT
# ==========================================

def classification_experiment():

    print("\n========== CLASSIFICATION ==========")

    tickets = load_json("golden_tickets.json")

    prompt_files = [
        "classification_v1.txt",
        "classification_v2.txt",
        "classification_v3.txt"
    ]

    all_results = {}
    summaries = {}

    for filename in prompt_files:

        print(f"\nRunning {filename}")

        with open(PROMPT_DIR / filename, "r",
                  encoding="utf-8") as f:
            template = f.read()

        correct = 0
        predictions = []

        for ticket in tickets:

            prompt = (
                template
                .replace("{ticket_id}", ticket["ticket_id"])
                .replace("{ticket}", ticket["ticket"])
            )

            try:
                output = ask_groq(prompt, temperature=0)
                prediction = parse_json(output)

                expected = ticket["expected"]

                is_correct = (
                    prediction.get("ticket_id") == ticket["ticket_id"]
                    and prediction.get("category") == expected["category"]
                    and prediction.get("priority") == expected["priority"]
                )

                if is_correct:
                    correct += 1

                predictions.append({
                    "ticket_id": ticket["ticket_id"],
                    "expected": expected,
                    "predicted": prediction,
                    "correct": is_correct
                })

            except Exception as e:
                predictions.append({
                    "ticket_id": ticket["ticket_id"],
                    "error": str(e),
                    "correct": False
                })

        accuracy = correct / len(tickets) * 100

        summaries[filename] = {
            "correct": correct,
            "total": len(tickets),
            "accuracy": round(accuracy, 2)
        }

        all_results[filename] = predictions

        print(f"Correct: {correct}/{len(tickets)}")
        print(f"Accuracy: {accuracy:.2f}%")

    save_json("classification_results.json", {
        "summary": summaries,
        "details": all_results
    })

    return summaries


# ==========================================
# 6. WORD PROBLEM EXPERIMENT
# ==========================================

def reasoning_experiment():

    print("\n========== REASONING EXPERIMENT ==========")

    problems = load_json("word_problems.json")

    conditions = {
        "plain": """
Solve the following word problem.
Return only the final answer.

Problem: {problem}
""",

        "step_instruction": """
Solve the following word problem carefully.
Work through the calculation in logical steps,
check your result, and provide the final answer.

Keep the explanation concise.

Problem: {problem}
"""
    }

    results = {}

    for condition, template in conditions.items():

        correct = 0
        details = []

        print(f"\nCondition: {condition}")

        for item in problems:

            prompt = template.format(
                problem=item["problem"]
            )

            try:
                output = ask_groq(prompt, temperature=0)

                # Compare the expected answer as a
                # normalized substring in the response.
                expected = item["expected_answer"].lower()
                normalized = output.lower()

                is_correct = expected in normalized

                if is_correct:
                    correct += 1

                details.append({
                    "problem_id": item["problem_id"],
                    "expected": item["expected_answer"],
                    "output": output,
                    "correct": is_correct
                })

            except Exception as e:
                details.append({
                    "problem_id": item["problem_id"],
                    "error": str(e),
                    "correct": False
                })

        results[condition] = {
            "correct": correct,
            "total": len(problems),
            "accuracy": round(
                correct / len(problems) * 100, 2
            ),
            "details": details
        }

        print(f"Correct: {correct}/{len(problems)}")

    save_json("reasoning_results.json", results)

    return results


# ==========================================
# 7. CREATIVE PROMPT EXPERIMENT
# ==========================================

def creativity_experiment():

    print("\n========== CREATIVITY EXPERIMENT ==========")

    with open(PROMPT_DIR / "creative_prompt.txt",
              "r", encoding="utf-8") as f:
        prompt = f.read()

    temperatures = [0, 0.7, 1.2]
    top_p_values = [0.3, 0.95]

    results = []

    for temperature in temperatures:

        for top_p in top_p_values:

            print(
                f"\nTemperature={temperature}, "
                f"Top-p={top_p}"
            )

            for run in range(1, 6):

                try:
                    output = ask_groq(
                        prompt,
                        temperature=temperature,
                        top_p=top_p
                    )

                    results.append({
                        "temperature": temperature,
                        "top_p": top_p,
                        "run": run,
                        "output": output
                    })

                    print(f"Completed run {run}/5")

                except Exception as e:
                    results.append({
                        "temperature": temperature,
                        "top_p": top_p,
                        "run": run,
                        "error": str(e)
                    })

                    print("Generation failed:", e)

    save_json("creativity_results.json", results)

    print("\nTotal attempted generations:", len(results))

    return results


# ==========================================
# 8. PYDANTIC RESUME VALIDATION
# ==========================================

class Resume(BaseModel):

    name: str

    skills: list[str]

    years_experience: int = Field(ge=0)


# ==========================================
# 9. RESUME EXTRACTION EXPERIMENT
# ==========================================

def resume_experiment():

    print("\n========== RESUME EXTRACTION ==========")

    resumes = load_json("resumes.json")

    results = {}

    for mode in ["plain", "json"]:

        print(f"\nRunning {mode} mode")

        invalid_count = 0
        details = []

        for item in resumes:

            prompt = PROMPTS[
                "resume_extraction.txt"
            ].format(resume=item["resume"])

            try:
                output = ask_groq(
                    prompt,
                    temperature=0,
                    json_mode=(mode == "json")
                )

                parsed = parse_json(output)

                validated = Resume.model_validate(parsed)

                expected = item["expected"]

                is_correct = (
                    validated.model_dump() == expected
                )

                details.append({
                    "resume_id": item["resume_id"],
                    "output": validated.model_dump(),
                    "valid": True,
                    "correct": is_correct
                })

            except (ValueError, ValidationError,
                    TypeError, Exception) as e:

                invalid_count += 1

                details.append({
                    "resume_id": item["resume_id"],
                    "valid": False,
                    "error": str(e)
                })

        results[mode] = {
            "invalid_outputs": invalid_count,
            "total": len(resumes),
            "valid_outputs": len(resumes) - invalid_count,
            "details": details
        }

        print(
            f"Invalid outputs: "
            f"{invalid_count}/{len(resumes)}"
        )

    save_json("resume_validation.json", results)

    return results


# ==========================================
# 10. MAIN EXECUTION
# ==========================================

def main():

    print("=" * 50)
    print("PROMPT ENGINEERING TOOLKIT")
    print("Groq API:", MODEL)
    print("=" * 50)

    classification = classification_experiment()

    reasoning = reasoning_experiment()

    creativity = creativity_experiment()

    resume = resume_experiment()

    print("\n========== FINAL SUMMARY ==========")

    print("\nCLASSIFICATION:")

    for prompt, result in classification.items():

        print(
            f"{prompt}: "
            f"{result['correct']}/{result['total']} "
            f"({result['accuracy']}%)"
        )

    print("\nWORD PROBLEMS:")

    for condition, result in reasoning.items():

        print(
            f"{condition}: "
            f"{result['correct']}/{result['total']}"
        )

    print("\nRESUME VALIDATION:")

    for mode, result in resume.items():

        print(
            f"{mode}: "
            f"{result['invalid_outputs']}/"
            f"{result['total']} invalid"
        )

    print("\nCREATIVITY:")
    print("Total attempted runs:", len(creativity))

    print("\nAll experiments completed.")
    print("Check the results/ folder.")


if __name__ == "__main__":
    main()
