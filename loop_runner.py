import os
import subprocess
import json
import sys
import re
import ollama

MODEL = "qwen2.5:0.5b"
MAX_ITERATIONS = 10
TEMPERATURE = 0.2

def read_file(filepath):
    try:
        with open(filepath, "r") as f:
            return f.read()
    except FileNotFoundError:
        return ""

def write_file(filepath, content):
    with open(filepath, "w") as f:
        f.write(content)

def append_file(filepath, content):
    with open(filepath, "a") as f:
        f.write(content + "\n")

def run_tests():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("project")
    res = subprocess.run(
        ["pytest", "project/test_math_utils.py", "-q", "--tb=short"],
        capture_output=True, text=True, env=env
    )
    return res.returncode == 0, res.stdout

def call_model(prompt, system="You are an expert software engineer."):
    print(f"[Ollama] Calling {MODEL}...")
    try:
        response = ollama.chat(model=MODEL, messages=[
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': prompt}
        ], options={'temperature': TEMPERATURE})
        content = response['message']['content']
        print(f"[Ollama] Received {len(content)} chars.")
        return content
    except Exception as e:
        print(f"[Ollama] Error: {e}")
        return ""

def get_memory():
    summary = read_file("memory/summary.txt")
    changelog = read_file("memory/changelog.md")
    lines = changelog.split("\n")
    recent_changelog = "\n".join(lines[-20:]) if len(lines) > 20 else changelog
    return f"MEMORY SUMMARY:\n{summary}\n\nRECENT CHANGELOG:\n{recent_changelog}"

def update_memory(iteration, changes, test_output):
    log_entry = f"## Iteration {iteration}\nChanges: {changes}\nTest Output snippet: {test_output[:200]}...\n"
    append_file("memory/changelog.md", log_entry)

    full_changelog = read_file("memory/changelog.md")
    prompt = f"Summarize the following project history in 1-3 sentences. Focus on what is currently working and what is failing.\n\n{full_changelog}"
    summary = call_model(prompt, system="You are a concise technical summarizer.")
    write_file("memory/summary.txt", summary)

def extract_python_blocks(text):
    # Regex to find text between ```python and ``` or ``` and ```
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if not blocks:
        # Fallback if no markdown blocks
        return []
    return [b.strip() for b in blocks]

def extract_json(text):
    match = re.search(r"```json(.*?)```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except:
            pass
    return {"changes": "Unknown changes made"}

def run_loop():
    print(f"Starting iteration loop for max {MAX_ITERATIONS} iterations.")
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n================ Iteration {iteration} ================")

        math_code = read_file("project/math_utils.py")
        test_code = read_file("project/test_math_utils.py")
        memory = get_memory()

        passed, test_output = run_tests()
        print(f"Current tests passed: {passed}")

        if passed and iteration > 1:
            print("Tests are passing! Loop successful.")
            break

        critic_plan = ""
        if iteration > 1:
            print("-> Critic Phase")
            critic_prompt = f"""We have failing tests. Analyze the test output and the current code, then provide a plan to fix it.

{memory}

CURRENT math_utils.py:
```python
{math_code}
```

CURRENT test_math_utils.py:
```python
{test_code}
```

TEST OUTPUT:
{test_output}

Provide a short list of bugs/gaps and an actionable plan to fix them."""
            critic_plan = call_model(critic_prompt, system="You are an expert code CRITIC and PLANNER. Be concise and actionable.")
            print(f"Critic Plan: {critic_plan[:100]}...")

        print("-> Builder Phase")
        builder_prompt = f"""Task: Implement safe_divide, factorial, and is_prime in math_utils.py with full test coverage in test_math_utils.py.

{memory}

{('CRITIC PLAN:\n' + critic_plan) if critic_plan else ''}

CURRENT math_utils.py:
```python
{math_code}
```

CURRENT test_math_utils.py:
```python
{test_code}
```

{('TEST OUTPUT:\n' + test_output) if test_output else ''}

You MUST output exactly:
1. One markdown block ` ```python ... ``` ` for `math_utils.py` containing the FULL file content.
2. One markdown block ` ```python ... ``` ` for `test_math_utils.py` containing the FULL file content. Ensure it includes `import pytest` and test functions that start with `test_`.
3. One markdown json block ` ```json ... ``` ` containing a "changes" key summarizing what you did.

Example of expected formatting:
```python
# content for math_utils.py
def safe_divide(a, b):
    pass
```

```python
# content for test_math_utils.py
import pytest
from math_utils import safe_divide

def test_safe_divide():
    assert True
```

```json
{{"changes": "Implemented safe_divide and its tests"}}
```
"""
        builder_response = call_model(builder_prompt, system="You are the BUILDER. You output FULL files to overwrite the current ones.")

        python_blocks = extract_python_blocks(builder_response)

        new_math = math_code
        new_test = test_code

        # Robust parsing for the 0.5b model's typical behavior
        if len(python_blocks) >= 2:
            if "import pytest" in python_blocks[0] or "def test_" in python_blocks[0]:
                new_test = python_blocks[0]
                new_math = python_blocks[1]
            else:
                new_math = python_blocks[0]
                new_test = python_blocks[1]
        elif len(python_blocks) == 1:
            code = python_blocks[0]
            if "# test_math_utils.py" in code and "# math_utils.py" in code:
                # the model put both in one block
                parts = code.split("# test_math_utils.py")
                new_math = parts[0]
                new_test = "# test_math_utils.py" + parts[1]
            elif "import pytest" in code or "def test_" in code:
                new_test = code
            else:
                new_math = code
            print("[Warning] Parsed from 1 python block.")
        else:
            print("[Error] No python blocks found in builder response.")
            # fallback to manual search just in case
            if "def test_" in builder_response:
                print("Trying to extract raw code directly as it seems to exist.")
                parts = builder_response.split("def test_")
                new_math = parts[0]
                new_test = "def test_" + parts[1]

        changes_json = extract_json(builder_response)
        changes = changes_json.get("changes", "Unknown changes")
        print(f"Builder Changes: {changes}")

        if new_math != math_code or new_test != test_code:
            write_file("project/math_utils.py", new_math)
            write_file("project/test_math_utils.py", new_test)

        passed_now, output_now = run_tests()
        print(f"After build tests passed: {passed_now}")

        update_memory(iteration, changes, output_now)

        subprocess.run(["git", "add", "project/", "memory/"], capture_output=True)
        subprocess.run(["git", "commit", "-m", f"Iteration {iteration}: {changes}"], capture_output=True)

    print("\nLoop finished.")

if __name__ == "__main__":
    run_loop()
