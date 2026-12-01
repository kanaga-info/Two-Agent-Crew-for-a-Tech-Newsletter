# Two-Agent Crew for a Tech Newsletter (Day 4)

A CrewAI crew with two agents working in sequence:

| Agent | Tools | Job |
|---|---|---|
| Tech News Researcher | `SerperDevTool` (Google News) | Finds today's top 3 tech stories |
| Tech Newsletter Writer | none | Turns them into a 5-line newsletter |

## Design decisions

- **Hand-off:** in a sequential crew the Writer doesn't automatically see the
  Researcher's output, so the write task sets `context=[find]`.
- **Clean input for the Writer:** the Researcher's `expected_output` is a fixed
  numbered list (headline, 2-line summary, source URL and date), so the Writer
  gets structured facts and doesn't have to search again.
- **"5 lines"** means a headline line, 3 story lines and 1 "Why it matters" line.
- **Fresh news:** `SerperDevTool(search_type="news")` plus today's date passed
  through `kickoff(inputs={"date": ...})`, so the stories change each day.
- Only the Researcher has a tool. A Writer with search would research again
  instead of writing.

## Run

```bash
pip install -r requirements.txt

# macOS / Linux
export OPENAI_API_KEY="your-openai-key"
export SERPER_API_KEY="your-serper-key"
export MODEL="gpt-4o-mini"

# Windows (PowerShell)
$env:OPENAI_API_KEY="your-openai-key"
$env:SERPER_API_KEY="your-serper-key"
$env:MODEL="gpt-4o-mini"

python news_crew.py
```

## Sample output

```
Tech in 5 lines
1. <first story, one line>
2. <second story, one line>
3. <third story, one line>
Why it matters: <one line>
```
