"""
news_crew.py - Two-Agent Crew for a Tech Newsletter (Day 4)

Researcher (has SerperDevTool) -> finds today's top 3 tech news stories
Writer     (no tools)          -> turns them into a 5-line newsletter

Run:
    export OPENAI_API_KEY="..."
    export SERPER_API_KEY="..."
    export MODEL="gpt-4o-mini"      # optional
    python news_crew.py
"""

import os
import sys
from datetime import datetime

from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool


# ---------------------------------------------------------------------------
# 1. Keys come only from environment variables (never hard-code them)
#    load_dotenv() copies the values from the .env file next to this script
#    into the environment, so os.getenv() can read them
# ---------------------------------------------------------------------------
load_dotenv(override=True)   # .env wins over any old exported value

missing = [k for k in ("OPENAI_API_KEY", "SERPER_API_KEY") if not os.getenv(k)]
if missing:
    sys.exit(f"Missing environment variable(s): {', '.join(missing)}")


def check_serper_key() -> None:
    """Fail fast if the Serper key is rejected, so the Writer never
    gets an empty research result and invents stories."""
    import requests
    resp = requests.post(
        "https://google.serper.dev/news",
        headers={"X-API-KEY": os.environ["SERPER_API_KEY"],
                 "Content-Type": "application/json"},
        json={"q": "tech news", "num": 1},
        timeout=15,
    )
    if resp.status_code != 200:
        key = os.environ["SERPER_API_KEY"]
        sys.exit(
            f"Serper rejected the key (HTTP {resp.status_code}: {resp.text.strip()})\n"
            f"Key being used: {key[:4]}...{key[-4:]} (length {len(key)})\n"
            "Fix SERPER_API_KEY in .env (copy it again from serper.dev) and retry."
        )


check_serper_key()

MODEL = os.getenv("MODEL", "gpt-4o-mini")
TODAY = datetime.now().strftime("%d %B %Y")   # e.g. "01 December 2026"


# ---------------------------------------------------------------------------
# 2. Tool - only the Researcher gets it
#    search_type="news" hits Google News, so results are fresh each day
# ---------------------------------------------------------------------------
search = SerperDevTool(search_type="news", n_results=10)


# ---------------------------------------------------------------------------
# 3. Agents
# ---------------------------------------------------------------------------
researcher = Agent(
    role="Tech News Researcher",
    goal="Find the 3 most important technology news stories published today ({date})",
    backstory=(
        "You are a sharp tech journalist who scans the web every morning. "
        "You only trust stories from today, from credible outlets, and you "
        "never invent facts - every story you report must come from a search result."
    ),
    tools=[search],
    llm=MODEL,
    verbose=True,
)

writer = Agent(
    role="Tech Newsletter Writer",
    goal="Turn the researcher's 3 stories into a crisp 5-line newsletter",
    backstory=(
        "You write a famous daily newsletter for busy engineers. You cannot "
        "browse the web - you work ONLY from the research handed to you. "
        "You are strict about format: one line per item, no extra text."
    ),
    tools=[],          # deliberately no tools: the Writer writes, it does not research
    llm=MODEL,
    verbose=True,
)


# ---------------------------------------------------------------------------
# 4. Tasks
# ---------------------------------------------------------------------------
find = Task(
    description=(
        "Today is {date}. Search the web for today's top technology news "
        "(AI, big tech, chips, cybersecurity, startups, gadgets). "
        "Run a few different searches, e.g. 'tech news today', 'AI news today', "
        "'cybersecurity news today'. Pick the 3 most important, DIFFERENT stories "
        "published today or in the last 24 hours. Ignore opinion pieces and ads."
    ),
    expected_output=(
        "Exactly 3 stories as a numbered list, in this format and nothing else:\n"
        "1. Headline: <headline>\n"
        "   Summary: <2 sentences: what happened and who is involved>\n"
        "   Source: <publication name> - <URL>\n"
        "   Date: <publish date>\n"
        "2. ...\n"
        "3. ..."
    ),
    agent=researcher,
)

write = Task(
    description=(
        "Using ONLY the 3 stories provided in your context from the researcher, "
        "write today's newsletter. Do not add any story that is not in the context. "
        "Never invent stories, numbers or facts. If the context does not contain "
        "3 real stories with sources, reply with exactly: NO NEWS - research failed. "
        "Each story line must be a single sentence of at most 25 words. "
        "The last line explains the common thread or why these stories matter "
        "to tech professionals."
    ),
    expected_output=(
        "Exactly 5 lines of plain text, no blank lines, no markdown, no extra text "
        "before or after:\n"
        "Tech in 5 lines\n"
        "1. <first story, one line>\n"
        "2. <second story, one line>\n"
        "3. <third story, one line>\n"
        "Why it matters: <one line>"
    ),
    agent=writer,
    context=[find],    # <-- the hand-off: Researcher's output is passed to the Writer
)


# ---------------------------------------------------------------------------
# 5. Crew - sequential: find runs first, then write
# ---------------------------------------------------------------------------
crew = Crew(
    agents=[researcher, writer],
    tasks=[find, write],
    process=Process.sequential,
    verbose=True,
)


if __name__ == "__main__":
    result = crew.kickoff(inputs={"date": TODAY})

    newsletter = str(result).strip()
    print("\n" + "=" * 60)
    print(newsletter)
    print("=" * 60)

    # Quick self-check on the 5-line rule
    lines = [l for l in newsletter.splitlines() if l.strip()]
    if len(lines) == 5:
        print("Check: newsletter is exactly 5 lines")
    else:
        print(f"Check: newsletter has {len(lines)} lines (expected 5) - run again")




