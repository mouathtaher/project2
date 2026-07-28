# AI Task Planner - Day 2 (Agents + LangGraph + Flask)

## Structure
```
day2/
├── agents/
│   ├── file_summarizer_agent.py   # Agent Task 1: summarizes a text file
│   └── word_counter_agent.py      # Agent Task 2: counts a word in a file
├── graph/
│   └── planner_graph.py           # LangGraph: summarize -> classify -> prioritize -> smart plan
├── templates/
│   └── index.html                 # Flask frontend
├── sample_data/
│   └── sample.txt                 # sample file for the agent tasks
├── app.py                         # Flask app entry point
└── requirements.txt
```

## Setup
1. `pip install -r requirements.txt`
2. Create a `.env` file in this folder:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

## Running each piece

**Agent Task 1 - file summarizer:**
```bash
cd agents
python file_summarizer_agent.py
```

**Agent Task 2 - word counter:**
```bash
cd agents
python word_counter_agent.py
```

**LangGraph planner (command line):**
```bash
cd graph
python planner_graph.py
```

**Full Flask app:**
```bash
python app.py
```
Then open http://127.0.0.1:5000 in your browser, type in a list of tasks
(e.g. "finish report, study for exam, buy groceries, call dentist"), and
click "Plan my day" to see the subtasks, classifications, priorities, and
suggested order.

## Pushing to GitHub
```bash
git init
git add .
git commit -m "Day 2: agents, LangGraph planner, Flask frontend"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```
Make sure `.env` is in a `.gitignore` file so your API key is never committed:
```
echo ".env" >> .gitignore
echo "__pycache__/" >> .gitignore
```