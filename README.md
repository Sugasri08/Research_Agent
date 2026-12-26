# Research Agent

An agent that searches Wikipedia and arXiv, then answers with citations.

## Run it
1. Install Python 3.10 or newer.
2. Create a free API key at console.groq.com.
3. In this folder: `pip install -r requirements.txt`
4. Set the key:
   - Windows PowerShell: `$env:GROQ_API_KEY="your-key"`
   - Mac/Linux: `export GROQ_API_KEY="your-key"`
5. `python agent.py` (terminal) or `streamlit run app.py` (browser)

Never put your key in the code or upload it to GitHub.

## How it works
Question -> model picks a tool -> code runs it -> model reads the result ->
searches again or answers. It stops after 5 steps.

## Memory and checking
Sources are saved in `memory.db` (do not upload it to GitHub). A second model
call flags unsupported claims. It can be wrong, so verify important facts.
