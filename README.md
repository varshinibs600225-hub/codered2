# HR Reimbursement Assistant

## Run on Windows

1. Install Python 3.11 and Ollama on the computer.
2. In PowerShell, open the extracted `codered2` folder and install the Python packages:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Start Ollama and download the configured chat model:

   ```powershell
   ollama pull qwen2.5:3b
   ```

   The policy embedding and reranking models are downloaded automatically on first startup if they are not already cached.

4. Start the app:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
   ```

5. Open <http://127.0.0.1:8001/>.

The archive includes the current `data/assistant.sqlite3`, including its conversation history and expected benchmark tables, plus the policy search index and latest evaluation report. Review the conversation history before sharing the archive. `.env` secrets and the local Python virtual environment are not included. The app can rebuild the policy index and download model caches as needed.
