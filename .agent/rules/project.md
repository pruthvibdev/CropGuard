# CropGuard rules
- Project: early detection of crop diseases for Karnataka farmers (based on SIH26131; mini project).
- Crop focus: ragi (finger millet) blast. [CHANGE THIS LINE if you switch to tomato]. Keep crop-specific data in config/<crop>/ so crops can be swapped.
- Stack: Python 3.11, FastAPI, PyTorch + timm, SQLite, python-telegram-bot, Streamlit.
- Keep code simple and commented; a student must be able to explain it.
- Every decision function (risk score, abstain, advice) gets a unit test.
- Never hardcode API keys; use .env and update .env.example.
- Agronomy facts (thresholds, treatments) go in config/JSON with a `source` field. Never invent them; mark unknowns TODO_VERIFY.
- Before large changes, show a plan and wait for approval.
- Never delete files outside this workspace.
