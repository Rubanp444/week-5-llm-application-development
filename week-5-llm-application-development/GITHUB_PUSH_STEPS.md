# Push this project to GitHub

1. Create a **public** empty repository named `week-5-llm-application-development` under `Rubanp444`.
2. Open a terminal in this project folder.
3. Run:

```bash
git init
git add .
git status
git commit -m "Complete Week 5 LLM application assessment"
git branch -M main
git remote add origin https://github.com/Rubanp444/week-5-llm-application-development.git
git push -u origin main
```

If the remote already exists, use `git remote set-url origin https://github.com/Rubanp444/week-5-llm-application-development.git` instead of `git remote add origin ...`.

Do not commit `.env`, API keys, passwords, or real customer data. The repository's `.gitignore` excludes `.env`.
