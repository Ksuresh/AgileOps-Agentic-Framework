# Unintended run 51390491952 (23 Dec 2026, 17:09 UTC)

This rerun of the frozen 48-case revision LLM arms was not planned. It was started automatically because Study 17/18
Amendment 1 (commit 380c021) changed one line of `revision_2026/run_llm_arms.py` (empty environment values fall back to
defaults), and that file is a push trigger of `.github/workflows/revision-llm-arms.yml`. It used 1,821 GPT-5.6 Luna calls
and 1,154,686 tokens. Its results (folder 20261223T170929Z) are kept for transparency and are not used in any manuscript;
the results reported earlier come from the original runs. The workflow was disabled on 24 Dec 2026 so that it cannot be
triggered again by edits to shared code.
