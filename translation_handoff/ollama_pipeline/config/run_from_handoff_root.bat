@echo off
REM Run from the translation_handoff\ directory.
REM Usage: ollama_pipeline\config\run_from_handoff_root.bat [LIMIT]
setlocal
if "%~1"=="" (set LIMIT=0) else (set LIMIT=%~1)
if "%OLLAMA_MODEL%"=="" set OLLAMA_MODEL=translategemma:4b

py -3 ollama_pipeline\scripts\translate_mentalchat16k_ollama.py ^
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl ^
  --output output/mentalchat16k_fa.jsonl ^
  --model %OLLAMA_MODEL% ^
  --url http://localhost:11434 ^
  --timeout 600 ^
  --retries 5 ^
  --limit %LIMIT%
endlocal
