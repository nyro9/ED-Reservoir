#!/bin/bash
# Start Afterglow on Linux:  bash launch/start-afterglow-linux.sh
cd "$(dirname "$0")/.." || exit 1
UV="launch/tools/linux/uv"
[ -f "$UV" ] && chmod +x "$UV" 2>/dev/null || UV="$(command -v uv)"
[ -n "$UV" ] || { echo "uv not found. Install it once with:  curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
echo "Starting Afterglow (the first run on this laptop downloads about 400 MB)."
"$UV" run --no-project --python 3.12 --with-requirements requirements.txt streamlit run app/afterglow.py
