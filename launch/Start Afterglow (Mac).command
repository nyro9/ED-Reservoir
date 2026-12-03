#!/bin/bash
# Double-click to start Afterglow on a Mac.
cd "$(dirname "$0")/.." || exit 1
if [ "$(uname -m)" = "arm64" ]; then UV="launch/tools/mac-apple-silicon/uv"; else UV="launch/tools/mac-intel/uv"; fi
[ -x "$UV" ] || chmod +x "$UV" 2>/dev/null
[ -f "$UV" ] || UV="$(command -v uv)"
if [ -z "$UV" ]; then
  echo "uv not found. Install it once with:  curl -LsSf https://astral.sh/uv/install.sh | sh"
  read -r -p "Press Enter to close."; exit 1
fi
xattr -d com.apple.quarantine "$UV" 2>/dev/null
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
echo ""
echo "  Starting Afterglow."
echo "  First time on this laptop: it downloads Python and its libraries (about 400 MB, a few minutes)."
echo "  After that it opens in seconds. Keep this window open while you use it; close it to stop."
echo ""
"$UV" run --no-project --python 3.12 --with-requirements requirements.txt streamlit run app/afterglow.py
