import os
import re
from pathlib import Path
import streamlit
pkg = os.path.dirname(streamlit.__file__)
patterns = ['css-1wa3eu0-option', 'css-1uccc91-singleValue', 'data-baseweb="select"', 'role="option"', 'role="combobox"', 'role="listbox"']
print(pkg)
for path in Path(pkg).rglob('*'):
    if path.suffix in {'.py', '.js', '.css', '.html', '.json'}:
        try:
            text = path.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            continue
        if any(p in text for p in patterns):
            print(path)
            print([m.group(0) for m in re.finditer(r'css-[0-9a-zA-Z_-]+', text)][:20])
            print('---')
