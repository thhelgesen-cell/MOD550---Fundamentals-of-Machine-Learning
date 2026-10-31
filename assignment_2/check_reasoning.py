"""Count README reasoning, excluding tables, figures and fenced code."""
from pathlib import Path
import re
text = (Path(__file__).parent/'README.md').read_text(encoding='utf-8')
section = text.split('<!-- BEGIN INDIVIDUAL -->')[1].split('<!-- END INDIVIDUAL -->')[0]
section = re.sub(r'```.*?```', '', section, flags=re.DOTALL)
section = '\n'.join(line for line in section.splitlines()
                    if not line.lstrip().startswith(('|', '![')))
# Count visible link text, not its Markdown URL destination.
section = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', section).strip()
print(f'Individual section: {len(section)} characters (limit 3000)')
if re.search(r'\[(?:Write|Task\s+\d)[^\]]*\]', section):
    raise SystemExit('INCOMPLETE: placeholders remain')
if len(section) > 3000:
    raise SystemExit('OVER LIMIT')
