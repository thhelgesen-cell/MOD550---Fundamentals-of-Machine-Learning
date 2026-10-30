"""Count the individual section; external handwritten prose needs manual inclusion."""
from pathlib import Path
import re
text = (Path(__file__).parent/'README.md').read_text(encoding='utf-8')
section = text.split('<!-- BEGIN INDIVIDUAL -->')[1].split('<!-- END INDIVIDUAL -->')[0].strip()
print(f'Individual section: {len(section)} characters (limit 3000)')
if re.search(r'\[(?:Write|Task\s+\d)[^\]]*\]', section):
    raise SystemExit('INCOMPLETE: placeholders remain')
if len(section) > 3000:
    raise SystemExit('OVER LIMIT')
