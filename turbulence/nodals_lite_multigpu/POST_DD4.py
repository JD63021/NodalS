import json
from pathlib import Path
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else max(Path('dd4_results').glob('*/report.json'),key=lambda p:p.stat().st_mtime)
if p.is_dir():p=p/'report.json'
r=json.loads(p.read_text());print('DD4 report:',p);print(json.dumps(r,indent=2))
