import sys,json,time,os
from pathlib import Path
from run_sudo_s3_production import run
c=json.loads(Path(sys.argv[1]).read_text());c['output']=str(Path(c['output']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())).resolve());print('OUTPUT',c['output'],flush=True);sys.exit(run(c))
