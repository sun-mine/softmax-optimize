import base64
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
candidate = (root / 'README.after.md').read_bytes()
validation = json.loads((root / 'static_validation.json').read_text())
assert validation['passed']
assert validation['sha256'] == hashlib.sha256(candidate).hexdigest()
payload = {
    'expected_before': '9edc172c03b1cbc7863dffbc0650beb7dde200721e054cfa3b11606cf99ab006',
    'expected_after': validation['sha256'],
    'content': base64.b64encode(candidate).decode(),
    'paths': validation['relative_links'] + validation['raw_report_paths'],
}
remote = r'''import base64, datetime, hashlib, json, os, subprocess, uuid
from pathlib import Path
p = json.loads(PAYLOAD)
r = Path('/home/shipl/data/llm/softmax_op')
readme = r / 'README.md'
original = readme.read_bytes()
assert hashlib.sha256(original).hexdigest() == p['expected_before'], 'README changed since snapshot; aborting'
before_status = subprocess.check_output(['git','status','--short'],cwd=r,text=True)
assert before_status == '', 'Working tree changed since review; aborting'
missing = [name for name in p['paths'] if not (r / name).is_file()]
assert not missing, missing
new_content = base64.b64decode(p['content'])
assert hashlib.sha256(new_content).hexdigest() == p['expected_after']
stage = r / '.runtime' / ('readme_update_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
stage.mkdir(parents=True,exist_ok=False)
(stage / 'README.before.md').write_bytes(original)
candidate = stage / 'README.candidate.md'
candidate.write_bytes(new_content)
candidate.chmod(readme.stat().st_mode & 0o777)
os.replace(candidate, readme)
after_sha = hashlib.sha256(readme.read_bytes()).hexdigest()
assert after_sha == p['expected_after']
check = subprocess.run(['git','diff','--check'],cwd=r,capture_output=True,text=True)
assert check.returncode == 0, check.stdout + check.stderr
status = subprocess.check_output(['git','status','--short'],cwd=r,text=True)
assert status == ' M README.md\n', status
result = {'passed':True,'remote_file':str(readme),'backup':str(stage/'README.before.md'),'before_sha256':p['expected_before'],'after_sha256':after_sha,'checked_relative_and_report_paths':len(p['paths']),'git_diff_check_exit':check.returncode,'git_status':status,'git_diff_stat':subprocess.check_output(['git','diff','--stat'],cwd=r,text=True),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip(),'bytes':len(new_content),'applied_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(stage / 'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
'''.replace('PAYLOAD', repr(json.dumps(payload)))
proc = subprocess.run([
    'ssh','-o','PreferredAuthentications=password','-o','PubkeyAuthentication=no',
    '-o','ConnectTimeout=8','shipl@192.168.1.6','python3 -c ' + shlex.quote(remote)
], stdout=subprocess.PIPE, text=True)
(root / 'remote_apply_output.txt').write_text(proc.stdout)
print(proc.stdout)
if proc.returncode:
    raise SystemExit(proc.returncode)
result = json.loads(proc.stdout)
assert result['passed']
(root / 'remote_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
