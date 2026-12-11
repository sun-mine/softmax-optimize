"""Validate artifact completeness separately from frozen numerical acceptance."""
import csv,json,xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime,timezone
R=Path('results')
def rows(name):
 with (R/name).open() as f:return list(csv.DictReader(f))
def data(name):return json.loads((R/name).read_text())
k=rows('kernel_results.csv');a=rows('model_aggregate.csv');d=rows('model_details.csv')
suites=list(ET.parse(R/'kernel_tests.xml').getroot().iter('testsuite'))
checks={
 'kernel_315_independent_cases':sum(x['variant']=='adaptive' for x in k)==315,
 'qwen_512_tuned_shapes':sum(x.get('selected','').lower()=='true' for x in rows('qwen_shape_tuning.csv'))==512,
 'kernel_353_tests':sum(int(x.attrib['tests']) for x in suites)==353 and sum(int(x.attrib.get('failures',0))+int(x.attrib.get('errors',0)) for x in suites)==0,
 'memcheck_zero_errors':'ERROR SUMMARY: 0 errors' in (R/'memcheck.log').read_text(),
 'racecheck_zero_hazards':'0 hazards displayed (0 errors, 0 warnings)' in (R/'racecheck.log').read_text(),
 'model_48_case_backend_groups':len(a)==48,
 'model_repeats':all(int(x['successful_repeats'])==10 for x in a if x['status']=='ok'),
 'attention_48_groups':len(rows('attention_results.csv'))==48,
 'ncu_six_profiles':len(list((R/'ncu').glob('*.ncu-rep')))==6,
 'nsys_trace':(R/'qwen3_profile.nsys-rep').is_file(),
 'profiling_analysis':(R/'profiling_analysis.json').is_file(),
 'model_paired_analysis':(R/'model_summary.json').is_file(),
}
report={'created_at_utc':datetime.now(timezone.utc).isoformat(),'artifact_checks':checks,
 'all_experiments_completed':all(checks.values()),
 'numerical_acceptance':{'kernel_passed':checks['kernel_353_tests'],
   'short_custom_passed':data('model_custom_correctness.json')['passed'],
   'short_all_backends_passed':data('model_correctness.json')['passed'],
   'long_context_custom_passed':data('model_long_context.json')['passed']},
 'model_successful_groups':sum(x['status']=='ok' for x in a),
 'model_oom_groups':sum(x['status']=='oom' for x in a),
 'successful_measured_runs':sum(x['phase']=='measure' and x['status']=='ok' for x in d),
 'interpretation':'Experiment completion is independent of numerical acceptance. Long-context custom logits and the SDPA numerical control retain their frozen threshold failures. Performance figures are research observations, not proof of numerically validated deployment.'}
(R/'acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
if not all(checks.values()):raise SystemExit(1)
