"""usage: results.py <dir> — per-class pass/fail/skip of the JUnit XMLs in <dir>, then each
failure's first typed importer error (or the start of its message)."""
import glob, re, sys
import xml.etree.ElementTree as ET

def outcome(t):
    if t.find('skipped') is not None: return 'skip', None
    e = t.find('failure') if t.find('failure') is not None else t.find('error')
    return ('fail', e) if e is not None else ('pass', None)

total = {'pass': 0, 'fail': 0, 'skip': 0}; fails = []
for f in sorted(glob.glob(sys.argv[1] + '/TEST-*.xml')):
    root = ET.parse(f).getroot(); cls = root.attrib['name'].split('.')[-1]
    c = {'pass': 0, 'fail': 0, 'skip': 0}
    for t in root.iter('testcase'):
        k, e = outcome(t); c[k] += 1; total[k] += 1
        if e is not None:
            m = e.attrib.get('message') or ''
            errs = [x for x in re.findall(r'error: [^\n]{0,250}', m) if 'pipeline failed' not in x]
            fails.append(f"{cls} | {t.attrib['name'][:60]} :: {errs[0] if errs else m[:250].replace(chr(10), ' ')}")
    print(f"{cls}: {c['pass']} pass, {c['fail']} fail, {c['skip']} skip ({root.attrib.get('time')} s)")
print(f"TOTAL: {total['pass']} pass, {total['fail']} fail, {total['skip']} skip")
print(*fails, sep='\n')
