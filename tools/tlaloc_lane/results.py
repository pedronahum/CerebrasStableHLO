"""usage: results.py <dir> — per-class pass/fail/skip of the JUnit XMLs in <dir>, then each
failure's first typed importer error (or the start of its message).
Exit status: 0 if at least one XML was found and nothing failed; 1 if any test failed or
errored; 2 on usage error, unparseable XML, or no TEST-*.xml found (a silent empty result
must not look like a pass)."""
import glob, re, sys
import xml.etree.ElementTree as ET

if len(sys.argv) != 2:
    print(__doc__, file=sys.stderr)
    sys.exit(2)

def outcome(t):
    if t.find('skipped') is not None: return 'skip', None
    e = t.find('failure') if t.find('failure') is not None else t.find('error')
    return ('fail', e) if e is not None else ('pass', None)

files = sorted(glob.glob(sys.argv[1] + '/TEST-*.xml'))
if not files:
    print(f"results.py: no TEST-*.xml found in {sys.argv[1]}", file=sys.stderr)
    sys.exit(2)

total = {'pass': 0, 'fail': 0, 'skip': 0}; fails = []
for f in files:
    try:
        root = ET.parse(f).getroot()
    except ET.ParseError as e:
        print(f"results.py: cannot parse {f}: {e}", file=sys.stderr)
        sys.exit(2)
    cls = root.attrib['name'].split('.')[-1]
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
sys.exit(1 if total['fail'] else 0)
