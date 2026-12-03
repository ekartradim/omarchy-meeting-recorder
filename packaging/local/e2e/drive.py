"""Opens each meeting in the app under test, presses "Transcribe again" and
compares the names the app gave on its own with the ones Radim confirmed."""
import gi, glob, json, os, subprocess, sys, time
gi.require_version('Atspi', '2.0')
from gi.repository import Atspi
BIN, meetings = sys.argv[1], sys.argv[2:]
AGAIN = 'Transcribe the meeting again with the selected language'
TIMEOUT = 600

def find(node, name, depth=0):
    if node is None or depth > 40: return None
    try:
        if node.get_name() == name: return node
        for i in range(node.get_child_count()):
            hit = find(node.get_child_at_index(i), name, depth + 1)
            if hit: return hit
    except Exception: pass
    return None

def button():
    desktop = Atspi.get_desktop(0)
    for i in range(desktop.get_child_count()):
        hit = find(desktop.get_child_at_index(i), AGAIN)
        if hit: return hit

failed = False
# The first launch is the app under test; later ones hand their meeting to it
# and exit. Stopped by handle: matching on the binary's path would also kill
# the real app when the installed binary is the one under test.
launched = []
for m in meetings:
    mf = glob.glob(m + '/*.meeting-recorder')[0]
    before = os.stat(mf).st_mtime
    launched.append(subprocess.Popen([BIN, m]))
    deadline = time.time() + 60
    while not (b := button()) and time.time() < deadline: time.sleep(1)
    assert b, 'no Transcribe again button'
    time.sleep(2)
    started = time.time()
    b.do_action(0)
    transcript = m + '/transcript.md'
    while time.time() - started < TIMEOUT:
        if os.path.exists(transcript) and os.stat(mf).st_mtime > before and os.path.exists(m + '/.tracks/voices.json'):
            break
        time.sleep(2)
    time.sleep(3)
    man = json.load(open(mf)); expected = json.load(open(m + '/expected.json'))['expected']
    got = dict(zip(man['labels'], man['speakers']))
    ok = sorted(man['speakers']) == sorted(expected)
    failed |= not ok
    text = open(transcript).read() if os.path.exists(transcript) else ''
    lines = {n: text.count(f'] {n}:**') for n in man['speakers']}
    print(('PASS' if ok else 'FAIL'), os.path.basename(m), f'{time.time()-started:.0f}s')
    print('   got     ', got); print('   expected', expected); print('   lines   ', lines)
for app in launched:
    app.terminate()
sys.exit(failed)
