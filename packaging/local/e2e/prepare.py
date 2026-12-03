"""Builds an isolated HOME holding copies of meetings in the state right after
recording: no names, no prints, and a gallery that has never seen them."""
import json, os, shutil, sys, glob
home, meetings = sys.argv[1], sys.argv[2:]
real = os.path.expanduser('~')
APP = 'omarchy-meeting-recorder'
shutil.rmtree(home, ignore_errors=True)
for d in ('.config', '.local/share/' + APP, '.local/state', '.cache', 'Documents/Meetings'):
    os.makedirs(f'{home}/{d}')
shutil.copytree(f'{real}/.config/{APP}', f'{home}/.config/{APP}')
shutil.copytree(f'{real}/.local/state/{APP}', f'{home}/.local/state/{APP}')
os.symlink(f'{real}/.local/share/{APP}/models', f'{home}/.local/share/{APP}/models')
stamps = [os.path.basename(m.rstrip('/'))[:12] for m in meetings]
gallery = json.load(open(f'{real}/.local/share/{APP}/voices.json'))
gallery['voices'] = [v for v in gallery['voices'] if v['meeting'] not in stamps]
json.dump(gallery, open(f'{home}/.local/share/{APP}/voices.json', 'w'))
for m in meetings:
    dst = f'{home}/Documents/Meetings/{os.path.basename(m.rstrip("/"))}'
    shutil.copytree(m, dst)
    mf = glob.glob(dst + '/*.meeting-recorder')[0]
    man = json.load(open(mf))
    man['expected'] = None
    json.dump({'expected': man['speakers']}, open(dst + '/expected.json', 'w'), ensure_ascii=False)
    man.pop('expected')
    man['speakers'] = ['Radim Ekart', 'Remote']; man['labels'] = []
    man['chapters'] = []; man['chapters_by'] = None
    json.dump(man, open(mf, 'w'), ensure_ascii=False, indent=2)
    for f in ('transcript.md', 'summary.md', '.tracks/voices.json'):
        if os.path.exists(f'{dst}/{f}'): os.remove(f'{dst}/{f}')
    print(dst)
