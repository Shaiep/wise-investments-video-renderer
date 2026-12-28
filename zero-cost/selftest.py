import json, os, time, urllib.request, urllib.error
import numpy as np
import soundfile as sf
import voices

os.makedirs('selftest', exist_ok=True)
TESTS = (
    ('bluetts', voices.bluetts, 'he', ['שלום מיכאל, היום נדבר על הדוח הרבעוני.', 'נכון שירה, נתחיל מההכנסות.']),
    ('kokoro', voices.kokoro, 'en', ['Michael, what stands out in this filing?', 'Shira, let us start with revenue.']),
)
for name, make, lang, lines in TESTS:
    started = time.time()
    say, sr = make()
    audio = np.concatenate([np.asarray(say(i + 1, t, lang), dtype=np.float32).squeeze() for i, t in enumerate(lines)])
    sf.write('selftest/' + name + '.wav', audio, sr)
    assert len(audio) / sr > 3, name + ' produced no speech'
    print('OK', name, 'audio seconds', round(len(audio) / sr, 1), 'took', round(time.time() - started), flush=True)

for model in ('hf.co/dicta-il/DictaLM-3.0-Nemotron-12B-Instruct-GGUF:Q4_K_M', 'gemma4:12b'):
    body = {'model': model, 'stream': False, 'think': False, 'options': {'num_predict': 120},
            'messages': [{'role': 'user', 'content': 'כתוב שני משפטים על חשיבות תזרים המזומנים.'}]}
    for attempt in (1, 2):
        try:
            req = urllib.request.Request('http://127.0.0.1:11434/api/chat', json.dumps(body).encode(), {'content-type': 'application/json'})
            res = json.load(urllib.request.urlopen(req, timeout=1800))
            break
        except urllib.error.HTTPError:
            body.pop('think', None)
    text = res['message']['content'].strip()
    assert text, model + ' returned nothing'
    print('OK', model, 'tokens per second', round(res['eval_count'] / res['eval_duration'] * 1e9, 1))
    print(text[:300], flush=True)
