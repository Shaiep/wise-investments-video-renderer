import json, os, re, sys, time, urllib.request
from common import load_job, turns

model = sys.argv[1]
label = sys.argv[2]
job = load_job()
os.makedirs('out', exist_ok=True)

def chat(prompt, tokens):
    body = {'model': model, 'stream': False, 'think': False, 'messages': [{'role': 'user', 'content': prompt}],
            'options': {'num_ctx': 16384, 'num_predict': tokens, 'temperature': 0.5, 'repeat_penalty': 1.1}}
    for attempt in (1, 2):
        try:
            req = urllib.request.Request('http://127.0.0.1:11434/api/chat', json.dumps(body).encode(), {'content-type': 'application/json'})
            text = json.load(urllib.request.urlopen(req, timeout=5400))['message']['content']
            return re.sub(r'(?s)^.*?</think>', '', text).strip()
        except urllib.error.HTTPError:
            body.pop('think', None)
    raise RuntimeError('model request failed')

SEGMENTS = {
  'he': ['פתיחה: הצגת החברה ולמה הדוח מעניין', 'הכנסות ומגמות', 'רווחיות והוצאות', 'תזרים מזומנים, מאזן וחוב', 'סיכונים, אירועים מהותיים והערות ההנהלה', 'סיכום, מה לעקוב אחריו וסיום התוכנית'],
  'en': ['Opening: the company and why this filing matters', 'Revenue and trends', 'Profitability and expenses', 'Cash flow, balance sheet and debt', 'Risks, material events and management remarks', 'Wrap-up, what to watch, and sign-off'],
}

for lang in ('he', 'en'):
    started = time.time()
    data = job[lang]
    script = ''
    for i, topic in enumerate(SEGMENTS[lang]):
        if lang == 'he':
            step = ('כתוב כעת רק את חלק ' + str(i + 1) + ' מתוך 6: ' + topic + '. כ-260 מילים, שיחה בין שדרן 1 לשדרן 2, כל תור בשורה שמתחילה ב"שדרן 1:" או "שדרן 2:". עברית טבעית ורהוטה. רק עובדות מהדוח, בלי לחזור על מה שכבר נאמר. ללא כותרות.')
            prompt = data['instructions'] + '\n\nתוכן הדוח:\n' + data['source'] + '\n\nמה שכבר נאמר בתוכנית:\n' + (script[-3500:] or '(זו תחילת התוכנית)') + '\n\n' + step
        else:
            step = ('Now write only part ' + str(i + 1) + ' of 6: ' + topic + '. About 260 words, a conversation between Speaker 1 and Speaker 2, each turn on a line starting with "Speaker 1:" or "Speaker 2:". Only facts from the source, no repetition, no headings.')
            prompt = data['instructions'] + '\n\nSource material:\n' + data['source'] + '\n\nAlready said on the show:\n' + (script[-3500:] or '(this is the start)') + '\n\n' + step
        script += chat(prompt, 2600) + '\n'
        print(lang, 'part', i + 1, 'done', round(time.time() - started), flush=True)
        name = 'script-' + label + '-' + lang
        open('out/' + name + '.txt', 'w', encoding='utf-8').write(script)
    words = sum(len(t.split()) for _, t in turns(script))
    json.dump({'name': name, 'engine': label, 'language': lang, 'words': words, 'generation_seconds': round(time.time() - started)}, open('out/metrics-' + name + '.json', 'w'))
