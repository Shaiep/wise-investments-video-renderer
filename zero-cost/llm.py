import json, os, re, sys, time, urllib.request, urllib.error
from common import load_job, turns, publish, render
import voices

model, label = sys.argv[1], sys.argv[2]
job = load_job()

def chat(prompt):
    body = {'model': model, 'stream': False, 'think': False, 'messages': [{'role': 'user', 'content': prompt}],
            'options': {'num_ctx': 12288, 'num_predict': 2400, 'temperature': 0.5, 'repeat_penalty': 1.1}}
    for attempt in (1, 2):
        try:
            req = urllib.request.Request('http://127.0.0.1:11434/api/chat', json.dumps(body).encode(), {'content-type': 'application/json'})
            res = json.load(urllib.request.urlopen(req, timeout=3600))
            text = res['message']['content']
            if '<think>' in text and '</think>' not in text:
                print('warning: only reasoning returned', flush=True)
                return ''
            print('tokens', res.get('eval_count'), 'per second', round(res.get('eval_count', 0) / max(1, res.get('eval_duration', 1)) * 1e9, 1), flush=True)
            return re.sub(r'(?s)^.*?</think>', '', text).strip()
        except urllib.error.HTTPError:
            body.pop('think', None)
    raise RuntimeError('model request failed')

SEGMENTS = {
  'he': ['פתיחה: הצגת החברה ולמה הדוח מעניין', 'הכנסות ומגמות', 'רווחיות והוצאות', 'תזרים מזומנים, מאזן וחוב', 'סיכונים, אירועים מהותיים והערות ההנהלה', 'סיכום, מה לעקוב אחריו וסיום התוכנית'],
  'en': ['Opening: the company and why this filing matters', 'Revenue and trends', 'Profitability and expenses', 'Cash flow, balance sheet and debt', 'Risks, material events and management remarks', 'Wrap-up, what to watch, and sign-off'],
}

DIALOGUE = {
  'he': 'שני מגישים קבועים: שדרן 1 היא שירה, שדרן 2 הוא מיכאל. זו שיחה אמיתית ולא הקראה לסירוגין: הם פונים זה לזה בשם באופן טבעי, שואלים, עונים, מגיבים, מבהירים ונותנים דוגמאות שמבוססות על המקור בלבד. שירה מובילה ושואלת, מיכאל מסביר ומדייק במספרים. אורך התורות משתנה.',
  'en': 'Two fixed presenters: Speaker 1 is Shira, Speaker 2 is Michael. This is a real conversation, not an article read in turns: they address each other by name naturally, ask, answer, react, clarify and give examples taken only from the source. Shira leads and asks, Michael explains and is precise with figures. Turn lengths vary.',
}
NAMES = {'he': ('שירה', 'מיכאל'), 'en': ('Shira', 'Michael')}

def problems(script, lang, source, allowed=''):
    spoken = turns(script)
    text = ' '.join(t for _, t in spoken)
    found = []
    if {s for s, _ in spoken} != {1, 2}:
        found.append('missing a presenter')
    if len(text.split()) < 1200:
        found.append('too short')
    if not all(n in text for n in NAMES[lang]):
        found.append('presenters do not use names')
    score = grounded(script, source + ' ' + allowed)
    if score is not None and score < 90:
        found.append('numbers not in source')
    return found

def grounded(script, source):
    numbers = lambda t: set(n.replace(',', '') for n in re.findall(r'\d[\d,]*(?:\.\d+)?', t) if len(n) > 1)
    found = numbers(' '.join(t for _, t in turns(script)))
    known = numbers(source)
    # "742 thousand" in speech is 742,000 in the filing.
    known |= {n[:-len(z)] for n in known for z in ('000', '000000') if n.endswith(z)}
    return round(100 * len(found & known) / len(found)) if found else None

for lang in os.environ.get('LANGS', 'he,en').split(','):
    started = time.time()
    data = job[lang]
    script = ''
    path = 'out/script-' + label + '-' + lang + '.txt'
    for i, topic in enumerate(SEGMENTS[lang]):
        if lang == 'he':
            step = 'כתוב כעת רק את חלק ' + str(i + 1) + ' מתוך 6: ' + topic + '. כ-260 מילים, שיחה בין שדרן 1 לשדרן 2, כל תור בשורה שמתחילה ב"שדרן 1:" או "שדרן 2:". עברית טבעית ורהוטה. רק עובדות מהדוח, בלי לחזור על מה שכבר נאמר. ללא כותרות.'
            prompt = data['instructions'] + '\n\n' + DIALOGUE[lang] + '\n\nתוכן הדוח:\n' + data['source'] + '\n\nמה שכבר נאמר בתוכנית:\n' + (script[-3000:] or '(זו תחילת התוכנית)') + '\n\n' + step
        else:
            step = 'Now write only part ' + str(i + 1) + ' of 6: ' + topic + '. About 260 words, a conversation between Speaker 1 and Speaker 2, each turn on a line starting with "Speaker 1:" or "Speaker 2:". Only facts from the source, no repetition, no headings.'
            prompt = data['instructions'] + '\n\n' + DIALOGUE[lang] + '\n\nSource material:\n' + data['source'] + '\n\nAlready said on the show:\n' + (script[-3000:] or '(this is the start)') + '\n\n' + step
        script += chat(prompt) + '\n'
        open(path, 'w', encoding='utf-8').write(script)
        publish(path)
        print(lang, 'part', i + 1, 'done', round(time.time() - started), flush=True)
    failed = problems(script, lang, data['source'], data['instructions'])
    if failed:
        # A partial or unreliable script is never narrated.
        print(lang, 'REJECTED:', ', '.join(failed), flush=True)
        continue
    say, sr = voices.bluetts() if lang == 'he' else voices.kokoro()
    render('full-' + label + '-' + lang, label, lang, script, say, sr,
           extra={'writing_seconds': round(time.time() - started), 'grounded_numbers': grounded(script, data['source'] + ' ' + data['instructions'])},
           **({} if lang == 'he' else voices.KOKORO_RENDER))
