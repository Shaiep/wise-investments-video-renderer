import json, os, re, gzip, base64, time, subprocess
import numpy as np
import soundfile as sf

def load_job():
    # Read from the event file so the input is never printed in the public log.
    with open(os.environ['GITHUB_EVENT_PATH']) as f:
        event = json.load(f)
    job = json.loads(gzip.decompress(base64.b64decode(event['inputs']['job'])))
    os.environ['ZC_KEY'] = job['key']
    os.makedirs('out', exist_ok=True)
    return job

def publish(path):
    # Only encrypted files ever reach the public repository.
    subprocess.run(['openssl', 'enc', '-aes-256-cbc', '-pbkdf2', '-iter', '10000', '-md', 'sha256', '-salt', '-pass', 'env:ZC_KEY', '-in', path, '-out', path + '.enc'], check=True)
    subprocess.run(['gh', 'release', 'upload', 'zc-trial-' + os.environ['TRIAL'], path + '.enc', '--repo', os.environ['GITHUB_REPOSITORY'], '--clobber'], check=True)

def metrics(name, data):
    path = 'out/metrics-' + name + '.json'
    with open(path, 'w') as f:
        json.dump(dict(data, name=name), f)
    publish(path)

def turns(script):
    out, speaker, buf = [], 1, []
    def flush():
        text = re.sub(r'\[[^\]]*\]', '', ' '.join(buf)).strip()
        if text:
            out.append((speaker, text))
    for line in script.splitlines():
        line = line.replace('*', '').replace('#', '').strip()
        m = re.match(r'^(?:שדרן|speaker|host)\s*([12])\s*[:：]\s*(.*)$', line, re.I)
        if m:
            flush()
            speaker, buf = int(m.group(1)), [m.group(2)]
        elif line:
            buf.append(line)
    flush()
    return out

def pronounce(text, lang):
    dictionary = json.load(open('zero-cost/pronunciation.json', encoding='utf-8'))
    for word, spoken in dictionary.get(lang, {}).items():
        text = re.sub(r'(?<![A-Za-z])' + re.escape(word) + r'(?![A-Za-z])', lambda m: spoken, text)
    if lang != 'he':
        return re.sub(r'</?en>', '', text)
    parts = re.split(r'(<en>.*?</en>)', text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"[A-Za-z][A-Za-z0-9&.'\-]*(?:\s+[A-Za-z][A-Za-z0-9&.'\-]*)*", lambda m: '<en>' + m.group(0) + '</en>', parts[i])
    return ''.join(parts)

def sentences(text, limit):
    out, cur = [], ''
    for s in re.split(r'(?<=[.!?…])\s+', text):
        if cur and len(cur) + len(s) > limit:
            out.append(cur)
            cur = s
        else:
            cur = (cur + ' ' + s).strip()
    return out + ([cur] if cur else [])

def words_of(text):
    text = re.sub(r'[\u0591-\u05C7]', '', text.lower())
    return re.findall(r'[a-z0-9\u05d0-\u05ea]+', text)

def transcript_match(audio, reference, lang):
    # Intelligibility check: transcribe the audio back and compare with the script.
    from faster_whisper import WhisperModel
    model = WhisperModel('ivrit-ai/whisper-large-v3-turbo-ct2' if lang == 'he' else 'large-v3-turbo', device='cpu', compute_type='int8')
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', audio, '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'], check=True, capture_output=True).stdout
    segments, _ = model.transcribe(np.frombuffer(raw, dtype=np.float32), language=lang, beam_size=1, vad_filter=True)
    ref, hyp = words_of(reference), words_of(' '.join(s.text for s in segments))
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return max(0, round(100 * (1 - row[-1] / max(1, len(ref)))))

def render(name, engine, lang, script, say, sr, limit=260, max_turns=None, gap=0.18, turn_gap=0.4, extra=None, master=None):
    started = time.time()
    used = turns(script)[:max_turns]
    parts = []
    for speaker, text in used:
        for piece in sentences(text, limit):
            parts.append(np.asarray(say(speaker, pronounce(piece, lang), lang), dtype=np.float32).squeeze())
            parts.append(np.zeros(int(sr * gap), dtype=np.float32))
        parts.append(np.zeros(int(sr * (turn_gap - gap)), dtype=np.float32))
    audio = np.concatenate(parts)
    sf.write('out/' + name + '.wav', audio, sr)
    master = master or 'highpass=f=70,acompressor=threshold=-18dB:ratio=2.5:attack=15:release=200,loudnorm=I=-16:TP=-1.5:LRA=11'
    mp3 = 'out/' + name + '.mp3'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', 'out/' + name + '.wav', '-af', master, '-ar', '44100', '-b:a', '128k', mp3], check=True)
    seconds = len(audio) / sr
    data = {'engine': engine, 'language': lang, 'seconds': round(seconds), 'words': sum(len(t.split()) for _, t in used),
            'generation_seconds': round(time.time() - started), 'excerpt': max_turns is not None}
    data.update(extra or {})
    publish(mp3)
    metrics(name, data)
    try:
        data['transcript_match'] = transcript_match(mp3, ' '.join(t for _, t in used), lang)
        metrics(name, data)
    except Exception as error:
        # The audio is already stored. A failed check must not stop the other samples.
        print('transcript check failed:', type(error).__name__, flush=True)
    print(name, 'done', flush=True)
