import json, os, re, sys, time, subprocess
import numpy as np
import soundfile as sf
from common import load_job, turns

engine = sys.argv[1]
job = load_job()
dictionary = json.load(open('zero-cost/pronunciation.json', encoding='utf-8'))
os.makedirs('out', exist_ok=True)

def pronounce(text, lang):
    for word, spoken in dictionary.get(lang, {}).items():
        text = re.sub(r'(?<![A-Za-z])' + re.escape(word) + r'(?![A-Za-z])', lambda m: spoken, text)
    if lang != 'he':
        return re.sub(r'</?en>', '', text)
    # Latin names inside Hebrew are read with English pronunciation.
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

def save(name, lang, parts, sr, words, started):
    audio = np.concatenate(parts)
    wav = 'out/' + name + '.wav'
    sf.write(wav, audio, sr)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-ar', '44100', '-b:a', '128k', 'out/' + name + '.mp3'], check=True)
    os.remove(wav)
    seconds = len(audio) / sr
    with open('out/metrics-' + name + '.json', 'w') as f:
        json.dump({'name': name, 'engine': engine, 'language': lang, 'seconds': round(seconds), 'words': words,
                   'words_per_minute': round(words / seconds * 60), 'generation_seconds': round(time.time() - started)}, f)

def render(name, lang, script, say, sr, limit, max_turns=None):
    started = time.time()
    parts, words = [], 0
    for speaker, text in turns(script)[:max_turns]:
        words += len(text.split())
        for piece in sentences(text, limit):
            parts.append(np.asarray(say(speaker, pronounce(piece, lang), lang), dtype=np.float32).squeeze())
            parts.append(np.zeros(int(sr * 0.18), dtype=np.float32))
        parts.append(np.zeros(int(sr * 0.25), dtype=np.float32))
    save(name, lang, parts, sr, words, started)
    print(name, 'done')

if engine == 'bluetts':
    from huggingface_hub import snapshot_download
    from blue_onnx import BlueTTS
    snapshot_download('notmax123/BlueV3-onnx', allow_patterns=['onnx/*', 'voices/*', 'frontend/*'], local_dir='bluev3')
    def pair(a, b):
        voices = {1: BlueTTS(onnx_dir='bluev3/onnx', style_json='bluev3/voices/' + a + '.json'),
                  2: BlueTTS(onnx_dir='bluev3/onnx', style_json='bluev3/voices/' + b + '.json')}
        rate = {}
        def say(speaker, text, lang):
            samples, sr = voices[speaker].synthesize(text, lang=lang, seed=1234 + speaker)
            rate['sr'] = sr
            return samples
        say(1, 'בדיקה.', 'he')
        return say, rate['sr']
    say, sr = pair('noa', 'daniel')
    for lang in ('he', 'en'):
        render('bluetts-' + lang + '-full-episode', lang, job[lang]['script'], say, sr, 260)
    for a, b in (('shira', 'david'), ('maya', 'jonathan'), ('yael', 'michael')):
        say, sr = pair(a, b)
        for lang in ('he', 'en'):
            render('bluetts-' + lang + '-voices-' + a + '-' + b, lang, job[lang]['script'], say, sr, 260, 4)

if engine == 'kokoro':
    from kokoro_onnx import Kokoro
    model = Kokoro('kokoro-v1.0.onnx', 'voices-v1.0.bin')
    voice = {1: 'af_heart', 2: 'am_michael'}
    def say(speaker, text, lang):
        return model.create(text, voice=voice[speaker], speed=1.0, lang='en-us')[0]
    render('kokoro-en-full-episode', 'en', job['en']['script'], say, 24000, 300)

if engine == 'chatterbox':
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from dicta_onnx import Dicta
    model = ChatterboxMultilingualTTS.from_pretrained(device='cpu')
    dicta = Dicta('dicta.onnx')
    def say(speaker, text, lang):
        text = re.sub(r'</?en>', '', text)
        if lang == 'he':
            text = dicta.add_diacritics(text)
        ref = 'ref' + str(speaker) + '.wav'
        return model.generate(text, language_id=lang, audio_prompt_path=ref).numpy()
    for lang in ('he', 'en'):
        render('chatterbox-' + lang + '-excerpt', lang, job[lang]['script'], say, model.sr, 180, 4)
