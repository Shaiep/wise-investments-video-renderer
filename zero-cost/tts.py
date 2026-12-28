import sys, re, urllib.request
from common import load_job, render, metrics, transcript_match, turns
import voices

engine = sys.argv[1]
job = load_job()

if engine == 'premium':
    for lang in ('he', 'en'):
        urllib.request.urlretrieve(job[lang]['premium_audio'], 'premium.mp3')
        script = ' '.join(t for _, t in turns(job[lang]['script']))
        metrics('premium-' + lang, {'engine': 'premium', 'language': lang, 'transcript_match': transcript_match('premium.mp3', script, lang)})

if engine == 'bluetts':
    say, sr = voices.bluetts()
    for lang in ('he', 'en'):
        render('bluetts-' + lang + '-full-episode', engine, lang, job[lang]['script'], say, sr)

if engine == 'kokoro':
    say, sr = voices.kokoro()
    render('kokoro-v2-en-full-episode', engine, 'en', job['en']['script'], say, sr, limit=320, gap=0.22, turn_gap=0.5)

if engine == 'qwen3':
    import torch
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', device_map='cpu', dtype=torch.float32)
    speaker_name = {1: 'Serena', 2: 'Ryan'}
    style = 'Warm, natural American financial podcast host talking to a co-host. Conversational, confident, clear emphasis on key figures, unhurried.'
    state = {'sr': 24000}
    def say(speaker, text, lang):
        wavs, state['sr'] = model.generate_custom_voice(text=text, language='English', speaker=speaker_name[speaker], instruct=style)
        return wavs[0]
    render('qwen3-en-excerpt', engine, 'en', job['en']['script'], say, 24000, limit=280, max_turns=8)

if engine == 'chatterbox':
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    from dicta_onnx import Dicta
    model = ChatterboxMultilingualTTS.from_pretrained(device='cpu')
    dicta = Dicta('dicta.onnx')
    def say(speaker, text, lang):
        text = re.sub(r'</?en>', '', text)
        if lang == 'he':
            text = dicta.add_diacritics(text)
        return model.generate(text, language_id=lang, audio_prompt_path='ref-' + lang + str(speaker) + '.wav', exaggeration=0.55, cfg_weight=0.4).numpy()
    for lang in ('he', 'en'):
        render('chatterbox-' + lang + '-excerpt', engine, lang, job[lang]['script'], say, model.sr, limit=180, max_turns=8)
