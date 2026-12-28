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
    render('bluetts-he-shira-michael-full-episode', engine, 'he', job['he']['script'], say, sr)
    say, sr = voices.bluetts('noa', 'daniel')
    render('bluetts-en-full-episode', engine, 'en', job['en']['script'], say, sr)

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

if engine == 'zonos3':
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Zonos3MiniForConditionalGeneration
    model_id = 'Zyphra/ZONOS3-Mini'
    processor = AutoProcessor.from_pretrained(model_id, device_map='cpu')
    model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, device_map='cpu')
    embeddings = {n: load_file(hf_hub_download(model_id, 'voices/' + v + '.safetensors'))['embedding'][None] for n, v in ((1, 'Savannah'), (2, 'Wyatt'))}
    state = {'sr': None}
    def say(speaker, text, lang):
        text = re.sub(r'</?en>', '', text)
        conversation = [{'role': 'user', 'content': [{'type': 'audio'}, {'type': 'text', 'text': text}]}]
        inputs = processor.apply_chat_template(conversation, tokenize=True, return_dict=True,
                                               processor_kwargs={'language': lang, 'speaker_embeddings': embeddings[speaker]}).to(model.device)
        outputs = model.generate(**inputs, return_dict_in_generate=True)
        audio = processor.decode(outputs.audio_sequences, outputs.sequences)
        processor.save_audio(audio, 'chunk.wav')
        samples, state['sr'] = sf.read('chunk.wav', dtype='float32')
        return samples
    say(1, 'Hello.', 'en')
    for lang in ('en', 'he'):
        render('zonos3-' + lang + '-full-episode', engine, lang, job[lang]['script'], say, state['sr'], limit=220)
