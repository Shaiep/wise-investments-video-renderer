from huggingface_hub import snapshot_download

def bluetts(a='shira', b='michael'):
    # Preferred Hebrew voices: the same pair in every episode.
    from blue_onnx import BlueTTS
    snapshot_download('notmax123/BlueV3-onnx', allow_patterns=['onnx/*', 'voices/*', 'frontend/*'], local_dir='bluev3')
    models = {n: BlueTTS(onnx_dir='bluev3/onnx', style_json='bluev3/voices/' + v + '.json') for n, v in ((1, a), (2, b))}
    state = {}
    def say(speaker, text, lang):
        samples, state['sr'] = models[speaker].synthesize(text, lang=lang)
        return samples
    say(1, 'בדיקה.', 'he')
    return say, state['sr']

MASTER_PLAIN = 'loudnorm=I=-16:TP=-1.5:LRA=11'

# Settings of the first full English Kokoro episode (commit 4abac96). Do not change without approval.
KOKORO_RENDER = {'limit': 300, 'gap': 0.18, 'turn_gap': 0.43, 'master': MASTER_PLAIN}

def kokoro():
    import os, urllib.request
    from kokoro_onnx import Kokoro
    base = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
    for f in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
        if not os.path.exists(f):
            urllib.request.urlretrieve(base + f, f)
    model = Kokoro('kokoro-v1.0.onnx', 'voices-v1.0.bin')
    voice = {1: 'af_heart', 2: 'am_michael'}  # 1 = Shira, 2 = Michael
    def say(speaker, text, lang):
        return model.create(text, voice=voice[speaker], speed=1.0, lang='en-us')[0]
    return say, 24000
