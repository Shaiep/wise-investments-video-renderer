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

def kokoro():
    # Blended voices and a slightly slower pace than the first Kokoro sample.
    import os, urllib.request
    from kokoro_onnx import Kokoro
    base = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
    for f in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
        if not os.path.exists(f):
            urllib.request.urlretrieve(base + f, f)
    model = Kokoro('kokoro-v1.0.onnx', 'voices-v1.0.bin')
    style = model.get_voice_style
    voice = {1: style('af_heart') * 0.65 + style('af_bella') * 0.35, 2: style('am_michael') * 0.6 + style('am_fenrir') * 0.4}
    def say(speaker, text, lang):
        return model.create(text, voice=voice[speaker], speed=0.97, lang='en-us')[0]
    return say, 24000
