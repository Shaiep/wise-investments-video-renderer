import soundfile as sf
from huggingface_hub import snapshot_download
from blue_onnx import BlueTTS

snapshot_download('notmax123/BlueV3-onnx', allow_patterns=['onnx/*', 'voices/*', 'frontend/*'], local_dir='bluev3')
text = 'שלום וברוכים הבאים לתוכנית. היום נעבור יחד על הדוחות הכספיים, נבין מה השתנה, ונדבר על מה שחשוב למשקיעים.'
for name, voice in (('ref1', 'noa'), ('ref2', 'daniel')):
    samples, sr = BlueTTS(onnx_dir='bluev3/onnx', style_json='bluev3/voices/' + voice + '.json').synthesize(text, lang='he', seed=1)
    sf.write(name + '.wav', samples, sr)
