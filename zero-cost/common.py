import json, os, gzip, base64, re

def load_job():
    # Read from the event file so the input is never printed in the public log.
    with open(os.environ['GITHUB_EVENT_PATH']) as f:
        event = json.load(f)
    return json.loads(gzip.decompress(base64.b64decode(event['inputs']['job'])))

def turns(script):
    out, speaker, buf = [], 1, []
    def flush():
        text = ' '.join(buf).strip()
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
    return [(s, re.sub(r'\[[^\]]*\]', '', t).strip()) for s, t in out]
