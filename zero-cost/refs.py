import soundfile as sf
import voices

texts = {'he': 'שלום וברוכים הבאים לתוכנית. היום נעבור יחד על הדוחות הכספיים, נבין מה השתנה, ונדבר על מה שחשוב למשקיעים.',
         'en': 'Hello and welcome to the show. Today we will walk through the latest filing, look at what changed, and talk about what matters.'}
for lang, (say, sr) in (('he', voices.bluetts()), ('en', voices.kokoro())):
    for speaker in (1, 2):
        sf.write('ref-' + lang + str(speaker) + '.wav', say(speaker, texts[lang], lang), sr)
