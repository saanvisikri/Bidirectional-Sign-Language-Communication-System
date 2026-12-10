import sys, pyttsx3
text = sys.stdin.readline().strip()
if text:
    try:
        e = pyttsx3.init()
        e.setProperty('rate', 148)
        e.setProperty('volume', 1.0)
        voices = e.getProperty('voices')
        for v in voices:
            name = v.name.lower() if v.name else ''
            if any(x in name for x in ('zira','david','hazel','english','en')):
                e.setProperty('voice', v.id)
                break
        e.say(text)
        e.runAndWait()
        e.stop()
    except Exception as ex:
        pass
