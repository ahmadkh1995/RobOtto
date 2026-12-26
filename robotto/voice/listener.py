"""Listens to the microphone and writes down what it hears with Whisper, a speech model that runs on this PC.
Prints lines for the main program:  STATUS|text,   LEVEL|loudness|talking   and   HEARD|start time|text"""
import sys, time, queue, os
import numpy as np
RATE, BLOCK = 16000, 480                        # 30 ms pieces


class Cutter:
    """cuts the sound into sentences: louder than the room's noise starts one, a short silence ends it"""
    def __init__(self):
        self.noise, self.before, self.parts, self.quiet, self.began = 0.004, [], [], 0, 0.0

    def feed(self, block, now):
        level = float(np.sqrt(np.mean(block ** 2)))
        loud = level > max(0.008, 3.0 * self.noise)
        if not self.parts:
            self.before = (self.before + [block])[-10:]              # keep 0.3 s from before the first word
            if loud:
                self.parts, self.quiet, self.began = list(self.before), 0, now
            else:
                self.noise = 0.95 * self.noise + 0.05 * level
            return None
        self.parts.append(block)
        self.quiet = 0 if level > max(0.006, 2.0 * self.noise) else self.quiet + 1
        if self.quiet >= 25 or len(self.parts) >= 300:               # 0.75 s of silence, or 9 s in all
            audio, began, voiced = np.concatenate(self.parts), self.began, len(self.parts) - self.quiet - 10
            if len(self.parts) >= 300:
                self.noise = max(self.noise, level / 2)              # the room itself has become louder
            self.parts, self.before = [], []
            return (began, audio) if voiced >= 6 else None
        return None


class Meter:
    """how loud it is just now, and whether that is louder than the room's own noise"""
    def __init__(self):
        self.hold = 0

    def feed(self, block, noise):
        rms = float(np.sqrt(np.mean(block ** 2)))
        self.hold = 10 if rms > max(0.008, 3.0 * noise) else max(self.hold - 1, 0)     # bridges the gaps between words
        return min(1.0, (rms / 0.12) ** 0.5), self.hold > 0


def say(*a):
    print('|'.join(map(str, a)), flush=True)


def main():
    try:
        import sounddevice as sd
        from faster_whisper import WhisperModel
    except Exception as e:
        say('STATUS', 'OFF - RUN SETUP'); print(e, file=sys.stderr); return
    from .commands import PROMPT
    size = os.environ.get('WHISPER_MODEL') or ('small.en' if (os.cpu_count() or 4) >= 8 else 'base.en')
    try:
        model = WhisperModel(size, device='cpu', compute_type='int8')
        sound = queue.Queue()
        stream = sd.InputStream(samplerate=RATE, channels=1, dtype='float32', blocksize=BLOCK,
                                callback=lambda data, *_: sound.put((data[:, 0].copy(), time.time())))
        stream.start()
    except Exception as e:
        say('STATUS', 'OFF - SEE THE BLACK WINDOW'); print('Voice is not available:', e, file=sys.stderr); return
    cutter = Cutter()
    say('STATUS', 'LISTENING - SPEAK NOW')
    meter, count, muted = Meter(), 0, False
    flag = os.environ.get('ROBOTTO_MUTE', '')             # this file exists while the user has muted the microphone
    while True:
        block, now = sound.get()
        if os.path.exists(flag):                            # muted: the sound is thrown away unheard
            muted, cutter.parts, cutter.before, meter.hold = True, [], [], 0
            continue
        if muted:
            muted = False
            say('STATUS', 'LISTENING - SPEAK NOW')
        level, talking = meter.feed(block, cutter.noise)
        count += 1
        if count % 3 == 0 and sound.qsize() < 3:            # about ten times a second, for the microphone symbol
            say('LEVEL', f'{level:.2f}', int(talking))
        was = bool(cutter.parts)
        done = cutter.feed(block, now)
        if cutter.parts and not was:
            say('STATUS', 'I HEAR YOU ...')
        if was and not cutter.parts:
            if done:
                began, audio = done
                say('STATUS', 'UNDERSTANDING ...')
                segments, _ = model.transcribe(audio, language='en', beam_size=5, initial_prompt=PROMPT,
                                               condition_on_previous_text=False, without_timestamps=True)
                text = ' '.join(s.text.strip() for s in segments if s.no_speech_prob < 0.6 and s.avg_logprob > -1.1)
                if text.strip(' .!?'):
                    say('HEARD', began, text.replace('|', ' '))
            say('STATUS', 'LISTENING - SPEAK NOW')

if __name__ == '__main__':
    main()
