"""Connects the listener process, the keyboard and the spoken replies to the robot."""
import sys, time, queue, shutil, threading, subprocess

from ..config import ROOT


heard = queue.Queue()


class Voice:
    def __init__(self):
        self.status = 'MIC: LOADING THE SPEECH MODEL'
        self.shell = shutil.which('powershell')
        self.speaking, self.quiet_until, self.spoke = None, 0.0, []
        self.ears = subprocess.Popen([sys.executable, '-u', '-m', 'robotto.voice.listener'], cwd=ROOT, stdout=subprocess.PIPE, text=True, errors='replace')
        threading.Thread(target=self.listen, daemon=True).start()
        threading.Thread(target=self.keyboard, daemon=True).start()

    def listen(self):
        for line in self.ears.stdout:
            kind, _, rest = line.strip().partition('|')
            if kind == 'STATUS':
                self.status = 'MIC: ' + rest
            elif kind == 'HEARD':
                began, _, text = rest.partition('|')
                if any(a - 0.3 <= float(began) <= b + 0.5 for a, b in self.spoke):   # that was the robot's own voice
                    continue
                print(f'heard: {text}')
                heard.put(text)

    def keyboard(self):
        print('You can also type here, for example:  walk to the table   or   pick up the banana   or   stop')
        for line in sys.stdin:
            if line.strip():
                heard.put(line.strip())

    def update(self, robot):
        if self.speaking and self.speaking.poll() is not None:
            self.speaking, self.spoke[-1][1] = None, time.time()
        if robot.say and not self.speaking:
            text = robot.say.pop(0)
            print('ROBOT:', text)
            if self.shell:
                self.spoke = self.spoke[-5:] + [[time.time(), 1e12]]
                safe = text.replace("'", '')
                self.speaking = subprocess.Popen([self.shell, '-NoProfile', '-Command',
                    f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"])
