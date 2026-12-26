"""Connects the listener process, the keyboard and the spoken replies to the robot."""
import os, sys, time, queue, shutil, tempfile, threading, subprocess

from ..config import ROOT


heard = queue.Queue()


class Voice:
    def __init__(self):
        self.status = 'MIC: LOADING THE SPEECH MODEL'
        self.level, self.talking = 0.0, False
        self.shell = shutil.which('powershell')
        self.speaking, self.quiet_until, self.spoke = None, 0.0, []
        self.muted = False
        self.flag = os.path.join(tempfile.gettempdir(), f'robotto_mute_{os.getpid()}')
        self.remove_flag()
        self.ears = subprocess.Popen([sys.executable, '-u', '-m', 'robotto.voice.listener'], cwd=ROOT, stdout=subprocess.PIPE, text=True, errors='replace',
                                     env=dict(os.environ, ROBOTTO_MUTE=self.flag))
        threading.Thread(target=self.listen, daemon=True).start()
        threading.Thread(target=self.keyboard, daemon=True).start()

    def listen(self):
        for line in self.ears.stdout:
            kind, _, rest = line.strip().partition('|')
            if kind == 'STATUS':
                self.status = 'MIC: ' + rest
            elif kind == 'LEVEL':
                level, _, talking = rest.partition('|')
                self.level, self.talking = float(level), talking == '1'
            elif kind == 'HEARD':
                if self.muted:
                    continue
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

    def remove_flag(self):
        if os.path.exists(self.flag):
            os.remove(self.flag)

    def toggle_mute(self):
        self.muted, self.level, self.talking = not self.muted, 0.0, False
        if self.muted:
            open(self.flag, 'w').close()
        else:
            self.remove_flag()

    def close(self):
        self.ears.terminate()
        self.remove_flag()

    def meter(self):
        """what the microphone symbol shows, and how loud"""
        if self.ears.poll() is not None or 'OFF' in self.status:
            return 'off', 0.0
        if self.muted:
            return 'muted', 0.0
        if 'LOADING' in self.status:
            return 'loading', 0.0
        if 'UNDERSTANDING' in self.status:
            return 'thinking', 0.0
        if self.talking and not self.speaking:          # the robot's own voice does not count
            return 'talking', round(self.level, 2)
        return 'idle', 0.0

    def update(self, robot):
        if self.speaking and self.speaking.poll() is not None:
            self.speaking, self.spoke[-1][1] = None, time.time()
        if robot.say and not self.speaking:
            text = robot.say.pop(0)
            print('RobOtto:', text)
            if self.shell:
                self.spoke = self.spoke[-5:] + [[time.time(), 1e12]]
                safe = text.replace("'", '')
                self.speaking = subprocess.Popen([self.shell, '-NoProfile', '-Command',
                    f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"])
