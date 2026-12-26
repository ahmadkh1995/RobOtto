"""turns a spoken or typed sentence into a list of things for the robot to do"""
import re, difflib

# word the robot knows -> other words people (or the speech recogniser) use for it
OBJECTS = {'banana': 'bananas banner bonanza', 'apple': 'apples', 'orange': 'oranges', 'cup': 'mug glass cop cap', 'bottle': 'bottles battle',
           'phone': 'mobile smartphone telephone cellphone', 'laptop': 'computer notebook', 'book': 'books', 'bowl': 'bowls bowel ball-bowl',
           'ball': '', 'shoe': 'shoes sneaker', 'vase': 'vace', 'clock': 'clocks', 'pillow': 'cushion', 'bag': 'schoolbag',
           'table': 'tables desk', 'sofa': 'couch sofas', 'chair': 'chairs', 'lamp': 'light', 'plant': 'flower tree', 'shelf': 'bookshelf shelves bookcase',
           'tv': 'television', 'crate': 'box', 'cabinet': 'cupboard drawer drawers', 'bin': 'trash trashcan dustbin', 'stool': '', 'suitcase': 'luggage'}
WORDS = {w: k for k, v in OBJECTS.items() for w in [k, *v.split()]}
VERBS = dict(walk='walk walking walked wok', go='go goes', move='move', fly='fly flying flight flies', land='land landing', stop='stop halt freeze stopped',
             turn='turn rotate spin', pick='pick grab take get lift fetch hold pickup catch', put='put place drop set leave', bring='bring give hand',
             look='look watch', come='come', help='help', stand='stand', push='push shove')
VERB = {w: k for k, v in VERBS.items() for w in v.split()}
OTHER = ('forward forwards ahead straight back backward backwards left right up down higher lower around there here me home it them that this '
         'both two hand hands arm arms and then with to towards toward the a an on onto in into meter meters metre metres step steps degrees '
         'one three four five half what do you see holding where is are red blue off of again more bit little all everything can please robot your name who').split()
KNOWN = set(WORDS) | set(VERB) | set(OTHER)
WEAK = 'weak weakly weaker gently gentle softly loose loosely loosen'.split()
STRONG = 'strong strongly stronger firm firmly tight tightly tighter'.split()
KNOWN |= set(WEAK) | set(STRONG) | {'grip'}
NUMBERS = dict(a=1, an=1, one=1, two=2, three=3, four=4, five=5, half=0.5, ten=10, ninety=90)
# what people call the robot (the speech recogniser often writes "Otto" as "auto")
NAME = re.compile(r'\b(?:(?:hey|hi|hello|ok|okay)[\s,]+)?(?:rob[\s-]*otto|robot[\s-]*otto|robotto|otto|auto)\b[\s,.!?]*')
PROMPT = ('Voice commands for the robot RobOtto. Otto, walk forward, walk to the table, turn left, stop, take off, fly to the sofa, land, '
          'pick up the banana with two hands, pick up the apple and the cup, grip weakly, grip firmly, put it on the table, put it back, what do you see.')


def words_of(text):
    text = text.lower().replace('take off', 'fly').replace('takeoff', 'fly').replace('pick-up', 'pick up')
    out = []
    for w in re.findall(r'[a-z]+|\d+(?:\.\d+)?|[,.;]', text):
        if w[0].isalpha() and w not in KNOWN and len(w) > 3:       # repair a slightly wrong word
            close = difflib.get_close_matches(w, KNOWN, 1, 0.75)
            w = close[0] if close else w
        out.append(w)
    return out


def clauses(words):
    """split 'walk to the table and pick up the banana then fly' into one piece per command"""
    out, cur = [], []
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else ''
        if w == 'then' or w in ',.;' or (w == 'and' and (nxt in VERB or nxt == 'then')):
            if cur: out.append(cur)
            cur = []
        else:
            cur.append(w)
    if cur: out.append(cur)
    return out


def objects_in(ws):
    found = []
    for i, w in enumerate(ws):
        if w in WORDS:
            name = WORDS[w]
            if name == 'chair' and i and ws[i - 1] in ('red', 'blue'):
                name = ws[i - 1] + ' chair'
            if name not in found: found.append(name)
    return found


def amount(ws):
    for i, w in enumerate(ws):
        if w[0].isdigit(): value = float(w)
        elif w in NUMBERS and i + 1 < len(ws) and ws[i + 1] in ('meter', 'meters', 'metre', 'metres', 'step', 'steps', 'degrees', 'a', 'and'):
            value = NUMBERS[w]
        else: continue
        unit = next((u for u in ws[i + 1:i + 3] if u.startswith(('step', 'meter', 'metre', 'degree'))), '')
        return value, unit
    return None, ''


def parse(text):
    """-> list of (action, details)"""
    text = text.lower()
    if re.search(r"\b(?:what(?:'s| is) your name|who are you)\b", text):
        return [('name', {})]
    text, called = NAME.subn('', text)
    if called and not re.search(r'[a-z]', text):              # just the name
        return [('hello', {})]
    result = []
    for ws in clauses(words_of(text)):
        verbs = [VERB[w] for w in ws if w in VERB]
        has = lambda *a: any(w in ws for w in a)
        things = objects_in(ws)
        value, unit = amount(ws)
        way = ('forward' if has('forward', 'forwards', 'ahead', 'straight') else 'back' if has('back', 'backward', 'backwards') else
               'left' if has('left') else 'right' if has('right') else None)
        dist = None if value is None else value * (0.15 if unit.startswith('step') else 1.0)
        hands = 2 if has('both') or (has('two') and has('hand', 'hands', 'arm', 'arms')) else 1
        pointed = has('there', 'here') and not has('me')
        if 'stop' in verbs:
            result = [('stop', {})] + result; continue
        if 'push' in verbs:
            result.append(('push', {})); continue
        if 'stand' in verbs or (has('get') and has('up') and not things):
            result.append(('stand_up', {})); continue
        if has(*WEAK) or has(*STRONG):                     # "grip weakly", "pick up the banana firmly"
            result.append(('grip', dict(weak=has(*WEAK))))
            if not things or 'pick' not in verbs:
                continue
        if 'help' in verbs and len(ws) <= 3:
            result.append(('help', {})); continue
        if has('what') and has('see'):
            result.append(('see', {})); continue
        if has('what') and has('holding'):
            result.append(('holding', {})); continue
        if has('where') and things:
            result.append(('where', dict(thing=things[0]))); continue
        if 'land' in verbs:
            result.append(('land', {})); continue
        first = verbs[0] if verbs else None
        if first == 'put' and has('up') and 'pick' not in verbs and things:
            first = 'pick'
        if first == 'put' or (first == 'bring' and has('back')):
            if has('back') and not has('on', 'onto'):
                result.append(('put_back', dict(things=things)))
            elif has('on', 'onto', 'in', 'into') and things and not (has('down') and len(things) == 0):
                result.append(('put_on', dict(support=things[-1], things=things[:-1])))
            else:
                result.append(('put_down', dict(things=things)))
        elif first == 'bring':
            result.append(('bring', dict(things=things, hands=hands)))
        elif first == 'pick' and not (has('off') and not things):
            result.append(('pick', dict(things=things, hands=hands)))
        elif first == 'turn':
            angle = value if value is not None else (180 if has('around') else 90)
            result.append(('turn', dict(degrees=-angle if has('right') else angle)))
        elif first == 'look':
            result.append(('look', dict(thing=things[0] if things else None, way=way or ('up' if has('up') else 'forward'))))
        elif first == 'come':
            result.append(('come', {}))
        elif first == 'fly' or (verbs and verbs[0] in ('go', 'move') and has('up', 'down', 'higher', 'lower')) or (not verbs and has('higher', 'lower')):
            if has('up', 'higher') and first != 'fly': result.append(('height', dict(change=0.3)))
            elif has('down', 'lower'): result.append(('height', dict(change=-0.3)))
            elif has('higher'): result.append(('height', dict(change=0.3)))
            elif pointed: result.append(('goto', dict(thing='there', air=True)))
            elif has('me'): result.append(('come', dict(air=True)))
            elif things: result.append(('goto', dict(thing=things[-1], air=True)))
            elif way: result.append(('go', dict(way=way, dist=dist or 0.8, air=True)))
            elif has('around'): result.append(('wander', dict(air=True)))
            else: result.append(('takeoff', {}))
        elif first in ('walk', 'go', 'move') or (not verbs and way and len(ws) <= 3):
            air = False if first == 'walk' else None               # "go" and "move" keep flying if in the air
            if pointed: result.append(('goto', dict(thing='there', air=air)))
            elif has('me'): result.append(('come', dict(air=air)))
            elif things: result.append(('goto', dict(thing=things[-1], air=air)))
            elif way: result.append(('go', dict(way=way, dist=dist or 0.8, air=air)))
            elif dist: result.append(('go', dict(way='forward', dist=dist, air=air)))
            else: result.append(('wander', dict(air=air)))
        elif not verbs and things and len(ws) <= 4 and result and result[-1][0] == 'pick':
            result[-1][1]['things'] += things
        elif not verbs and things and len(ws) <= 3:
            result.append(('pick', dict(things=things, hands=hands)))
    return result
