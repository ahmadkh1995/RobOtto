# Voice and typed commands

Speak, or type the same words in the terminal window. The robot is called **RobOtto**; you can start a command with its name ("Otto, walk to the table"), but you do not have to.

```text
Moving
  walk                       walks around until you say stop
  walk forward / back / left / right     (add "two steps" or "1 meter")
  turn left / turn right / turn around / turn right 45 degrees
  walk to the table          also sofa, TV, shelf, red chair, blue chair, lamp ...
  come here                  walks towards your viewpoint
  walk there                 first double-click a point on the floor

Flying
  fly            land            fly around
  fly to the sofa     fly forward     go up     go down     turn left

Hands
  pick up the banana
  pick up the apple and the cup
  pick up the ball with both hands
  put it back                returns it to where it was
  put it down                on the floor or surface in front
  put it on the sofa         also table, stool, cabinet, crate
  bring me the cup

Grip (the banana is held by friction, so this matters)
  grip weakly                too weak for the banana: it slips out
  grip firmly                normal strength again

Balance
  push (or "shove")          a sudden push from a random side, to watch it recover
  stand up                   after a fall: puts it back on its feet

Questions and looking
  what do you see     what are you holding     where is the ball
  look left / look right / look at the lamp

Any time
  stop           help
  Otto           what is your name

Two commands in one:  "walk to the table and pick up the banana"
Things it can lift:   banana apple orange cup bottle phone book bowl laptop
                      ball shoe vase clock bag pillow
```

## Xbox controller

Pair the controller with the computer over Bluetooth (or plug it in), then switch on **Joystick control** under the
quick commands, or press the controller's Menu button. It works on Windows.

| Control | On foot | In the air |
|---|---|---|
| Left stick | walk ahead, back and sideways | fly ahead, back and sideways |
| Right stick (left / right) | turn | turn |
| RT / LT | | higher / lower |
| Y | take off | land |
| A | pick up the thing in front | land, then pick it up |
| X | put down | put down |
| B | stop | stop |
| LB (hold) | slowly | slowly |
| D-pad left / right / up | turn the head / look ahead | turn the head / look ahead |
| D-pad down | "what do you see" | "what do you see" |
| View | stand up after a fall | |
| Menu | joystick control on / off | joystick control on / off |

Moving a stick takes over from a spoken or typed command (taking off, landing and standing up are finished first).
On foot it will not walk into what is on its map; the controller buzzes instead.
