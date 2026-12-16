"""Cross-platform 'is this key held down' via pynput.

Keys are read system-wide. On macOS the terminal running this needs
Input Monitoring permission (System Settings > Privacy & Security).
"""
from pynput import keyboard

_held = set()
_listener = None


def _name(key):
    if isinstance(key, keyboard.KeyCode):
        return key.char.lower() if key.char else None
    return key.name.split("_")[0]  # shift_r -> shift


def _start():
    global _listener
    if _listener is None:
        _listener = keyboard.Listener(
            on_press=lambda k: _held.add(_name(k)),
            on_release=lambda k: _held.discard(_name(k)),
        )
        _listener.daemon = True
        _listener.start()


def down(*names):
    """True if any of the named keys is held: letters, digits, 'up', 'left', 'esc', 'shift'."""
    _start()
    return any(n in _held for n in names)
