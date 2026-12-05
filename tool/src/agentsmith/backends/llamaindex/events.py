"""Event types of generated workflows.

They are defined in this module, under names fixed by the program, so that a serialized
context finds them again by module and name in a workflow rebuilt as after a restart.
"""

import sys

from workflows.events import Event, HumanResponseEvent, InputRequiredEvent


class Ask(InputRequiredEvent):
    """A pausing node's request for its reply; `waiter` names this activation."""
    uid: str
    waiter: str


class Answer(HumanResponseEvent):
    waiter: str
    value: int


class Progress(Event):
    """An action's report of the state it produced, written to the run's event stream."""
    uid: str
    state: dict


def event(name: str) -> type[Event]:
    """An event carrying the state and the stack of frames of enclosing loops and recoveries."""
    cls = type(name, (Event,), {"__annotations__": {"state": dict, "frames": list}, "__module__": __name__})
    setattr(sys.modules[__name__], name, cls)
    return cls
