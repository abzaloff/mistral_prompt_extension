"""Cancellation state for one local prompt request per Forge UI session."""

from threading import Event, Lock


class GenerationCancelled(Exception):
    pass


class CancellationToken:
    def __init__(self):
        self._event = Event()
        self._lock = Lock()
        self._action = None

    def raise_if_cancelled(self):
        if self._event.is_set():
            raise GenerationCancelled("Generation stopped.")

    def set_cancel_action(self, action):
        with self._lock:
            self._action = action
            if self._event.is_set():
                self._action = None
                action()

    def clear_cancel_action(self):
        with self._lock:
            self._action = None

    def cancel(self):
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            action = self._action
            self._action = None
            if action:
                action()


class GenerationRegistry:
    def __init__(self):
        self._lock = Lock()
        self._active = {}

    def begin(self, key):
        with self._lock:
            if key in self._active:
                raise RuntimeError("A local prompt request is already running.")
            token = CancellationToken()
            self._active[key] = token
            return token

    def stop(self, key):
        with self._lock:
            token = self._active.get(key)
        if token:
            token.cancel()
        return token

    def finish(self, key, token):
        with self._lock:
            if self._active.get(key) is token:
                del self._active[key]


generation_registry = GenerationRegistry()
