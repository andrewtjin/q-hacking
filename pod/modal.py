# Stands in for the Modal client on a rented pod, so modal_app and rl_app import and run unchanged.
class _Anything:
    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self


class App:
    def __init__(self, *args, **kwargs):
        pass

    def function(self, *args, **kwargs):
        return lambda f: f

    local_entrypoint = function


Image = Volume = Secret = _Anything()
