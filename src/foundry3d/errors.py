class FoundryError(RuntimeError):
    pass


class ConfigError(FoundryError):
    pass


class ComfyError(FoundryError):
    pass


class FinishError(FoundryError):
    pass


class QualityError(FoundryError):
    pass
